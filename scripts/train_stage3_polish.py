"""Stage 3: Long-context rich conversational polish and answer bug-fix fine-tuning."""

import argparse
import json
import math
import os
import random
import re
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ASST_PAT = re.compile(
    r"<\|im_start\|>assistant\n(?:<think>\n\n</think>\n\n)?(.*?<\|im_end\|>)",
    flags=re.DOTALL,
)


def encode_conv(tok, msgs, max_len=1536):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        ids, offs = ids[:max_len], offs[:max_len]
    labels = [-100] * len(ids)
    spans = [(m.start(1), m.end(1)) for m in ASST_PAT.finditer(text)]
    for ti, (ts, te) in enumerate(offs):
        if te <= ts:
            continue
        for ss, se in spans:
            if ts >= ss and te <= se:
                labels[ti] = ids[ti]
                break
    if sum(1 for x in labels if x != -100) < 4:
        return None
    return {"input_ids": ids, "labels": labels, "len": len(ids)}


def make_batches(examples, shuffle=True, seed=42):
    rng = random.Random(seed)
    indexed = list(examples)
    if shuffle:
        indexed.sort(key=lambda x: x["len"] + rng.randint(-64, 64))
    else:
        indexed.sort(key=lambda x: x["len"])
    batches, i = [], 0
    while i < len(indexed):
        if indexed[i]["len"] <= 512 and i + 1 < len(indexed) and indexed[i + 1]["len"] <= 512:
            batches.append(indexed[i : i + 2])
            i += 2
        else:
            batches.append([indexed[i]])
            i += 1
    if shuffle:
        rng.shuffle(batches)
    return batches


def chunked_sft_loss(mdl, input_ids, attn_mask, labels, backward=False, scaler=None, grad_accum=1, chunk_size=128):
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = mdl.model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        hidden = out.last_hidden_state[:, :-1, :]
    lbl = labels[:, 1:].reshape(-1)
    h_flat = hidden.reshape(-1, hidden.size(-1))
    valid = lbl != -100
    h_val = h_flat[valid]
    l_val = lbl[valid]
    n_val = h_val.size(0)
    if n_val == 0:
        return 0.0
    lm_w = mdl.get_output_embeddings().weight
    if not backward:
        tot = 0.0
        with torch.no_grad():
            for s in range(0, n_val, chunk_size):
                e = min(s + chunk_size, n_val)
                logits = torch.nn.functional.linear(h_val[s:e], lm_w.to(h_val.dtype)).float()
                tot += torch.nn.functional.cross_entropy(logits, l_val[s:e], reduction="sum").item()
        return tot / n_val
    grad_h = torch.empty_like(h_val)
    tot = 0.0
    for s in range(0, n_val, chunk_size):
        e = min(s + chunk_size, n_val)
        hc = h_val[s:e].detach().requires_grad_(True)
        logits = torch.nn.functional.linear(hc, lm_w.to(hc.dtype)).float()
        loss_c = torch.nn.functional.cross_entropy(logits, l_val[s:e], reduction="sum") / n_val
        tot += loss_c.item()
        (gh,) = torch.autograd.grad(scaler.scale(loss_c / grad_accum), hc)
        grad_h[s:e] = gh
        del logits, loss_c, hc, gh
    h_val.backward(grad_h)
    return tot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s2_dir", default="checkpoints/stage2_merged")
    parser.add_argument("--train_json", default="data/stage3_train.json")
    parser.add_argument("--val_json", default="data/stage3_val.json")
    parser.add_argument("--out_dir", default="checkpoints/solace_2b_final")
    parser.add_argument("--max_len", type=int, default=1536)
    parser.add_argument("--lr", type=float, default=4.5e-5)
    parser.add_argument("--grad_accum", type=int, default=8)
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(args.s2_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 248044

    with open(args.train_json) as f:
        raw_train = json.load(f)
    with open(args.val_json) as f:
        raw_val = json.load(f)

    train_ex = [x for x in (encode_conv(tok, m, args.max_len) for m in raw_train) if x is not None]
    val_ex = [x for x in (encode_conv(tok, m, args.max_len) for m in raw_val) if x is not None]

    def collate(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        pad_l = min(args.max_len, ((max_l + 63) // 64) * 64)
        input_ids = torch.full((len(batch), pad_l), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), pad_l), -100, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), pad_l), dtype=torch.long)
        for bi, ex in enumerate(batch):
            n = len(ex["input_ids"])
            input_ids[bi, :n] = torch.tensor(ex["input_ids"], dtype=torch.long)
            labels[bi, :n] = torch.tensor(ex["labels"], dtype=torch.long)
            attn_mask[bi, :n] = 1
        return input_ids.cuda(), attn_mask.cuda(), labels.cuda()

    train_batches = make_batches(train_ex, shuffle=True, seed=42)
    total_opt_steps = max(1, len(train_batches) // args.grad_accum)

    model = AutoModelForCausalLM.from_pretrained(args.s2_dir, dtype=torch.float16, device_map="auto")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "out_proj",
            ],
        ),
        autocast_adapter_dtype=True,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    def get_lr(step):
        warm = max(4, int(0.08 * total_opt_steps))
        if step < warm:
            return args.lr * (step + 1) / warm
        prog = (step - warm) / max(1, total_opt_steps - warm)
        return args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    opt.zero_grad()
    opt_step, accum_cnt, run_loss = 0, 0, 0.0
    t0 = time.time()
    for bi, b in enumerate(train_batches):
        inp, mask, lbl = collate(b)
        run_loss += chunked_sft_loss(model, inp, mask, lbl, backward=True, scaler=scaler, grad_accum=args.grad_accum)
        accum_cnt += 1
        if accum_cnt == args.grad_accum or bi == len(train_batches) - 1:
            for pg in opt.param_groups:
                pg["lr"] = get_lr(opt_step)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            opt_step += 1
            if opt_step % 15 == 0 or bi == len(train_batches) - 1:
                print(f"[Stage 3] step {opt_step}/{total_opt_steps} | loss={run_loss/accum_cnt:.4f} | {time.time()-t0:.1f}s", flush=True)
            run_loss, accum_cnt = 0.0, 0

    os.makedirs(args.out_dir, exist_ok=True)
    merged = model.merge_and_unload().to(torch.bfloat16)
    eos_im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_eot = tok.convert_tokens_to_ids("<|endoftext|>")
    merged.config.eos_token_id = [eos_im_end, eos_eot]
    merged.config.pad_token_id = eos_eot
    merged.generation_config = GenerationConfig(
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.08,
        max_new_tokens=768,
        eos_token_id=[eos_im_end, eos_eot],
        pad_token_id=eos_eot,
    )
    merged.save_pretrained(args.out_dir, safe_serialization=True)
    tok.save_pretrained(args.out_dir)


if __name__ == "__main__":
    main()
