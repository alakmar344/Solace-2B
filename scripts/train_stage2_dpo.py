"""Stage 2: Direct Preference Optimization (DPO) style & anti-bug alignment."""

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def encode_one(tok, prompt_msgs, resp_text, max_len=1024):
    p_txt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    f_txt = tok.apply_chat_template(
        prompt_msgs + [{"role": "assistant", "content": resp_text}],
        tokenize=False,
        add_generation_prompt=False,
    )
    p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
    f_ids = tok(f_txt, add_special_tokens=False)["input_ids"]
    p_len = len(p_ids)
    if f_ids[:p_len] != p_ids:
        return None
    if len(f_ids) > max_len:
        f_ids = f_ids[:max_len]
    n_resp = len(f_ids) - p_len
    if n_resp < 4:
        return None
    return {"ids": f_ids, "p_len": p_len, "n_resp": n_resp}


@torch.no_grad()
def chunked_seq_logprob_nograd(mdl, ids_list, p_len, chunk_size=128):
    x = torch.tensor(ids_list, dtype=torch.long, device="cuda").unsqueeze(0)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        backbone = mdl.model if hasattr(mdl, "model") and not hasattr(mdl, "peft_config") else mdl.model.model
        out = backbone(input_ids=x, use_cache=False)
        hidden = out.last_hidden_state[0, p_len - 1 : -1, :]
    targets = x[0, p_len:]
    lm_w = mdl.get_output_embeddings().weight
    tot_lp = 0.0
    for s in range(0, targets.size(0), chunk_size):
        e = min(s + chunk_size, targets.size(0))
        logits = F.linear(hidden[s:e], lm_w.to(hidden.dtype)).float()
        lps = F.log_softmax(logits, dim=-1)
        tot_lp += lps.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1).sum().item()
    return tot_lp


def chunked_logprob_backward(mdl, ids_list, p_len, scalar_weight, scaler, chunk_size=128):
    if abs(scalar_weight) < 1e-12:
        return 0.0
    x = torch.tensor(ids_list, dtype=torch.long, device="cuda").unsqueeze(0)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = mdl.model.model(input_ids=x, use_cache=False)
        hidden = out.last_hidden_state[0, p_len - 1 : -1, :]
    targets = x[0, p_len:]
    lm_w = mdl.get_output_embeddings().weight
    grad_h = torch.empty_like(hidden)
    tot_lp = 0.0
    for s in range(0, targets.size(0), chunk_size):
        e = min(s + chunk_size, targets.size(0))
        hc = hidden[s:e].detach().requires_grad_(True)
        logits = F.linear(hc, lm_w.to(hc.dtype)).float()
        lps = F.log_softmax(logits, dim=-1)
        tok_lps = lps.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1).sum()
        tot_lp += tok_lps.item()
        (gh,) = torch.autograd.grad(scaler.scale(tok_lps * scalar_weight), hc)
        grad_h[s:e] = gh
        del logits, lps, tok_lps, hc, gh
    hidden.backward(grad_h)
    return tot_lp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1_dir", default="checkpoints/stage1_merged")
    parser.add_argument("--train_json", default="data/stage2_dpo_train.json")
    parser.add_argument("--val_json", default="data/stage2_dpo_val.json")
    parser.add_argument("--out_dir", default="checkpoints/stage2_merged")
    parser.add_argument("--beta", type=float, default=0.08)
    parser.add_argument("--nll_w", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--grad_accum", type=int, default=8)
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(args.s1_dir)

    def load_pairs(path):
        with open(path) as f:
            raw = json.load(f)
        out = []
        for row in raw:
            c = encode_one(tok, row["prompt"], row["chosen"])
            r = encode_one(tok, row["prompt"], row["rejected"])
            if c and r:
                out.append({"c": c, "r": r})
        return out

    train_pairs = load_pairs(args.train_json)
    val_pairs = load_pairs(args.val_json)
    model = AutoModelForCausalLM.from_pretrained(args.s1_dir, dtype=torch.float16, device_map="auto")
    model.eval()
    for dataset in (train_pairs, val_pairs):
        for ex in dataset:
            ex["ref_c"] = chunked_seq_logprob_nograd(model, ex["c"]["ids"], ex["c"]["p_len"])
            ex["ref_r"] = chunked_seq_logprob_nograd(model, ex["r"]["ids"], ex["r"]["p_len"])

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
    random.shuffle(train_pairs)
    total_opt_steps = max(1, len(train_pairs) // args.grad_accum)

    opt.zero_grad()
    opt_step, accum_cnt = 0, 0
    for idx, ex in enumerate(train_pairs):
        model.eval()
        with torch.no_grad():
            pi_c = chunked_seq_logprob_nograd(model, ex["c"]["ids"], ex["c"]["p_len"])
            pi_r = chunked_seq_logprob_nograd(model, ex["r"]["ids"], ex["r"]["p_len"])
        model.train()
        margin = args.beta * ((pi_c - ex["ref_c"]) - (pi_r - ex["ref_r"]))
        sig_neg = 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, margin))))
        w_c = (-args.beta * sig_neg - (args.nll_w / ex["c"]["n_resp"])) / args.grad_accum
        w_r = (args.beta * sig_neg) / args.grad_accum
        chunked_logprob_backward(model, ex["c"]["ids"], ex["c"]["p_len"], w_c, scaler)
        chunked_logprob_backward(model, ex["r"]["ids"], ex["r"]["p_len"], w_r, scaler)
        accum_cnt += 1
        if accum_cnt == args.grad_accum or idx == len(train_pairs) - 1:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            opt_step += 1
            accum_cnt = 0

    os.makedirs(args.out_dir, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out_dir, safe_serialization=True)
    tok.save_pretrained(args.out_dir)


if __name__ == "__main__":
    main()
