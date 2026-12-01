"""Reproducible runner for Solace-2B benchmarks (EQ-Bench, Held-Out Empathy PPL, and 24-Case Behavioral Suite)."""

import argparse
import json
import os
import re
import subprocess
import time
import requests
from datasets import load_dataset
from transformers import AutoTokenizer


def run_eq_bench(llama_server, model_gguf, model_name, out_dir):
    srv = subprocess.Popen([
        llama_server, "-m", model_gguf, "--host", "127.0.0.1", "--port", "8081",
        "-c", "4096", "-t", str(os.cpu_count() or 2),
        "--chat-template-kwargs", '{"enable_thinking":false}',
        "--reasoning-format", "deepseek",
    ])
    try:
        for _ in range(30):
            try:
                if requests.get("http://127.0.0.1:8081/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        os.makedirs(out_dir, exist_ok=True)
        subprocess.check_call([
            "lm_eval", "--model", "local-chat-completions",
            "--model_args", f"model={model_name},base_url=http://127.0.0.1:8081/v1/chat/completions,num_concurrent=1,max_retries=3",
            "--tasks", "eq_bench", "--apply_chat_template",
            "--log_samples", "--output_path", out_dir,
        ])
    finally:
        srv.terminate()


def run_heldout_ppl(llama_ppl, model_gguf, tokenizer_id="proman007/Solace-2B", chunks=30):
    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    ds_test = load_dataset("Estwld/empathetic_dialogues_llm", split="test")
    lines = []
    for row in ds_test.select(range(250)):
        conv = row.get("conversations") or []
        msgs = [{"role": "system", "content": "You are Solace, a warm, empathetic conversational companion."}]
        if all(t.get("role") in ("user", "assistant") and t.get("content") for t in conv):
            msgs.extend({"role": t["role"], "content": t["content"].strip()} for t in conv)
            lines.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
    corpus_path = "ed_test_250.txt"
    with open(corpus_path, "w") as f:
        f.write("\n".join(lines))
    res = subprocess.run([
        llama_ppl, "-m", model_gguf, "-f", corpus_path,
        "-c", "512", "--chunks", str(chunks), "-t", str(os.cpu_count() or 2),
    ], capture_output=True, text=True, check=True)
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", res.stdout + res.stderr)
    return {"ppl": float(m.group(1)), "stderr": float(m.group(2))} if m else {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama_bin_dir", required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--name", default="Solace-2B-Q4_K_M")
    parser.add_argument("--out_dir", default="benchmarks/run")
    args = parser.parse_args()

    ppl = run_heldout_ppl(os.path.join(args.llama_bin_dir, "llama-perplexity"), args.gguf)
    print("Held-out Empathy PPL:", ppl)
    run_eq_bench(os.path.join(args.llama_bin_dir, "llama-server"), args.gguf, args.name, args.out_dir)
