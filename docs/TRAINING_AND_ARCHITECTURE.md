# Solace-2B Architecture & 3-Stage Training Reference

## 1. Base Architecture & Runtime Specification
- **Base Weights:** `Qwen/Qwen3.5-2B` (`Apache-2.0`), loaded as `Qwen3_5ForCausalLM` (`1,881,825,088` text parameters, `321` tensors in merged `bfloat16` checkpoint, `~3.76 GB`).
- **Hybrid Layer Stack (`24` layers):** `18` `linear_attention` (`Qwen3_5GatedDeltaNet`) layers interleaved with `6` `full_attention` (`Qwen3_5Attention` GQA: `8` query heads, `2` KV heads, `head_dim=256`) at `full_attention_interval=4`.
- **Hidden & Vocabulary Dimensions:** `hidden_size=2048`, `intermediate_size=6144`, `vocab_size=248,320` (tied embeddings), `max_position_embeddings=262,144` (`rope_theta=10,000,000`, `partial_rotary_factor=0.25`).
- **Training Hardware:** Google Colab Tesla `T4` (`15,360 MiB` VRAM, `13.61 GB` host RAM), Python `3.13.16`, PyTorch `2.14.1+cu130`, `transformers 5.22.1`, `peft 0.21.2`, `datasets 4.8.5`.

---

## 2. Memory & Precision Engineering on a 15 GB T4 GPU
`Qwen3.5-2B` has a `248,320`-token vocabulary, so materializing `(B, L, 248320)` `float32` logits and backward intermediates would exceed T4 VRAM at long sequence lengths. To train cleanly in unquantized `float16` + `GradScaler` without 4-bit quantization noise:

1. **Exact Chunked Cross-Entropy / Log-Prob Backpropagation (`chunk_size=128`):**
   - Forward computes only `model.model(...)` hidden states `(B, L-1, 2048)` under `torch.amp.autocast("cuda", dtype=torch.float16)` with gradient checkpointing (`use_reentrant=False`).
   - Output projection (`lm_head`) and loss/log-softmax are evaluated in 128-token slices with `torch.autograd.grad`, accumulating exact `grad_h` in `O(1)` logit memory before calling `h_val.backward(grad_h)`.
   - Measured peak VRAM on T4: **`10.41 GB`** at `L=1024` (`1.50s/step`) and **`13.44 GB`** at `L=1536` (`1.79s/step`).
2. **Exact Character-Offset Multi-Turn Loss Masking:**
   - `Qwen3.5-2B`'s `chat_template.jinja` inserts `<think>\n\n</think>\n\n` before the final assistant response while omitting `<think>` on earlier multi-turn assistant turns.
   - All training scripts use `return_offsets_mapping=True` with regex matching `<|im_start|>assistant\n(?:<think>\n\n</think>\n\n)?(.*?<\|im_end\|>)` so **only** actual assistant reply tokens and `<|im_end|>` receive supervision across every turn—zero `<think>` token supervision and zero BPE boundary drift.
3. **Decoupled Dual-Pass DPO Backward:**
   - Stage 2 precomputes frozen Stage 1 reference logprobs once (`211.6s`), then evaluates scalar DPO weights `w_c`, `w_r` in `no_grad()` before backpropagating `chosen` and `rejected` sequentially, halving peak DPO VRAM.

---

## 3. Commercial-Use Dataset Curation & Cleaning
Unlike earlier research prototypes that included `thu-coai/esconv` (`CC-BY-NC-4.0`) or scraped forum data with ambiguous rights, Solace-2B uses strictly permissive commercial datasets:

1. **`ShenLab/MentalChat16K` (`MIT`):** Cleaned to `12,463` rows by stripping trailing `"Counselor (continued):"` / `"Client:"` artifacts, removing bullet-list manuals, filtering patronizing pet names, and replacing stock `"It's commendable"` openers.
2. **`Estwld/empathetic_dialogues_llm` (`Apache-2.0`):** Filtered to `7,846` coherent multi-turn emotional conversations across 23 distress and reflective categories (`min_turn >= 25` chars).
3. **`vnovaai/VNOVA_AI_EMOTIONAL_SUPPORT_DATASET_V1` (`CC-BY-4.0`):** `117` non-clinical emotional-support entries with UTF-8 mojibake repaired.
4. **`HuggingFaceTB/smoltalk` (`Apache-2.0`):** `everyday-conversations` (`1,200` pool) and non-code `smol-magpie-ultra` (`400` pool) multi-turn dialogues to preserve general conversational wit, reasoning, and natural chatability.
5. **Original Curated Anchors (`Apache-2.0`):** Casual greetings, non-crisis idioms, clinical diagnosis/medication boundaries, immediate `988` crisis escalation turns, and 6–12 turn memory-recall conversations.

---

## 4. Stage-by-Stage Progression & Verification

- **Stage 1 (Commercial SFT, `max_len=1024`, LoRA `r=32, α=64`):**
  - `1,720` train / `80` val windows (`avg_len=435.9`), `lr=1.2e-4` cosine, `152` optimizer steps.
  - Validation loss: **`2.1706` → `1.2101`**.
- **Stage 2 (DPO Alignment, `max_len=1024`, LoRA `r=16, α=32`):**
  - `639` train / `44` val matched-prompt pairs, `β=0.08`, NLL regularizer `0.05`, `lr=3e-5`, `80` optimizer steps.
  - `val_dpo_loss`: **`0.7517` → `0.0610`** | `val_pref_acc`: **`0.0%` → `100.0%`** | `val_margin`: **`0.000` → `+140.50`**.
- **Stage 3 (Long-Context & Chatable Polish, `max_len=1536`, LoRA `r=16, α=32`):**
  - `597` train / `40` val conversations (`avg_len=608.9`, max `1,536`), `lr=4.5e-5` cosine, `58` optimizer steps (`671.5s`).
  - Validation loss: **`1.2079` → `1.0587`**.
  - Merged via `merge_and_unload()` into standalone `bfloat16`, updated `eos_token_id=[248046, 248044]`, `pad_token_id=248044`, and `max_new_tokens=768`.
