# 02 — Pretraining Small Language Models from Scratch (2026 SOTA)

If you build a from-scratch LLM project (Green Code #1 & #2 upgrade), these are the verified 2026 reference codebases, optimizers, architectural primitives, and data pipelines.

---

## 1. Benchmark Reference Repositories

### `KellerJordan/modded-nanogpt`
- **Speedrun benchmark:** Reaches GPT-2 (124M) target validation loss (`3.28` on FineWeb) in **under 30–40 seconds** (community records ~29–30s) on 8×H100 using **<330M tokens** (down from 10B baseline).
- **Key Innovations Adopted:**
  - **NorMuon / Muon** optimizer for 2D hidden matrices (orthogonalized momentum via Newton-Schulz / Polar Express).
  - **ANVIL optimizer** (twin-rail fast + slow momentum) & **Cautious Weight Decay**.
  - **QK-Norm** (stabilizes attention logits at high learning rates).
  - **$\text{ReLU}^2$** MLP activations.
  - **Value Embeddings + MUDD / U-Net skip connections** across transformer layers.
  - **Multi-Token Prediction (MTP)** auxiliary loss & **2/3 untying**.
  - **FlexAttention / FlashAttention-3** with intra-document masking and sliding-window patterns.
  - **FP8** linear/LM-head passes on Hopper/Blackwell GPUs.

### `karpathy/nanochat`
- **Full-lifecycle reference:** End-to-end minimal LLM repo (tokenizer → pretraining → midtraining → SFT → RL → evals → web chat UI) in clean, readable Python/PyTorch.
- **2026 Milestone:** Hits GPT-2 `CORE > 0.2565` in **1.65 hours** (~$48 on-demand / ~$15 spot on 8×H100) using **NVIDIA ClimbMix** (March 2026) and `autoresearch` optimization rounds 1–2.
- **Design Pattern to Steal:** Single `--depth` hyperparameter dial that auto-scales model width, learning rate, batch size, and token budget cleanly—ideal for controlled Colab ablations.

---

## 2. Data Curation (Fixing Green Code's Raw Transcript Bottleneck)

| Dataset / Technique | Why It Matters in 2026 |
|---|---|
| **NVIDIA ClimbMix** | High-signal clustered/mixed web + educational corpus powering `nanochat`'s 1.65-hour GPT-2 milestone. |
| **FineWeb-Edu** | Classifier-filtered educational web text; huge sample-efficiency gain over raw Common Crawl or raw YouTube ASR. |
| **Common Pile v0.1** | Open-license pretraining corpus (including YouTube/Wiki/StackExchange subsets used by Green Code). |
| **ProX (Programmatic Data Refining)** | Uses a tiny (~0.3B) model to programmatically clean, filter, and rewrite noisy raw documents before pretraining—directly fixes Green Code's raw YouTube transcript noise. |

---

## 3. Recommended 2026 Pretraining Stack for a Single Colab GPU (A100 / G4 / H100)

- **Model Scale:** 125M–250M parameters (fits comfortably with `bf16` + `torch.compile` on a single 40GB–96GB GPU).
- **Architecture:** RoPE (+ optional NoRoPE layers), **QK-Norm**, GQA, **$\text{ReLU}^2$ or SwiGLU**, RMSNorm, **Intra-Document Attention Masking**, **Value Embeddings**.
- **Optimizer:** **Hybrid Muon/NorMuon** (for 2D transformer weights) + **AdamW** (for embeddings, norms, and LM head) + cosine/WSD (Warmup-Stable-Decay) LR schedule.
- **Evaluation Suite:** `val_bpb` (bits-per-byte, tokenizer-invariant), `CORE` aggregate, PIQA, HellaSwag, ARC-Easy, plus post-SFT instruction/verifiable evals.
