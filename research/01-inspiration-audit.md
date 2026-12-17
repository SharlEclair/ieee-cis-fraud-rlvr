# 01 — Inspiration Sources Audit & Concrete Flaws to Fix

Every inspiration link was independently verified against public GitHub repositories, model cards, and published case studies.

---

## 1. Green Code — *"I Trained an LLM from Scratch"*
- **Link:** https://youtu.be/vKdKtxpfvIc
- **Public Repo:** `theGreen-Coder/AntonNumPy`
- **What They Built:** A tiny GPT ("Anton") implemented from scratch in pure NumPy (BPE tokenizer, positional embeddings, causal self-attention, SGD → AdamW).
- **Strengths:** Crystal-clear pedagogical transparency into transformer mechanics.
- **Concrete Flaws to Fix:**
  1. Pure NumPy CPU throughput bottleneck (unusable beyond toy scale).
  2. Legacy GPT-2 architecture (learned absolute positions, vanilla GELU, LayerNorm).
  3. Toy corpus overfitting; base next-token predictor with zero SFT or RL post-training.

---

## 2. Green Code — *"I Trained an LLM on 1.1M YouTube Videos"*
- **Link:** https://youtu.be/1APea4j471c
- **Related Public Repo:** `theGreen-Coder/assignment1-basics` (Stanford CS336 *Language Modeling From Scratch* curriculum behind the RoPE/SwiGLU/RMSNorm/Triton build; no standalone public `Anton 2.1` repo exists).
- **What They Built:** 230M-parameter PyTorch LLMs (RoPE, SwiGLU, RMSNorm, hand-written Triton FlashAttention, AdamW) trained on ~5B tokens from Common Pile subsets (YouTube vs. Wikipedia vs. Stack Overflow) for <$30 each; combined *Anton 2.1* (15B tokens, ~$60) rivaled GPT-2 small on PIQA/SWAG.
- **Strengths:** Clean controlled dataset comparison under a tiny budget; real PyTorch + Triton engineering.
- **Concrete Flaws to Fix:**
  1. **Unfiltered ASR transcripts:** Raw YouTube captions contain heavy filler/noise; modern pipelines apply quality scoring/rewriting (**ClimbMix**, **FineWeb-Edu**, **ProX**).
  2. **Legacy optimizer:** Pure AdamW leaves significant convergence efficiency on the table compared to **Hybrid Muon / NorMuon + AdamW**.
  3. **Missing 2026 stability & speed primitives:** No QK-Norm, intra-document attention masking (cross-doc contamination), value embeddings / skip connections, or FP8 linear passes.
  4. **Narrow evaluation & no post-training:** Only checked base PIQA/SWAG; no CORE benchmark, instruction tuning, or verifiable RLVR stage.

---

## 3. FaceDev — *"I trained AI on 37,000,000 CS2 chats"*
- **Link:** https://youtu.be/NadOCVWr05Y
- **Public Repo & Dataset:** `face-hh/eblan` & Hugging Face `facedev0/cs2-chat-toxicity-5m`
- **What They Actually Built (Verified from `face-hh/eblan`):**
  - A **6-stage LoRA pipeline** on `unsloth/Qwen3.5-4B-Base`:
    1. Thread cleaning & filtering
    2. Custom `Qwen3.5-0.8B` relevance scorer
    3. 3-stage SFT
    4. Rejection sampling
    5. Offline LLM-judge **DPO**
    6. **Explicit slur frequency capping** (specifically engineered to fix slur-spam mode collapse)
  - Plus a 450-insult LLM-judge benchmark and a live filtered web chat (text + voice).
- **Concrete Flaws to Fix:**
  1. **Offline LLM-judge DPO instead of online verifiable RLVR:** No deterministic programmatic rewards (schema compliance, calibration, latency/length bounds).
  2. **Self-admitted suboptimal 0.8B relevance scorer:** Ad-hoc single-model filtering without multi-teacher consensus or disagreement auditing.
  3. **Single-LLM rubric labels without human gold-set calibration:** Unverified label drift and judge bias.
  4. **English-only filtering & non-deployable framing:** Entertainment-only framing with weights withheld, rather than an enterprise-ready low-latency moderation/telemetry pipeline.

---

## 4. Robert Ta (`@therobertta`) — *"$8 fine-tuning / $500 RL / Coinbase fraud prevention"*
- **Link:** https://www.instagram.com/reel/DfpqxjsgWBt/?avpt=MW9wbzJ2cnZjdm9vcw==
- **Underlying Case Study (Verified):** Coinbase Engineering *"Owning Intelligence"* (Parts 2 & 3).
- **What Coinbase Actually Did:**
  - Post-trained **`Qwen3.5-9B`** using **RLVR (GRPO + LoRA via SkyRL on Anyscale)** on a **single NVIDIA RTX PRO 6000 (96GB) for <$100**.
  - Evaluated on **16,140 historical Onramp transactions (813 confirmed fraud)** across a strict 9-week temporal window.
  - **Results vs. Claude Opus 4.5:** Beat Opus across all 4 metrics (**+9.6% F1**, **+35.4 percentage points dollar-weighted recall**) while cutting median serving latency **55%** (1.515s → **0.683s**, served via Ray Serve + vLLM).
- **Concrete Flaws / Gaps the Reel Glosses Over (and Your Project Should Nail):**
  1. **Temporal leakage discipline:** Without strict time-ordered train/val/test splits, tabular/transaction RLVR benchmarks inflate artificially.
  2. **Verifiable reward shaping:** Standard accuracy rewards fail on imbalanced fraud/analytics tasks; domain-aligned asymmetric rewards (dollar-weighted recall minus false-positive penalty, or exact execution match) are what make 9B beat Opus.
  3. **Vanilla GRPO instabilities:** Vanilla GRPO suffers from length bias, entropy collapse, and wasted compute on $\sigma = 0$ unanimous groups — solved in 2026 by **Dr. GRPO**, **DAPO**, and **GSPO/LUSPO**.
