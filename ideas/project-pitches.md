# Tailored Project Pitches (Ranked by Hireability & Uniqueness)

All four pitches are designed specifically for your background (`SharlEclair`), runnable on Google Colab GPUs (especially **G4 96GB** / **A100** / **L4**), and directly inspired by — while fixing the real flaws of — your 4 reference videos.

---

## Idea 1: "Owning Intelligence" — RLVR Specialist Replacing Frontier APIs in a Live Backend
- **Inspiration:** Coinbase *"Owning Intelligence"* (Robert Ta reel) + your own `home-credit-agent`
- **Hireability Signal:** ★★★★★ (Highest direct enterprise AI Engineer ROI)
- **Estimated Colab Cost:** ~$10–$25 on **Colab G4 (96GB)** or **A100**

### Two Tracks You Can Pick
- **Track 1A — Upgrade `home-credit-agent` (Analytics / Text-to-SQL RLVR):**
  - Expand `home-credit-agent`'s 10-query eval into a **300+ verified DuckDB/Parquet analytical query suite** with strict schema/template holdout splits.
  - Post-train **`Qwen3.5-4B` or `Qwen3.5-9B`** with **Unsloth + TRL** using 100% programmatic verifiable rewards: valid DuckDB execution, exact dataframe equivalence, zero schema hallucination, and retry minimization.
  - Run a clean 4-way ablation (**GRPO vs. Dr. GRPO vs. DAPO vs. GSPO**) on Colab G4 (96GB).
  - Quantize & serve via `vLLM` / `GGUF` inside your FastAPI SSE backend, replacing all 3 hosted Gemini models with **one self-hosted specialist**, and publish a head-to-head accuracy / P50-P95 latency / $/1M-query benchmark.
- **Track 1B — Coinbase Fraud Agent Replication (FinTech Risk RLVR):**
  - Replicate Coinbase's Onramp fraud agent on public multi-transaction datasets (IEEE-CIS / PaySim / Home Credit) with strict temporal splits and **dollar-weighted recall minus false-positive penalty** rewards.
  - Prove a <$25 RLVR `Qwen3.5-9B` matches or beats frontier APIs at <50% latency and >90% lower cost.

---

## Idea 2: The `harvest-surprise` Audit of Green Code — "Modern Anton 2026" From-Scratch SLM
- **Inspiration:** Green Code #1 & #2 + `karpathy/nanochat` + `KellerJordan/modded-nanogpt` + your `harvest-surprise` audit style
- **Hireability Signal:** ★★★★☆ (Strongest for ML Research / Pretraining / Core AI Engineer roles)
- **Estimated Colab Cost:** ~$20–$45 on **Colab A100** or **H100**

### What You Build
- Run a rigorous, budget-locked (~$30–$45) empirical audit of Green Code's YouTube-transcript LLM using ~150M–250M parameter PyTorch models:
  1. **Run 1 (Green Code Baseline):** Raw Common Pile YouTube transcripts + AdamW + vanilla RoPE/SwiGLU.
  2. **Run 2 (2026 Data + Optimizer Upgrade):** **ClimbMix / FineWeb-Edu / ProX-cleaned transcripts** + **Hybrid Muon/NorMuon + AdamW** + **QK-Norm + Intra-Doc Masking + ReLU² + Value Embeddings**.
  3. **Run 3 (Full `nanochat` Lifecycle):** Add SFT + lightweight RLVR (Dr. GRPO/DAPO) + `CORE` / `val_bpb` / instruction evals + live chat UI.
- Deliver a publication-grade `FINAL_REPORT.md` proving which 2026 pretraining innovations actually move `val_bpb` and `CORE` per dollar.

---

## Idea 3: Sub-50ms Gaming Moderation & Telemetry Pipeline — Fixing FaceDev's CS2 Project
- **Inspiration:** FaceDev (`face-hh/eblan`) + your `vct-prediction-engine` & FastAPI systems skills
- **Hireability Signal:** ★★★★☆ (Great blend of viral domain + real production MLOps/streaming)
- **Estimated Colab Cost:** ~$5–$12 on **Colab L4** or **G4**

### What You Build (Directly Fixing FaceDev's Gaps)
- Flip FaceDev's meme toxic bot into a **production gaming moderation & banter-vs-harassment engine** built on `facedev0/cs2-chat-toxicity-5m` + multilingual chat data.
- **Concrete Fixes:**
  1. Build a **human-calibrated gold eval set** (fixing single-LLM judge bias) + multi-teacher consensus filtering.
  2. Post-train a compact **0.6B–4B Qwen3/Qwen3.5** with **RLVR (DAPO/GSPO)** for strict JSON schema compliance + calibrated severity/category/banter-vs-abuse classification.
  3. Quantize to FP8/GGUF and serve behind a **FastAPI + WebSocket streaming pipeline** hitting **<50ms P95 latency** with live calibration & drift dashboards.

---

## Idea 4: Multi-Turn Agentic RLVR Race Strategist Over Your Own F1 Simulator
- **Inspiration:** Your `f1-strategy-engine` (10k vectorized Monza sims in 0.3s!) + Coinbase/SkyRL + `OpenPipe/ART`
- **Hireability Signal:** ★★★★★ (Most unforgettable, 1-of-1 portfolio differentiator)
- **Estimated Colab Cost:** ~$8–$20 on **Colab G4 (96GB)** or **A100**

### What You Build
- Turn your ultra-fast Polars `f1-strategy-engine` into a **verifiable multi-turn RL environment** (`OpenPipe/ART` or `PrimeIntellect/verifiers`).
- Train a `Qwen3.5-4B` / `9B` **AI Race Engineer** via multi-turn **DAPO/GSPO** that queries live lap telemetry, tire-cliff survival models, and weather probabilities, and calls optimal pit windows.
- **Reward Function:** 100% programmatic — actual simulated race-finish position & total race time over unseen race/weather seeds.
- **Showcase:** Pit your self-trained 4B–9B Race Engineer head-to-head against Gemini Pro / Claude Opus on a live Streamlit/Next.js pit-wall replay dashboard.

---

## Comparison Matrix

| Idea | Primary Skill Showcase | Uniqueness | Enterprise Hireability | Colab Cost | Suggested Timeline |
|---|---|---:|---:|---:|---|
| **1. Owning Intelligence (RLVR Backend)** | RLVR + vLLM Serving + Cost/Latency ROI | ★★★★☆ | **★★★★★** | $10–$25 | 2–4 weeks |
| **2. Modern Anton 2026 (From-Scratch SLM)** | PyTorch/Triton + Muon + Pretraining Science | ★★★★☆ | ★★★★☆ | $20–$45 | 3–5 weeks |
| **3. Sub-50ms Gaming Moderation Pipeline** | Data Curation + RLVR JSON + Streaming Serving | ★★★★☆ | ★★★★☆ | $5–$12 | 2–3 weeks |
| **4. Multi-Turn RLVR F1 Race Strategist** | Agentic RL Environment + Tool Use + Systems | **★★★★★** | **★★★★★** | $8–$20 | 3–4 weeks |
