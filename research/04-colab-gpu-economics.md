# 04 — Verified Google Colab GPU Economics (2026)

*Note: Google Colab dynamically adjusts Compute Unit (CU) burn rates by region and load. Always confirm the live rate in the Colab resource dropdown before launching multi-hour jobs.*

---

## 1. Colab GPU Tier Comparison

| GPU | VRAM & Architecture | Approx. CU / hr | Approx. USD / hr (@ $0.10/CU) | Tier | Best Workload |
|---|---|---:|---:|---|---|
| **T4** | 15 GB (Turing, no native `bf16`) | ~1.1–1.5 | ~$0.11–$0.15 | Free / Pro | Smoke tests, data prep, tiny LoRA debugging |
| **L4** | 22.5–24 GB (Ada, native `bf16`) | ~1.5–1.9 | ~$0.15–$0.19 | Pro / Pro+ | Fast `Qwen3.5-4B` QLoRA SFT, small-group RLVR prototyping, vLLM serving tests |
| **A100** | 40 / 80 GB (Ampere, `bf16`) | ~5.3–8.9 | ~$0.53–$0.89 | Pro / Pro+ | 150M–250M from-scratch pretraining (`torch.compile` + Muon) or 4B–9B RLVR |
| **G4 (RTX PRO 6000)** | **96 GB (Blackwell, `bf16`/`fp8`)** | **~6.7–10.1** | **~$0.67–$1.01** | **Pro+** | **2026 Sweet Spot!** Exact GPU class Coinbase used for `Qwen3.5-9B` RLVR; holds 9B–14B training + vLLM rollout engine simultaneously with zero OOM |
| **H100** | 80 GB (Hopper, FP8 / FA3) | ~18.0+ | ~$1.80+ | Pro+ | Short, high-throughput FP8 pretraining speedruns |

---

## 2. Realistic Budget Recipes

| Project Type | Recommended GPU | Estimated Runtime | Estimated Cost |
|---|---|---|---:|
| **4B–9B RLVR Specialist (Unsloth + TRL, 4-way GRPO/Dr.GRPO/DAPO/GSPO ablation)** | **G4 (96GB)** or **A100** | 10–25 hrs total (including ablations) | **~$10–$25** |
| **From-Scratch ~200M LLM (Green Code vs. 2026 Muon+ClimbMix ablation)** | **A100** or **H100** | 15–30 hrs total across 3 runs | **~$20–$45** |
| **Multi-Turn Agentic RLVR over Vectorized F1 Simulator (`OpenPipe/ART`)** | **G4 (96GB)** or **L4/A100** | 8–20 hrs | **~$8–$20** |
| **Sub-50ms Gaming Moderation Classifier (0.6B–4B RLVR + FP8/GGUF export)** | **L4** / **G4** | 6–12 hrs | **~$5–$12** |

---

## 3. Colab Engineering Hygiene (Avoid Wasted CUs)
1. **Checkpoint every 50–100 steps to mounted Google Drive** (or Hugging Face Hub private repo) so preemptions never lose progress.
2. **Prototype on L4 (~$0.17/hr), scale on G4 96GB (~$0.85/hr):** Verify reward functions, data loaders, and eval scripts on 100 steps on L4 before spinning up G4/A100.
3. **Use `vLLM` colocate / fast rollout mode** in Unsloth/TRL so RLVR rollout generation doesn't bottleneck the GPU.
