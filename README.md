# LLM Project Lab — Research, Audits & Project Blueprints

> **Owner:** AI Project Research & Architecture Workspace for `SharlEclair`  
> **Created:** December 2026  
> **Goal:** Design and build a standout, high-hireability LLM / AI-pipeline personal project grounded in 2026 state-of-the-art techniques, fixing concrete engineering flaws from the inspiration videos while filling the exact gap in your existing GitHub portfolio.

---

## Repository Structure

| Path | Contents |
|---|---|
| [`research/01-inspiration-audit.md`](research/01-inspiration-audit.md) | Verified breakdown of all 4 inspiration sources (Green Code #1 & #2, FaceDev CS2, Coinbase/Robert Ta reel) and the exact technical flaws to fix. |
| [`research/02-pretraining-sota-2026.md`](research/02-pretraining-sota-2026.md) | 2026 frontier small-LLM pretraining stack: `modded-nanogpt`, `nanochat`, Hybrid Muon/NorMuon, ANVIL, QK-Norm, ClimbMix, ProX. |
| [`research/03-rlvr-posttraining-2026.md`](research/03-rlvr-posttraining-2026.md) | 2025–2026 RLVR post-training stack: GRPO vs. Dr. GRPO vs. DAPO vs. GSPO/LUSPO, Unsloth/TRL, OpenPipe ART, SkyRL, PrimeIntellect `prime-rl`. |
| [`research/04-colab-gpu-economics.md`](research/04-colab-gpu-economics.md) | Verified 2026 Google Colab GPU specs, compute-unit burn rates (T4, L4, A100, **G4 RTX PRO 6000 96GB**, H100), and budget recipes. |
| [`research/05-experimental-cross-field-ideas.md`](research/05-experimental-cross-field-ideas.md) | 6 cross-disciplinary experimental tracks (AFA tool-use, TabICL fusion, RLCR+ORCA conformal, activation steering, micro-debate, InSight+counterfactuals) for IEEE-CIS Fraud RLVR. |
| [`profile-alignment/github-skills-gap.md`](profile-alignment/github-skills-gap.md) | Audit of your GitHub (`SharlEclair`) showing what you already prove and the exact portfolio gap that maximizes AI Engineer hireability. |
| [`ideas/project-pitches.md`](ideas/project-pitches.md) | 4 tailored, high-impact project ideas ranked by hireability and uniqueness, with architectures, eval plans, and estimated Colab costs. |

---

## Quick Decision Summary

- **Biggest Strategic Unlock:** Google Colab's **G4 (NVIDIA RTX PRO 6000 Blackwell 96GB)** (~6.7–10.1 CU/hr, ~$0.67–$1.01/hr) is the **exact same GPU class** Coinbase used to RLVR-train `Qwen3.5-9B` for <$100 and beat Claude Opus 4.5 in production fraud detection.
- **Portfolio Gap to Close:** Your GitHub already demonstrates strong Data Engineering (`f1-pitwall-platform`, `transit-desert-platform`), custom PyTorch & quantitative modeling (`vct-prediction-engine`, `f1-strategy-engine`, `harvest-surprise`), and hosted-API agent orchestration (`home-credit-agent`). Owning the **open-weight model lifecycle end-to-end** (data curation → RLVR/pretraining → rigorous eval → quantized vLLM/GGUF serving → head-to-head cost/latency proof vs. frontier APIs) is the highest-leverage addition you can make.
