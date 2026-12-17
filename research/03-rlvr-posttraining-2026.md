# 03 — Post-Training & RLVR (Reinforcement Learning with Verifiable Rewards) — 2026 SOTA

RLVR is the single highest-ROI technique in 2026 for making a small open-weight model (4B–9B) outperform frontier APIs (Claude Opus / GPT-5 / Gemini Pro) on specialized domain tasks for under $50–$100.

---

## 1. Unified Algorithm Theory (Mid-2026)

A key mid-2026 paper — *"GRPO, Dr. GRPO, and DAPO Are Three Operations on One Number: The Group-Standard-Deviation Identity"* — clarifies the exact relationship between the dominant RLVR algorithms:

| Algorithm | Core Mathematical Operation | Problem It Fixes |
|---|---|---|
| **GRPO** (DeepSeek) | Normalizes group advantage by dividing by group standard deviation $\sigma$: $A_i = (r_i - \mu) / \sigma$ | Removes critic network overhead, but introduces **length bias** and over-weights easy/hard low-variance prompts. |
| **Dr. GRPO** | **Drops $\sigma$ division**: $A_i = r_i - \mu$, and removes per-response length normalization | Eliminates response-length bias and difficulty skew; cleaner, unbiased gradient updates. |
| **DAPO** (ByteDance) | **Filters $\sigma = 0$ unanimous groups** (Dynamic Sampling) + **Clip-Higher** ($\epsilon_{\text{high}} > \epsilon_{\text{low}}$) + token-level policy gradient loss + overlong reward shaping | Prevents entropy collapse, stops wasting compute on all-pass/all-fail rollouts, and preserves exploration. |
| **GSPO** (Qwen) | **Sequence-level** length-normalized importance ratio (instead of per-token ratio) | Dramatically stabilizes long-CoT and MoE training; available in Unsloth/TRL via 1-line `importance_sampling_level="sequence"`. |
| **LUSPO** (2026) | Length-Unbiased Sequence Policy Optimization | Fixes subtle sequence-length bias remaining in GSPO. |

> **Portfolio Gold:** Running a controlled 4-way ablation (**GRPO vs. Dr. GRPO vs. DAPO vs. GSPO**) on the same verifiable task and plotting reward curve, response length, entropy, and held-out accuracy is immediately recognizable to senior AI engineers.

---

## 2. 2026 Open-Source RLVR Frameworks (Colab-Ready)

| Framework | Best For | Key Features |
|---|---|---|
| **Unsloth + TRL (`GRPOTrainer`)** | Single-GPU Colab (L4 / A100 / G4 96GB) | 2× faster, 70% less VRAM; native `Qwen3` / `Qwen3.5` (4B–35B-A3B); 1-line GSPO (`importance_sampling_level="sequence"`), Dr. GRPO, DAPO; direct GGUF / vLLM / Ollama export. |
| **OpenPipe ART (`OpenPipe/ART`)** | Multi-turn agentic RLVR in Python | Clean trajectory/rollout API for wrapping existing Python tools/simulators as RL environments with GRPO. |
| **SkyRL (`skyrl-project/SkyRL`)** | Production async agentic RL (used by Coinbase) | Modular `skyrl-train`, `skyrl-tx` (Tinker API), and `skyrl-gym`; scales cleanly from 1 GPU to clusters. |
| **PrimeIntellect (`prime-rl` + `verifiers`)** | Sandboxed verifiable rollouts | Disaggregated inference orchestrator + trainer with reusable `verifiers` environment abstraction. |

---

## 3. Verifiable Reward Design Best Practices

1. **Deterministic Programmatic Verifiers First:** SQL execution against DuckDB + exact result-set match, unit tests, JSON schema validation, or simulator score (zero reward hacking from LLM judges).
2. **Asymmetric Domain Rewards (Coinbase Pattern):** Reward **dollar-weighted recall** or **risk-adjusted utility** while explicitly penalizing false positives, schema hallucinations, and redundant tool retries.
3. **Strict Temporal / Entity Splits:** Never leak future transactions, SQL templates, or game patches into the training set; report bootstrap confidence intervals and P50/P95 latency alongside accuracy.
4. **Serving Parity:** Always benchmark the **quantized serving artifact** (`vLLM` FP8/AWQ or `llama.cpp` GGUF) — not just unquantized PyTorch eager mode — against frontier APIs on latency and $/1M requests.
