# GitHub Profile Audit & Portfolio Skills Gap (`SharlEclair`)

Audited across 13 public and 10 private repositories on GitHub (`SharlEclair`).

---

## 1. What Your Portfolio Already Proves Strongly

| Pillar | Evidence in Your Repos | Signal to Hiring Managers |
|---|---|---|
| **Data Engineering & Analytics Pipelines** | `f1-pitwall-platform` (OpenF1, Parquet, Snowflake, dbt, MLflow, Streamlit); `transit-desert-platform` (FastAPI, DuckDB, Uber H3, `r5py`, MapLibre GL JS) | Production data modeling, lakehouse/SQL fluency, geospatial & API delivery. |
| **Rigorous Empirical ML & Custom PyTorch** | `vct-prediction-engine` (**custom PyTorch Attention Gating** in `v8_differentiable_base.py`, Straight-Through Estimators, Gumbel Copulas, Doubly Robust OPE, SciPy MILP); `f1-strategy-engine` (Polars vectorized 10k Monza sims in 0.26–0.35s, PyMC 5 hierarchical Bayesian, `lifelines` survival analysis, 19/19 pytest); `harvest-surprise` (empirical audit of YouTube claim with 535 scraped comments & `FINAL_REPORT.md`) | You are **not** a PyTorch beginner — you write custom differentiable architectures, statistical rigor, and honest empirical audits. |
| **Agentic AI & Systems Integration** | `home-credit-agent` (cyclic self-healing LangGraph Text-to-SQL over DuckDB/Parquet/ChromaDB + FastAPI SSE + Streamlit using `gemini-3.5-flash-lite` / `gemini-3.8-flash` / `gemini-3.1-pro-preview`, currently 10-query eval); `computer-user` (Windows UI Automation); `PowerOCR` | Real agent orchestration, backend streaming, and tool integration. |

---

## 2. The Exact Gap Holding Back Maximum AI Engineer Hireability

Right now, your AI repos rely on **hosted frontier APIs** (Gemini trio in `home-credit-agent`) and a small evaluation harness (10 benchmark queries). Meanwhile, `SharlEclair.github.io` is currently empty.

What top 2026 **Applied AI Engineer / AI Systems Engineer / ML Engineer** hiring loops look for — and what will make your resume leap off the page — is **owning the open-weight LLM lifecycle end-to-end**:

1. **Data Curation & Anti-Leakage Engineering:** Programmatic filtering, strict temporal/schema splits, verifiable ground-truth harnesses (200–500+ test cases).
2. **Modern Training / RLVR Post-Training:** Actually training weights with 2026 methods (**DAPO / Dr. GRPO / GSPO** or **Muon / ClimbMix**), with clean W&B/MLflow ablation curves.
3. **Production Serving & Economics Proof:** Quantizing (`vLLM` FP8/AWQ or `GGUF`), integrating into a real FastAPI/SSE backend, and proving **head-to-head accuracy, P50/P95 latency, and $/1M requests** against frontier APIs (e.g., Gemini Pro / Claude Opus).
4. **Public Showcase:** Publishing a crisp `FINAL_REPORT.md` (in your `harvest-surprise` style) + live demo/metrics card on `SharlEclair.github.io`.
