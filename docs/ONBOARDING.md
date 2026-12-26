# New-Laptop Onboarding & Setup Guide — IEEE-CIS Fraud RLVR

This guide gets you (or a fresh AI coding agent) from zero to running tests, serving the dashboard, and executing **v5 Tier 1/Tier 2** iterations on a new machine in under 5 minutes.

---

## 1. Prerequisites

- **Git** (`git --version`)
- **uv** (Python package & environment manager — <https://docs.astral.sh/uv/>):
  - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **Python 3.11+** (automatically managed by `uv sync`)
- *(Optional, only if rebuilding Parquet splits from raw CSVs)* **Kaggle CLI** with `~/.kaggle/kaggle.json`
- *(Optional, for GPU Stage-2 training)* **Google Colab (A100/G4)** or **RunPod (`A100 80GB` / `L40S`)**

---

## 2. Quickstart (First 3 Minutes on a New Laptop)

After unzipping `ieee-cis-fraud-rlvr-handoff-v4.zip` (or cloning `https://github.com/SharlEclair/ieee-cis-fraud-rlvr`):

```powershell
# 1. Enter project directory
cd llm-project-lab

# 2. Create virtual environment & install exact pinned dependencies from uv.lock
uv sync

# 3. Verify all 51 unit & FastAPI integration tests pass
.\.venv\Scripts\pytest.exe -v
# (macOS/Linux: ./.venv/bin/pytest -v)

# 4. Launch the FastAPI Investigator & ROI Dashboard (http://127.0.0.1:8000/)
.\.venv\Scripts\uvicorn.exe --app-dir src fraud_rlvr.serving.api:app --reload
# (macOS/Linux: ./.venv/bin/uvicorn --app-dir src fraud_rlvr.serving.api:app --reload)
```

---

## 3. What Is Included in This Handoff Package

| Path | Included in Zip? | Purpose |
|---|:---:|---|
| `.git/` | Yes | Full commit history & `origin` remote (`SharlEclair/ieee-cis-fraud-rlvr`). |
| `src/fraud_rlvr/` | Yes | Core Python package (pipeline, Stage-1 GBDTs, dossier serializer, RLVR rewards, red-team, Exp 1 AFA, Exp 3 ACI ORCA, Exp 4 Conceptors, FastAPI serving). |
| `scripts/` | Yes | `run_local_baseline.py` (local Stage-1 + OOF + JSONL export) and `run_v4_sota_gpu.py` (3-stage GPU SFT → DPO → `dr_grpo` + evals + Exp 4). |
| `tests/` | Yes | 51 automated TDD tests covering zero-leakage temporal logic, proper scoring, red-team metrics, ACI ORCA, Boolean Conceptors, Stage-1 ensemble, and FastAPI endpoints. |
| `reports/` | Yes | Verified JSON benchmarks: `baseline_stage1_benchmark.json`, `v4_sota_results.json`, `rlvr_ablation_results.json`. |
| `docs/` | Yes | `ONBOARDING.md`, `V5_ROADMAP.md`, `AI_HANDOFF_PROMPT.md`, `ADR-001-ieee-cis-fraud-rlvr.md`, `dashboard_preview.png`. |
| `notebooks/` | Yes | Reproducible Colab notebooks (`00`–`04`). |
| `data/processed/` | Yes | **Ready-to-use v4 artifacts:** `train.parquet`, `val.parquet`, `test_id.parquet`, `test_drift.parquet`, `stage1_ensemble_v4.pkl`, and all 5 v4 JSONL datasets (`rlvr_train`, `rlvr_val`, `rlvr_test_id`, `rlvr_test_drift`, `redteam_injection`). |
| `.venv/` | No | Recreated cleanly via `uv sync`. |
| `data/raw/` | No | 1.3 GB raw Kaggle CSVs excluded to keep the zip portable. Not needed unless modifying raw CSV feature extraction (see §4). |

---

## 4. Re-Downloading Raw IEEE-CIS CSVs (Only Needed for Raw Feature Rebuilds)

All v4 Parquet splits are already included in `data/processed/`. If you modify `src/fraud_rlvr/data/pipeline.py` to add new raw columns (such as v5 Tier 1's `D1_origin` floor fix, `uid_full_floor_email`, or `device_age_secs`), you can either:
1. **Compute them directly from the included `data/processed/*.parquet` files** (every raw IEEE-CIS column is already preserved inside the Parquet splits!), OR
2. Download the original Kaggle CSVs into `data/raw/`:
   ```bash
   kaggle competitions download -c ieee-fraud-detection -p data/raw
   unzip data/raw/ieee-fraud-detection.zip -d data/raw
   ```

To re-run the local Stage-1 + ORCA + JSONL export pipeline:
```powershell
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -u scripts\run_local_baseline.py
```

---

## 5. Cloud Assets (Google Drive & GitHub)

No credentials or API keys are stored in this package. Sign into your GitHub / Google / RunPod accounts on the new laptop.

- **GitHub Repository:** `https://github.com/SharlEclair/ieee-cis-fraud-rlvr` (branch `master`)
- **Google Drive Root (`MyDrive/llm-project-lab`, folder ID `1bo2PjYWwOAw4Fu-TAzXIrFmwKtI4Apt4`):**
  - `data/` (`1YqTtXSDCLcW88KGmcAqpeY7HRd4jdSbq`):
    - `rlvr_train.jsonl`: `1zMr6XTwzCFIaNSt4TT6IPZPAP_uOInb5`
    - `rlvr_val.jsonl`: `1jg7M9AG_FQNFLKzL7z-hbmzOMO6ZkX2y`
    - `rlvr_test_id.jsonl`: `1NzLgK2OfNT40GoqavuTmfRTc8iXc-Vuo`
    - `rlvr_test_drift.jsonl`: `1-7Z-vXZJ0BCKJSG8Ogu-KI0y0PhqtNX7`
    - `redteam_injection.jsonl`: `1XbbVGA5ERwhcplDUoYKEj4QObETAev5c`
  - `run_v4_sota_gpu.py`: `1yaNEWp7wIW1xQbsGSWHxHzQQhoYY_Mvu`
  - Saved v4 LoRA Checkpoints (on Drive under `MyDrive/llm-project-lab/checkpoints/v4/`):
    - `stage2a_sft_lora` (Calibrated Rationale-First SFT)
    - `stage2b_dpo_lora` (SecAlign DPO, 0.0% CondFlipRate on `s1>=0.35`)
    - `v4_final_lora` (Final `dr_grpo` 250-step checkpoint)
  - Saved v4 Results: `MyDrive/llm-project-lab/results/v4_sota/v4_sota_results.json`

### Running GPU Stage-2 Training (Colab or RunPod)
```bash
# Install GPU deps (always use /tmp/.uv_cache on Colab — never Drive FUSE!)
uv pip install --system --cache-dir /tmp/.uv_cache unsloth trl pydantic scikit-learn datasets

# Run 3-stage pipeline (supports V4_RESUME=1 to skip completed stages)
V4_MODEL_NAME="Qwen/Qwen3.5-4B" V4_RESUME=1 V4_RLVR_STEPS=250 python -u scripts/run_v4_sota_gpu.py
```
- **GPU recommendation:** `A100 80GB` (best for `Qwen/Qwen3.5-9B` or zero-offload `4B` at ~10s/step; RunPod Community Cloud ~\$1.19–\$1.49/hr) or `L40S 48GB` (~$0.79/hr). On `A100 40GB`, keep `per_device_train_batch_size=4, gradient_accumulation_steps=4` to avoid RAM offloading.

---

## 6. Hard-Won Engineering Gotchas (Read Before Editing!)

1. **`import unsloth` MUST be the very first import** in GPU scripts (before `trl`, `transformers`, `peft`) — gives a ~50% training speedup.
2. **TRL `GRPOTrainer` resets `tok.padding_side = "right"`** during training. Always enforce `tok.padding_side = "left"` inside generation/eval functions, or JSON parse rate collapses.
3. **TRL `DPOTrainer` leaves a `"ref"` PEFT adapter attached.** Delete `"ref"` (or better, `merge_and_unload()` between stages — see `docs/V5_ROADMAP.md` #5!) before initializing `GRPOTrainer`.
4. **Never pass `pyarrow`/pandas to CatBoost** unless `pyarrow` is added to `pyproject.toml`; use float32 NumPy or `catboost.FeaturesData`.
5. **Never point `--cache-dir` to Google Drive FUSE** (`/content/drive/...`) with `uv` — lockfiles fail with `os error 1`. Always use `/tmp/.uv_cache`.
6. **Windows PowerShell 5.1:** Use `;` and `$LASTEXITCODE` (not bash `&&`/`||`), and set `$env:PYTHONPATH="src"` when invoking scripts directly.
