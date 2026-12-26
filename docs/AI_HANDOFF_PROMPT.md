# Cold-Start Handoff Prompt for a New AI Session

Copy and paste the prompt below into a fresh AI coding agent session on your new laptop after unzipping the project and opening `llm-project-lab` as your workspace:

---

```text
We are continuing work on the IEEE-CIS Fraud RLVR project (`llm-project-lab`, currently at verified v4 SOTA commit `85443e0` with 51/51 passing tests).

First, read these 3 project docs in parallel to get 100% up to speed:
1. `docs/ONBOARDING.md` (environment setup, directory map, Google Drive checkpoint/dataset IDs, and hard-won gotchas)
2. `docs/V5_ROADMAP.md` (verified v4 scoreboard, live A100 single-forward-pass logit-probe breakthrough, full 434k audit findings, prioritized Tier 1 -> Tier 2 -> Tier 3 v5 plan, and empirically refuted approaches to avoid)
3. `GLOSSARY.md` (ubiquitous domain language)

Current state:
- All v4 processed Parquet splits (`data/processed/*.parquet`), `stage1_ensemble_v4.pkl`, and v4 JSONLs (`data/processed/*.jsonl`) are already present locally.
- v4 A100 LoRA checkpoints (`stage2a_sft_lora`, `stage2b_dpo_lora`, `v4_final_lora`) are saved on Google Drive (`MyDrive/llm-project-lab/checkpoints/v4/`).
- No GPU is connected yet.

Next step:
Start with **v5 Tier 1 locally ($0 GPU cost)** using strict TDD (Red-Green-Refactor, atomic commits, `pytest -v` green after every step):
1. Replace `IsotonicRegression` + fixed weights in `src/fraud_rlvr/models/stage1_ensemble.py` with smooth non-negative logit stacking + separate calibration slice (W20) + `log(Amt)` calibration.
2. Apply the causal feature & dossier precision upgrades in `src/fraud_rlvr/data/pipeline.py`, `stage1_lgbm.py`, and `dossier/serializer.py` (`D1_origin` floor, `uid_full_floor_email`, `has_identity_record` / `*_is_null`, `device_age_secs`, proportional class-matched injection sampling, clean OOF parity).
3. Fix ORCA tie-breaking (`method="higher"`) and add Dollar-Risk CRC in `src/fraud_rlvr/experiments/orca_conformal.py`.
4. Re-run `scripts/run_local_baseline.py`, verify the new Stage-1 & ORCA gains, and pause to ask before spinning up a GPU (RunPod A100 80GB or Colab A100) for Tier 2.
```
