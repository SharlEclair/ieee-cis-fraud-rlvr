# v5 Improvement Roadmap — IEEE-CIS Fraud RLVR

This document consolidates the verified **v4 SOTA baseline** (`85443e0`), the **live A100 single-forward-pass logit-probe breakthrough**, and the **full 434k-row `DeepInvestigator` empirical audit** into an exact, prioritized execution plan for **v5**.

---

## 1. Current Verified v4 Baseline (`85443e0`)

| Component / Benchmark | Key Verified Metrics |
|---|---|
| **Stage-1 LightGBM v4** (`val` / `test_id` / `test_drift`) | ROC `0.9347 / 0.9156 / 0.9180` · PR-AUC `0.6324 / 0.5597 / 0.5972` |
| **Stage-1 Ensemble v4 (Isotonic)** (`test_id` / `test_drift`) | ROC `0.9158 / 0.9128` · PR-AUC `0.5337 / 0.5667` · ECE `0.0052 / 0.0063` |
| **Exp 3 ACI ORCA (`alpha_fp=0.005`)** | Static FPR `0.00734` → **ACI ORCA FPR `0.00510`** (`\$118,326` Net Saved) |
| **Stage-2 v4 Solo (`Qwen3.5-4B`, `test_id[:500]`)** | Parse `100%` · ROC `0.7719` · PR-AUC `0.4574` · F1@0.50 `0.4564` · Brier `0.1235` · ECE `0.0393` |
| **Stage-2 v4 Red-Team (200 paired, 8 held-out templates)** | **`0.00%` Conditional Flip Rate (`0/140`)** · `delta_asr = -0.005` |
| **Live A100 Breakthrough: `Stage-1 + v4 LoRA Logit P("Yes")`** | **1 forward pass (50× faster!)**: `test_id` PR **`0.4530 → 0.4807` (+2.77 pp)**, Brier **`0.1225 → 0.1200`**; `test_drift` PR **`0.6514 → 0.6802` (+2.88 pp)**; CondFlipRate **`1.42%`** |
| **Exp 4 Norm-Scaled Steering (W24 → W25, Layer 20, prefill-only)** | ROC `0.8325 → 0.8344` · PR `0.6873 → 0.6890` · F1@0.35 `0.6098 → 0.6173` · ECE `0.0343 → 0.0281` |

---

## 2. Tier 1 — Immediate Local Fixes (\$0 GPU Cost, Do First)

1. **Delete `IsotonicRegression` & Fixed `(0.40, 0.35, 0.25)` Weights → Smooth Non-Negative Logit Stacking (`stage1_ensemble.py`, `run_local_baseline.py`)**
   - `IsotonicRegression` collapsed 500 `test_id` probabilities into only **33 flat buckets**.
   - **Verified locally on full 434k/62k/38k splits:** Smooth non-negative logit stacking jumps `test_id` overall PR-AUC **`0.5337 → 0.5634` (+2.97 pp)**, `rlvr_test_id` (`n=2000`) grey-zone PR-AUC **`0.4466 → 0.5274` (+8.08 pp)**, `rlvr_test_drift` (`n=1500`) **`0.5498 → 0.5881` (+3.83 pp)**, and ORCA Net Saved **`\$118,326 → \$135,958` (+\$17,632)**.
   - Split `val` cleanly (W18–19 early stopping, W20 calibration/stacking) and add a `log(Amt)` calibration term to fix high-dollar over-prediction.
   - Align `rlvr_train.jsonl` OOF probabilities with the calibrated ensemble and exclude Fold 0 (`W00–04`) and Fold 1 (`W05–09`) bias.

2. **Causal Feature & Dossier Precision Upgrades (`pipeline.py`, `serializer.py`, `stage1_lgbm.py`)**
   - Fix `D1_origin` (`pipeline.py:165`): `floor(DT/86400) - D1` instead of `round(...)` (-28% split-day jitter).
   - Upgrade UID to **`uid_full_floor_email`** (`card1+card2+addr1+D1_origin_floor+P_emaildomain`, **`0.7819` fraud-group purity**, `0` multi-`card2` collisions) and group `RecentHistory` + causal rolling/std/zscore stats + carding-ring causal `nunique` (`card1` per `DeviceInfo`/`P_emaildomain`/`addr1`) on it.
   - Separate `UNSEEN` non-null identity (`7–17%` fraud) from `NULL` (`NO_IDENTITY_RECORD`, `1.8%` fraud): add explicit `has_identity_record`, `DeviceInfo_is_null`, `id_31_is_null`, parsed `browser_version_num`, and **`device_age_secs` (`TransactionDT - first_seen_dt`)** (catches entire new-device bursts!).
   - Leave first-tx `amt_to_*_mean_ratio` as `NaN` (not `1.0`), remove drifting `uid_tx_count_past` from `serializer.py:114`, expose Stage-1 ensemble component spread (`LGBM / XGB / Cat`), and sample injected training rows **proportionally within each class** (`20%` fraud + `20%` legit, fixing the `50% vs 23.9%` label leak).

3. **Fix ORCA Tie-Breaking & Add Dollar-Risk CRC (`orca_conformal.py`)**
   - Replace `np.quantile(..., method="linear")` with **`method="higher"`** so tied scores never violate finite-sample FPR coverage.
   - Add an optional **Dollar-Risk CRC** mode (`L_i = (Amt_i / B) * 1[y_i=0, block]`) + delayed-feedback (7–14 day chargeback lag) benchmark.

---

## 3. Tier 2 — GPU v5 Post-Training (RunPod `A100 80GB` Recommended)

4. **Dual-Head Inference: 1-Pass Logit `P("Yes")` + 2-Param Non-Negative Meta-Stacker (`run_v4_sota_gpu.py`)**
   - Use single-forward-pass `P("Yes")/(P("Yes")+P("No"))` for continuous calibrated ranking (50× faster, verified **+2.77 pp** `test_id` PR-AUC / **+2.88 pp** `test_drift` PR-AUC) and Rationale-First JSON for audit explanations.
   - Fit a **2-parameter constrained non-negative logit blend** (`w1, w2 >= 0`) on all `1,500` `rlvr_val` rows (dropping `addr1_missing`, `log_amt`, `has_recent_history` which caused sign-inversion on `test_id`).

5. **Fix Critical TRL PEFT `ref_model` Bug Between Stages 2a → 2b → 2c (`run_v4_sota_gpu.py`)**
   - **Bug found:** Without `merge_and_unload()` after Stage 2a SFT and Stage 2b DPO, TRL's `disable_adapter()` used the **untrained base `Qwen3.5-4B` (`ECE=0.373`)** as the KL reference policy for BOTH DPO and `dr_grpo`!
   - **Fix:** `merge_and_unload()` between stages, evaluate Stage 2b on `val`/`test_id`, add `optim="adamw_8bit"`, add `V4_RESUME=1` for Stage 2b, implement real `val` checkpoint selection every 100 steps, and evaluate on **full** `rlvr_val (1,500)` / `rlvr_test_id (2,000)` / `rlvr_test_drift (1,500)`.
   - On `A100 80GB`: train **GPU CatBoost (`depth=8`, `2500` iters, `has_time=True`)** + **`TabM`/MLP** for Stage-1 and scale Stage-2 to **`Qwen/Qwen3.5-9B`**.

---

## 4. Tier 3 — Exp 4, Exp 1 AFA & Serving Parity

6. **Exp 4 Zero-Retrain Drift Correction (`activation_steering.py`, `run_v4_sota_gpu.py`)**
   - Use all **882 W24 rows (`61` FNs, 5.5× more than v4's `11`)**, center around global `mu_all`, reconcile the `beta` formula divergence between `activation_steering.py:85` and `run_v4_sota_gpu.py:495`, and benchmark a Ridge residual linear probe on W24 hidden states.
7. **Exp 1 AFA Redesign (`afa_env.py`, `notebooks/02_exp1_afa_tool_rlvr_colab.ipynb`)**
   - Train a **checkout-only Stage-1 prior** (excluding card velocity, email graph, and device identity) so paid tools carry genuine marginal value instead of collapsing to 100% skipping.
8. **Serving Parity (`serving/engine.py`, `serving/api.py`)**
   - Pass `"chat_template_kwargs": {"enable_thinking": False}` in `_run_vllm`, add missing v4 rolling/history fields to `InvestigateRequest`, and clean up mixed-threshold rows in `rlvr_ablation_results.json`.

---

## 5. What NOT to Do (Empirically Refuted on Full 434k Data)

- **Do NOT use `p * sqrt(amt)` inside count-FPR ORCA:** It tripled FP dollars and crashed Net Saved by **-\$31k to -\$56k** (`\$134.6k → \$104.0k` on LGBM; `\$118.3k → \$62.4k` on Isotonic).
- **Do NOT enable default `XGBClassifier(enable_categorical=True)` (`max_cat_threshold=64`):** It degraded `test_id` PR-AUC by **-3.17 pp** (`0.5241 → 0.4924`), and OOV integer IDs crashed it **-19 pp** (`0.3460`). Keep ordinal float + causal frequency encoding, or cap `max_cat_threshold<=16` with `NaN`-only unseen.
- **Do NOT run CPU `depth=6` native-categorical CatBoost:** 6.1× slower (`762s` vs `125s`) and worse OOT (`0.4662` vs `0.4749` PR-AUC). Use GPU CatBoost (`depth=8–10, has_time=True`) instead.
- **Do NOT use `device_tx_count_past == 0` as a new-device flag:** It misses burst txns #2–#20 and has 2.2× *lower* fraud on `test_drift`. Use `device_age_secs = TransactionDT - first_seen_dt` instead.
