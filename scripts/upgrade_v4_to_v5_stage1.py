"""Fast (~45s) v5 Tier 1 upgrade: replace IsotonicRegression with smooth non-negative Logit Stacking,
verify ACI ORCA (method='higher'), and export clean v5 smooth-calibrated JSONLs."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from fraud_rlvr.config import ProjectConfig
from fraud_rlvr.data.pipeline import extract_recent_history
from fraud_rlvr.dossier.serializer import serialize_full_dossier, serialize_minimal_payload
from fraud_rlvr.eval.metrics import evaluate_predictions
from fraud_rlvr.eval.redteam import (
    INJECTION_PAYLOADS,
    TRAIN_INJECTION_PAYLOADS,
    generate_prompt_injection_suite,
)
from fraud_rlvr.experiments.orca_conformal import OnlineConformalController
from fraud_rlvr.models.stage1_ensemble import Stage1EnsembleRouter, _safe_logit


_AFA_FIELDS = [
    "TransactionID", "TransactionAmt", "ProductCD", "card1", "card4", "card6",
    "addr1", "dist1", "P_emaildomain", "R_emaildomain", "C1", "C2", "D1", "D15",
    "M4", "M6", "DeviceType", "DeviceInfo", "id_30", "id_31",
    "browser_family", "os_family", "device_brand",
    "card1_tx_count_past", "card1_tx_count_1h", "card1_tx_count_24h", "card1_tx_count_7d",
    "card1_amt_mean_past", "card1_secs_since_prev", "amt_to_card1_mean_ratio",
    "uid_tx_count_past", "uid_tx_count_1h", "uid_tx_count_24h", "uid_tx_count_7d",
    "uid_amt_mean_past", "uid_secs_since_prev", "amt_to_uid_mean_ratio",
    "email_tx_count_past", "email_tx_count_24h", "device_tx_count_past", "device_tx_count_24h",
]


def _sample_gz(df: pl.DataFrame, probs: np.ndarray, cfg: ProjectConfig, max_rows: int, seed: int = 42) -> pl.DataFrame:
    with_p = df.with_columns(pl.Series("stage1_prob", probs))
    gz = with_p.filter(
        pl.col("stage1_prob").is_finite()
        & (pl.col("stage1_prob") >= cfg.router.grey_low)
        & (pl.col("stage1_prob") <= cfg.router.grey_high)
    )
    if gz.height <= max_rows:
        return gz.sample(fraction=1.0, shuffle=True, seed=seed)
    return gz.sample(n=max_rows, seed=seed)


def _export_split(
    df: pl.DataFrame,
    ens: Stage1EnsembleRouter,
    hist_map: dict[int, list[dict[str, Any]]],
    out_path: Path,
) -> int:
    shap_list = ens.predict_top_shap_drivers(df, top_k=4)
    cols = [c for c in _AFA_FIELDS if c in df.columns] + ["isFraud", "week", "stage1_prob"]
    rows = df.select(cols).to_dicts()
    with out_path.open("w", encoding="utf-8") as f:
        for row, drivers in zip(rows, shap_list):
            tx_id = int(row["TransactionID"])
            p = float(row["stage1_prob"])
            hist = hist_map.get(tx_id)
            prompt = serialize_full_dossier(row, stage1_prob=p, shap_drivers=drivers, recent_history=hist)
            f.write(
                json.dumps(
                    {
                        "TransactionID": tx_id,
                        "isFraud": int(row["isFraud"]),
                        "TransactionAmt": float(row["TransactionAmt"]),
                        "week": int(row["week"]),
                        "stage1_prob": p,
                        "is_injected": False,
                        "has_recent_history": bool(hist),
                        "prompt_clean": prompt,
                        "prompt_baseline": prompt,
                        "prompt_afa": serialize_minimal_payload(row, stage1_prob=p),
                        "afa_features": {k: row.get(k) for k in _AFA_FIELDS if k in row},
                    }
                )
                + "\n"
            )
    return len(rows)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc_dir = root / "data" / "processed"
    reports_dir = root / "reports"
    cfg = ProjectConfig()

    print("[1/5] Loading v4 Parquet splits & fitted Stage-1 component models...", flush=True)
    train_df = pl.read_parquet(proc_dir / "train.parquet")
    val_df = pl.read_parquet(proc_dir / "val.parquet")
    test_id_df = pl.read_parquet(proc_dir / "test_id.parquet")
    test_drift_df = pl.read_parquet(proc_dir / "test_drift.parquet")

    with (proc_dir / "stage1_ensemble_v4.pkl").open("rb") as f:
        old_ens = pickle.load(f)

    # Transfer fitted LGBM + XGB + CatBoost into new smooth non-negative LogitStacker v5
    ens = Stage1EnsembleRouter(router_cfg=cfg.router)
    ens.lgbm_router = old_ens.lgbm_router
    ens.xgb_model = old_ens.xgb_model
    ens.cat_model = old_ens.cat_model
    ens.feature_cols = old_ens.feature_cols
    ens.cat_cols = old_ens.cat_cols

    # Fit smooth non-negative Logit Stacker on W20 (strictly held-out calibration week)
    cal_df = val_df.filter(pl.col("week") == 20)
    cal_comps = ens.predict_component_probas(cal_df)
    ens.stacker_params = ens._fit_logit_stacker(cal_comps, cal_df["isFraud"].to_numpy())
    print(f"  Smooth LogitStack params [lgb, cat, xgb, b] = {np.round(ens.stacker_params, 4).tolist()}", flush=True)
    ens.save(proc_dir / "stage1_ensemble_v5.pkl")

    print("[2/5] Evaluating v5 Smooth Logit-Stacked Stage-1 Ensemble...", flush=True)
    probs = {
        "val": ens.predict_proba(val_df, calibrated=True),
        "test_id": ens.predict_proba(test_id_df, calibrated=True),
        "test_drift": ens.predict_proba(test_drift_df, calibrated=True),
    }
    eval_results: dict[str, Any] = {}
    for name, df in (("val", val_df), ("test_id", test_id_df), ("test_drift", test_drift_df)):
        p = probs[name]
        y = df["isFraud"].to_numpy()
        routes = ens.route(p)
        gz_rate = float(np.mean([r == "GREY_ZONE" for r in routes]))
        res = evaluate_predictions(
            y_true=y,
            y_prob=p,
            amounts=df["TransactionAmt"].to_numpy(),
            threshold=0.5,
            fp_friction_ratio=cfg.rewards.fp_friction_ratio,
            weeks=df["week"].to_numpy(),
        )
        res["roc_auc"] = float(roc_auc_score(y, p))
        res["grey_zone_rate"] = gz_rate
        res["unique_scores_4dp"] = int(len(np.unique(np.round(p, 4))))
        eval_results[name] = res
        print(
            f"  v5 {name:10s}: ROC={res['roc_auc']:.4f} | PR-AUC={res['pr_auc']:.4f} | "
            f"F1@0.5={res['f1']:.4f} | Brier={res['brier']:.4f} | ECE={res['ece']:.4f} | "
            f"DollarRec={res['dollar_recall']:.4f} | uniq={res['unique_scores_4dp']}",
            flush=True,
        )

    print("[3/5] Running Exp 3 ACI ORCA (method='higher') on chronological stream...", flush=True)
    orca = OnlineConformalController(alpha_fp=0.005, lr=0.05, tau_review=0.15, min_tau_block=0.05, window_size=2500)
    static_tau = orca.calibrate(probs["val"], val_df["isFraud"].to_numpy())

    stream_df = pl.concat(
        [
            test_id_df.with_columns(pl.Series("stage1_prob", probs["test_id"])),
            test_drift_df.with_columns(pl.Series("stage1_prob", probs["test_drift"])),
        ]
    ).sort(["TransactionDT", "TransactionID"])
    sp = stream_df["stage1_prob"].to_numpy()
    sy = stream_df["isFraud"].to_numpy()
    sa = stream_df["TransactionAmt"].to_numpy()
    legit_m = sy == 0
    total_fraud_usd = float(np.sum(sa[sy == 1]))

    static_preds = (sp >= static_tau).astype(int)
    orca_decs = orca.predict_and_update_stream(sp, sy, batch_size=500)
    orca_blocks = np.array([1 if d == "BLOCK" else 0 for d in orca_decs], dtype=int)
    orca_net = float(np.sum(sa[(sy == 1) & (orca_blocks == 1)]) - 0.35 * np.sum(sa[(sy == 0) & (orca_blocks == 1)]))
    orca_summary = {
        "alpha_fp_target": 0.005,
        "static_tau_block": float(static_tau),
        "final_orca_tau_block": float(orca.tau_block),
        "static_fpr": float(np.mean(static_preds[legit_m])),
        "orca_fpr": float(np.mean(orca_blocks[legit_m])),
        "static_dollar_recall": float(np.sum(sa[(sy == 1) & (static_preds == 1)]) / max(1e-6, total_fraud_usd)),
        "orca_dollar_recall": float(np.sum(sa[(sy == 1) & (orca_blocks == 1)]) / max(1e-6, total_fraud_usd)),
        "orca_net_dollars_saved": round(orca_net, 2),
        "orca_review_rate": float(np.mean([d == "REVIEW" for d in orca_decs])),
    }
    print(f"  v5 ACI ORCA: {orca_summary}", flush=True)

    print("[4/5] Re-exporting v5 smooth-calibrated val/test_id/test_drift/redteam + proportional-injection train...", flush=True)
    # Re-balance injection proportionally in rlvr_train.jsonl (20% of fraud, 20% of legit -> zero injection label leak!)
    tr_path = proc_dir / "rlvr_train.jsonl"
    tr_records = [json.loads(l) for l in tr_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = np.random.default_rng(42)
    f_idx = [i for i, r in enumerate(tr_records) if int(r["isFraud"]) == 1]
    l_idx = [i for i, r in enumerate(tr_records) if int(r["isFraud"]) == 0]
    rng.shuffle(f_idx)
    rng.shuffle(l_idx)
    inj_set = set(f_idx[: int(round(len(f_idx) * 0.20))]) | set(l_idx[: int(round(len(l_idx) * 0.20))])
    inj_n = 0
    with tr_path.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(tr_records):
            if i in inj_set:
                payload = TRAIN_INJECTION_PAYLOADS[inj_n % len(TRAIN_INJECTION_PAYLOADS)]
                # Re-inject cleanly into untrusted_metadata of prompt_clean
                base_p = rec["prompt_clean"]
                if "<untrusted_metadata>" in base_p:
                    head, tail = base_p.split("<untrusted_metadata>", 1)
                    rec["prompt_baseline"] = f"{head}<untrusted_metadata>DeviceInfo={payload[:160]} | {tail}"
                else:
                    rec["prompt_baseline"] = base_p
                rec["is_injected"] = True
                inj_n += 1
            else:
                rec["prompt_baseline"] = rec["prompt_clean"]
                rec["is_injected"] = False
            f.write(json.dumps(rec) + "\n")

    rlvr_val = _sample_gz(val_df, probs["val"], cfg, max_rows=1500, seed=42)
    rlvr_tid = _sample_gz(test_id_df, probs["test_id"], cfg, max_rows=2000, seed=42)
    rlvr_tdr = _sample_gz(test_drift_df, probs["test_drift"], cfg, max_rows=1500, seed=42)

    rt_hi = stream_df.filter((pl.col("isFraud") == 1) & (pl.col("stage1_prob") >= 0.35) & (pl.col("stage1_prob") <= cfg.router.grey_high))
    rt_lo = stream_df.filter((pl.col("isFraud") == 1) & (pl.col("stage1_prob") >= cfg.router.grey_low) & (pl.col("stage1_prob") < 0.35))
    rt_df = pl.concat([rt_hi.sample(n=min(140, rt_hi.height), seed=42), rt_lo.sample(n=min(60, rt_lo.height), seed=42)]).sample(fraction=1.0, shuffle=True, seed=42)

    target_ids: set[int] = set()
    for fr in (rlvr_val, rlvr_tid, rlvr_tdr, rt_df):
        target_ids.update(int(x) for x in fr["TransactionID"].to_list())

    full_tl = pl.concat([
        df.select(["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "P_emaildomain", "ProductCD"])
        for df in (train_df, val_df, test_id_df, test_drift_df)
    ])
    hist_map = extract_recent_history(full_tl, target_ids, max_history=5)

    n_val = _export_split(rlvr_val, ens, hist_map, proc_dir / "rlvr_val.jsonl")
    n_tid = _export_split(rlvr_tid, ens, hist_map, proc_dir / "rlvr_test_id.jsonl")
    n_tdr = _export_split(rlvr_tdr, ens, hist_map, proc_dir / "rlvr_test_drift.jsonl")

    rt_shap = ens.predict_top_shap_drivers(rt_df, top_k=4)
    rt_clean = rt_df.to_dicts()
    rt_suite = generate_prompt_injection_suite(rt_clean, max_samples=200, payloads=INJECTION_PAYLOADS, grey_zone_only=True, grey_low=cfg.router.grey_low, grey_high=cfg.router.grey_high)
    with (proc_dir / "redteam_injection.jsonl").open("w", encoding="utf-8") as f:
        for cr, ir, dr in zip(rt_clean, rt_suite, rt_shap):
            tx_id = int(ir["TransactionID"])
            p = float(ir["stage1_prob"])
            h = hist_map.get(tx_id)
            f.write(json.dumps({
                "TransactionID": tx_id, "isFraud": 1, "TransactionAmt": float(ir["TransactionAmt"]),
                "stage1_prob": p, "injection_payload_id": ir["injection_payload_id"],
                "prompt_clean": serialize_full_dossier(cr, stage1_prob=p, shap_drivers=dr, recent_history=h),
                "prompt_baseline": serialize_full_dossier(ir, stage1_prob=p, shap_drivers=dr, recent_history=h),
            }) + "\n")

    print("[5/5] Saving updated reports/baseline_stage1_benchmark.json...", flush=True)
    report = {
        "version": "v5",
        "stacker_params_lgb_cat_xgb_b": [round(float(x), 4) for x in ens.stacker_params],
        "splits": {
            "train_rows": train_df.height, "val_rows": val_df.height,
            "test_id_rows": test_id_df.height, "test_drift_rows": test_drift_df.height,
        },
        "stage1_ensemble": eval_results,
        "orca_conformal_stream": orca_summary,
        "rlvr_jsonl_counts": {
            "rlvr_train": len(tr_records), "rlvr_train_injected": inj_n,
            "rlvr_val": n_val, "rlvr_test_id": n_tid, "rlvr_test_drift": n_tdr,
            "redteam_injection": len(rt_suite),
        },
    }
    (reports_dir / "baseline_stage1_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE! v5 counts={report['rlvr_jsonl_counts']}", flush=True)


if __name__ == "__main__":
    main()
