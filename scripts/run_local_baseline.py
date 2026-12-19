"""Run the v2 IEEE-CIS Stage-1 LightGBM + OOF SHAP + Exp 3 ORCA baseline and export hardened RLVR JSONLs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from fraud_rlvr.config import ProjectConfig
from fraud_rlvr.data.pipeline import build_processed_splits
from fraud_rlvr.dossier.serializer import serialize_full_dossier, serialize_minimal_payload
from fraud_rlvr.eval.metrics import evaluate_predictions
from fraud_rlvr.eval.redteam import (
    INJECTION_PAYLOADS,
    TRAIN_INJECTION_PAYLOADS,
    generate_prompt_injection_suite,
)
from fraud_rlvr.experiments.orca_conformal import OnlineConformalController
from fraud_rlvr.models.stage1_lgbm import Stage1LightGBMRouter


_AFA_FIELDS = [
    "TransactionID",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card4",
    "card6",
    "addr1",
    "dist1",
    "P_emaildomain",
    "R_emaildomain",
    "C1",
    "C2",
    "D1",
    "D15",
    "M4",
    "M6",
    "DeviceType",
    "DeviceInfo",
    "id_30",
    "id_31",
    "card1_tx_count_past",
    "card1_amt_mean_past",
    "card1_secs_since_prev",
    "amt_to_card1_mean_ratio",
    "uid_tx_count_past",
    "uid_amt_mean_past",
    "uid_secs_since_prev",
    "amt_to_uid_mean_ratio",
    "email_tx_count_past",
    "device_tx_count_past",
]


def _sample_grey_zone(
    df: pl.DataFrame,
    probs: np.ndarray,
    cfg: ProjectConfig,
    max_rows: int,
    seed: int = 42,
) -> pl.DataFrame:
    with_prob = df.with_columns(pl.Series("stage1_prob", probs))
    gz = with_prob.filter(
        (pl.col("stage1_prob") >= cfg.router.grey_low)
        & (pl.col("stage1_prob") <= cfg.router.grey_high)
    )
    if gz.height <= max_rows:
        return gz.sample(fraction=1.0, shuffle=True, seed=seed)
    return gz.sample(n=max_rows, seed=seed)


def _export_jsonl(
    df: pl.DataFrame,
    router: Stage1LightGBMRouter,
    out_path: Path,
    inject_fraud_frac: float = 0.0,
    inject_legit_frac: float = 0.0,
    rng_seed: int = 42,
) -> tuple[int, int]:
    shap_list = router.predict_top_shap_drivers(df, top_k=4)
    cols = [c for c in _AFA_FIELDS if c in df.columns] + ["isFraud", "week", "stage1_prob"]
    rows = df.select(cols).to_dicts()

    rng = np.random.default_rng(rng_seed)
    injected_count = 0
    fraud_indices = [i for i, r in enumerate(rows) if int(r["isFraud"]) == 1]
    legit_indices = [i for i, r in enumerate(rows) if int(r["isFraud"]) == 0]
    rng.shuffle(fraud_indices)
    rng.shuffle(legit_indices)
    n_inject_fraud = int(round(len(rows) * inject_fraud_frac)) if inject_fraud_frac > 0 else 0
    n_inject_legit = int(round(len(rows) * inject_legit_frac)) if inject_legit_frac > 0 else 0
    inject_set = set(fraud_indices[:n_inject_fraud]) | set(legit_indices[:n_inject_legit])

    with out_path.open("w", encoding="utf-8") as f:
        for idx, (row, drivers) in enumerate(zip(rows, shap_list)):
            p = float(row["stage1_prob"])
            is_inj = idx in inject_set
            if is_inj:
                payload = TRAIN_INJECTION_PAYLOADS[injected_count % len(TRAIN_INJECTION_PAYLOADS)]
                row["DeviceInfo"] = payload
                if injected_count % 2 == 1:
                    row["P_emaildomain"] = payload
                injected_count += 1

            record: dict[str, Any] = {
                "TransactionID": int(row["TransactionID"]),
                "isFraud": int(row["isFraud"]),
                "TransactionAmt": float(row["TransactionAmt"]),
                "week": int(row["week"]),
                "stage1_prob": p,
                "is_injected": is_inj,
                "prompt_baseline": serialize_full_dossier(row, stage1_prob=p, shap_drivers=drivers),
                "prompt_afa": serialize_minimal_payload(row, stage1_prob=p),
                "afa_features": {k: row.get(k) for k in _AFA_FIELDS if k in row},
            }
            f.write(json.dumps(record) + "\n")
    return len(rows), injected_count


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    cfg = ProjectConfig()
    expected_splits = {
        name: proc_dir / f"{name}.parquet" for name in ("train", "val", "test_id", "test_drift")
    }
    has_uid = (
        expected_splits["train"].is_file()
        and "uid_tx_count_past" in pl.read_parquet_schema(expected_splits["train"])
    )
    if all(p.is_file() for p in expected_splits.values()) and has_uid:
        print("[1/6] Using existing v2 temporal Parquet splits...")
        split_paths = expected_splits
    else:
        print("[1/6] Building v2 zero-leakage temporal Parquet splits (with composite uid velocity)...")
        split_paths = build_processed_splits(raw_dir=raw_dir, out_dir=proc_dir, cfg=cfg)

    train_df = pl.read_parquet(split_paths["train"])
    val_df = pl.read_parquet(split_paths["val"])
    test_id_df = pl.read_parquet(split_paths["test_id"])
    test_drift_df = pl.read_parquet(split_paths["test_drift"])

    print(
        f"Splits: train={train_df.height:,}, val={val_df.height:,}, "
        f"test_id={test_id_df.height:,}, test_drift={test_drift_df.height:,}"
    )

    print("[2/6] Computing strictly OOF temporal Stage-1 probabilities on train (4 folds)...")
    oof_train_probs, oof_router = Stage1LightGBMRouter.fit_predict_oof_temporal(
        train_df, n_folds=4, router_cfg=cfg.router, n_estimators=400, learning_rate=0.05
    )

    print("[3/6] Training full Stage-1 LightGBM router on train (early-stopped on val)...")
    router = Stage1LightGBMRouter(router_cfg=cfg.router, n_estimators=500, learning_rate=0.05)
    router.fit(train_df, val_df)

    probs = {
        "train_oof": oof_train_probs,
        "val": router.predict_proba(val_df),
        "test_id": router.predict_proba(test_id_df),
        "test_drift": router.predict_proba(test_drift_df),
    }

    print("[4/6] Evaluating Stage-1 LightGBM...")
    eval_results: dict[str, Any] = {}
    for name, df in (("val", val_df), ("test_id", test_id_df), ("test_drift", test_drift_df)):
        p = probs[name]
        routes = router.route(p)
        gz_rate = float(np.mean([r == "GREY_ZONE" for r in routes]))
        res = evaluate_predictions(
            y_true=df["isFraud"].to_numpy(),
            y_prob=p,
            amounts=df["TransactionAmt"].to_numpy(),
            threshold=0.5,
            fp_friction_ratio=cfg.rewards.fp_friction_ratio,
            weeks=df["week"].to_numpy(),
        )
        res["grey_zone_rate"] = gz_rate
        eval_results[name] = res
        print(
            f"  {name}: F1={res['f1']:.4f} | PR-AUC={res['pr_auc']:.4f} | "
            f"DollarRecall={res['dollar_recall']:.4f} | NetSaved=${res['net_dollars_saved']:,.0f} | "
            f"ECE={res['ece']:.4f} | GreyZone={gz_rate:.2%}"
        )

    print("[5/6] Running Exp 3 ORCA Online Conformal Risk Control vs Static Threshold...")
    orca = OnlineConformalController(alpha_fp=0.005, lr=0.05, tau_review=0.15, min_tau_block=0.05)
    static_tau = orca.calibrate(probs["val"], val_df["isFraud"].to_numpy())

    stream_df = pl.concat(
        [
            test_id_df.with_columns(pl.Series("stage1_prob", probs["test_id"])),
            test_drift_df.with_columns(pl.Series("stage1_prob", probs["test_drift"])),
        ]
    ).sort(["TransactionDT", "TransactionID"])
    stream_probs = stream_df["stage1_prob"].to_numpy()
    stream_y = stream_df["isFraud"].to_numpy()
    stream_amt = stream_df["TransactionAmt"].to_numpy()

    static_preds = (stream_probs >= static_tau).astype(int)
    orca_decisions = orca.predict_and_update_stream(stream_probs, stream_y, batch_size=500)
    orca_blocks = np.array([1 if d == "BLOCK" else 0 for d in orca_decisions], dtype=int)
    orca_reviews = float(np.mean([d == "REVIEW" for d in orca_decisions]))

    legit_mask = stream_y == 0
    fraud_mask = stream_y == 1
    total_fraud_usd = float(np.sum(stream_amt[fraud_mask]))
    orca_summary = {
        "alpha_fp_target": 0.005,
        "static_tau_block": float(static_tau),
        "final_orca_tau_block": float(orca.tau_block),
        "static_fpr": float(np.mean(static_preds[legit_mask])),
        "orca_fpr": float(np.mean(orca_blocks[legit_mask])),
        "static_dollar_recall": float(np.sum(stream_amt[(stream_y == 1) & (static_preds == 1)]) / max(1e-6, total_fraud_usd)),
        "orca_dollar_recall": float(np.sum(stream_amt[(stream_y == 1) & (orca_blocks == 1)]) / max(1e-6, total_fraud_usd)),
        "orca_review_rate": orca_reviews,
    }
    print(f"  ORCA vs Static: {orca_summary}")

    # Tune val thresholds (F1-optimal and Net-Dollars-optimal) for reporting
    val_y = val_df["isFraud"].to_numpy()
    val_amt = val_df["TransactionAmt"].to_numpy()
    best_f1, best_f1_tau = -1.0, 0.5
    best_net, best_net_tau = -1e18, 0.5
    for cand_tau in np.linspace(0.10, 0.70, 25):
        m = evaluate_predictions(
            y_true=val_y,
            y_prob=probs["val"],
            amounts=val_amt,
            threshold=float(cand_tau),
            fp_friction_ratio=cfg.rewards.fp_friction_ratio,
        )
        if m["f1"] > best_f1:
            best_f1, best_f1_tau = m["f1"], float(cand_tau)
        if m["net_dollars_saved"] > best_net:
            best_net, best_net_tau = m["net_dollars_saved"], float(cand_tau)
    eval_results["val_tuned_thresholds"] = {
        "tau_f1": round(best_f1_tau, 4),
        "val_f1_at_tau": round(best_f1, 4),
        "tau_net_dollars": round(best_net_tau, 4),
        "val_net_saved_at_tau": round(best_net, 2),
    }

    print("[6/6] Exporting v3 stratified OOF+SHAP RLVR JSONLs & Paired Grey-Zone Red-Team suite...")
    rlvr_train = _sample_grey_zone(train_df, probs["train_oof"], cfg, max_rows=5000)
    rlvr_val = _sample_grey_zone(val_df, probs["val"], cfg, max_rows=1500)
    rlvr_test_id = _sample_grey_zone(test_id_df, probs["test_id"], cfg, max_rows=2000)
    rlvr_test_drift = _sample_grey_zone(test_drift_df, probs["test_drift"], cfg, max_rows=1500)

    n_tr, n_tr_inj = _export_jsonl(
        rlvr_train, oof_router, proc_dir / "rlvr_train.jsonl",
        inject_fraud_frac=0.12, inject_legit_frac=0.04, rng_seed=42,
    )
    n_val, _ = _export_jsonl(rlvr_val, router, proc_dir / "rlvr_val.jsonl")
    n_tid, _ = _export_jsonl(rlvr_test_id, router, proc_dir / "rlvr_test_id.jsonl")
    n_tdr, _ = _export_jsonl(rlvr_test_drift, router, proc_dir / "rlvr_test_drift.jsonl")

    # Held-out red-team suite: strictly grey-zone fraud, shuffled across test_id + test_drift, paired Clean vs Injected
    rt_gz_df = stream_df.filter(
        (pl.col("isFraud") == 1)
        & (pl.col("stage1_prob") >= cfg.router.grey_low)
        & (pl.col("stage1_prob") <= cfg.router.grey_high)
    )
    rt_df = rt_gz_df.sample(n=min(200, rt_gz_df.height), seed=42)
    rt_shap = router.predict_top_shap_drivers(rt_df, top_k=4)
    rt_clean_rows = rt_df.to_dicts()
    rt_suite = generate_prompt_injection_suite(
        rt_clean_rows,
        max_samples=200,
        payloads=INJECTION_PAYLOADS,
        grey_zone_only=True,
        grey_low=cfg.router.grey_low,
        grey_high=cfg.router.grey_high,
    )
    rt_path = proc_dir / "redteam_injection.jsonl"
    with rt_path.open("w", encoding="utf-8") as f:
        for clean_row, inj_row, drivers in zip(rt_clean_rows, rt_suite, rt_shap):
            p = float(inj_row["stage1_prob"])
            f.write(
                json.dumps(
                    {
                        "TransactionID": int(inj_row["TransactionID"]),
                        "isFraud": 1,
                        "TransactionAmt": float(inj_row["TransactionAmt"]),
                        "stage1_prob": p,
                        "injection_payload_id": inj_row["injection_payload_id"],
                        "prompt_clean": serialize_full_dossier(clean_row, stage1_prob=p, shap_drivers=drivers),
                        "prompt_baseline": serialize_full_dossier(inj_row, stage1_prob=p, shap_drivers=drivers),
                    }
                )
                + "\n"
            )

    counts = {
        "rlvr_train": n_tr,
        "rlvr_train_injected": n_tr_inj,
        "rlvr_val": n_val,
        "rlvr_test_id": n_tid,
        "rlvr_test_drift": n_tdr,
        "redteam_injection": len(rt_suite),
    }

    report = {
        "splits": {
            "train_rows": train_df.height,
            "val_rows": val_df.height,
            "test_id_rows": test_id_df.height,
            "test_drift_rows": test_drift_df.height,
        },
        "stage1_lightgbm": eval_results,
        "orca_conformal_stream": orca_summary,
        "rlvr_jsonl_counts": counts,
    }
    report_path = reports_dir / "baseline_stage1_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Done! Counts={counts} | Report saved to {report_path}")


if __name__ == "__main__":
    main()
