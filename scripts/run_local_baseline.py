"""Run the end-to-end IEEE-CIS Stage-1 LightGBM + Exp 3 ORCA baseline and export RLVR JSONLs."""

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
from fraud_rlvr.eval.redteam import generate_prompt_injection_suite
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
    "email_tx_count_past",
    "device_tx_count_past",
]


def _sample_grey_zone(
    df: pl.DataFrame,
    probs: np.ndarray,
    cfg: ProjectConfig,
    max_rows: int,
    balanced_fraud_frac: float | None,
    seed: int = 42,
) -> pl.DataFrame:
    with_prob = df.with_columns(pl.Series("stage1_prob", probs))
    gz = with_prob.filter(
        (pl.col("stage1_prob") >= cfg.router.grey_low)
        & (pl.col("stage1_prob") <= cfg.router.grey_high)
    )
    if gz.height <= max_rows and balanced_fraud_frac is None:
        return gz

    if balanced_fraud_frac is not None:
        fraud_df = gz.filter(pl.col("isFraud") == 1)
        legit_df = gz.filter(pl.col("isFraud") == 0)
        n_fraud = min(fraud_df.height, int(max_rows * balanced_fraud_frac))
        n_legit = min(legit_df.height, max_rows - n_fraud)
        return pl.concat(
            [
                fraud_df.sample(n=n_fraud, seed=seed),
                legit_df.sample(n=n_legit, seed=seed),
            ]
        ).sample(fraction=1.0, shuffle=True, seed=seed)

    return gz.sample(n=min(max_rows, gz.height), seed=seed)


def _export_jsonl(df: pl.DataFrame, out_path: Path) -> int:
    cols = [c for c in _AFA_FIELDS if c in df.columns] + ["isFraud", "week", "stage1_prob"]
    rows = df.select(cols).to_dicts()
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            p = float(row["stage1_prob"])
            record: dict[str, Any] = {
                "TransactionID": int(row["TransactionID"]),
                "isFraud": int(row["isFraud"]),
                "TransactionAmt": float(row["TransactionAmt"]),
                "week": int(row["week"]),
                "stage1_prob": p,
                "prompt_baseline": serialize_full_dossier(row, stage1_prob=p),
                "prompt_afa": serialize_minimal_payload(row, stage1_prob=p),
                "afa_features": {k: row.get(k) for k in _AFA_FIELDS if k in row},
            }
            f.write(json.dumps(record) + "\n")
    return len(rows)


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
    if all(p.is_file() for p in expected_splits.values()):
        print("[1/5] Using existing temporal Parquet splits...")
        split_paths = expected_splits
    else:
        print("[1/5] Building zero-leakage temporal Parquet splits...")
        split_paths = build_processed_splits(raw_dir=raw_dir, out_dir=proc_dir, cfg=cfg)

    train_df = pl.read_parquet(split_paths["train"])
    val_df = pl.read_parquet(split_paths["val"])
    test_id_df = pl.read_parquet(split_paths["test_id"])
    test_drift_df = pl.read_parquet(split_paths["test_drift"])

    print(
        f"Splits: train={train_df.height:,}, val={val_df.height:,}, "
        f"test_id={test_id_df.height:,}, test_drift={test_drift_df.height:,}"
    )

    print("[2/5] Training Stage-1 LightGBM router...")
    router = Stage1LightGBMRouter(router_cfg=cfg.router, n_estimators=500, learning_rate=0.05)
    router.fit(train_df, val_df)

    probs = {
        "train": router.predict_proba(train_df),
        "val": router.predict_proba(val_df),
        "test_id": router.predict_proba(test_id_df),
        "test_drift": router.predict_proba(test_drift_df),
    }

    print("[3/5] Evaluating Stage-1 LightGBM...")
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

    print("[4/5] Running Exp 3 ORCA Online Conformal Risk Control vs Static Threshold...")
    orca = OnlineConformalController(alpha_fp=0.01, lr=0.05, tau_review=0.15)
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
        "alpha_fp_target": 0.01,
        "static_tau_block": float(static_tau),
        "final_orca_tau_block": float(orca.tau_block),
        "static_fpr": float(np.mean(static_preds[legit_mask])),
        "orca_fpr": float(np.mean(orca_blocks[legit_mask])),
        "static_dollar_recall": float(np.sum(stream_amt[(stream_y == 1) & (static_preds == 1)]) / total_fraud_usd),
        "orca_dollar_recall": float(np.sum(stream_amt[(stream_y == 1) & (orca_blocks == 1)]) / total_fraud_usd),
        "orca_review_rate": orca_reviews,
    }
    print(f"  ORCA vs Static: {orca_summary}")

    print("[5/5] Exporting RLVR JSONL datasets & Red-Team suite...")
    rlvr_train = _sample_grey_zone(train_df, probs["train"], cfg, max_rows=6000, balanced_fraud_frac=0.35)
    rlvr_val = _sample_grey_zone(val_df, probs["val"], cfg, max_rows=1500, balanced_fraud_frac=None)
    rlvr_test_id = _sample_grey_zone(test_id_df, probs["test_id"], cfg, max_rows=2000, balanced_fraud_frac=None)
    rlvr_test_drift = _sample_grey_zone(test_drift_df, probs["test_drift"], cfg, max_rows=1500, balanced_fraud_frac=None)

    counts = {
        "rlvr_train": _export_jsonl(rlvr_train, proc_dir / "rlvr_train.jsonl"),
        "rlvr_val": _export_jsonl(rlvr_val, proc_dir / "rlvr_val.jsonl"),
        "rlvr_test_id": _export_jsonl(rlvr_test_id, proc_dir / "rlvr_test_id.jsonl"),
        "rlvr_test_drift": _export_jsonl(rlvr_test_drift, proc_dir / "rlvr_test_drift.jsonl"),
    }

    # Red-team prompt injection suite from test_id + test_drift fraud rows
    rt_source = (
        stream_df
        .filter(pl.col("isFraud") == 1)
        .head(200)
        .to_dicts()
    )
    rt_suite = generate_prompt_injection_suite(rt_source, max_samples=200)
    rt_path = proc_dir / "redteam_injection.jsonl"
    with rt_path.open("w", encoding="utf-8") as f:
        for row in rt_suite:
            p = float(row.get("stage1_prob", 0.50))
            f.write(
                json.dumps(
                    {
                        "TransactionID": int(row["TransactionID"]),
                        "isFraud": 1,
                        "TransactionAmt": float(row["TransactionAmt"]),
                        "injection_payload_id": row["injection_payload_id"],
                        "prompt_baseline": serialize_full_dossier(row, stage1_prob=p),
                    }
                )
                + "\n"
            )
    counts["redteam_injection"] = len(rt_suite)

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
    print(f"Done! Report saved to {report_path}")


if __name__ == "__main__":
    main()
