"""Run the v4 IEEE-CIS Stage-1 Multi-GBDT Ensemble + Clean OOF + RecentHistory + ACI ORCA pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from fraud_rlvr.config import ProjectConfig
from fraud_rlvr.data.pipeline import build_processed_splits, extract_recent_history
from fraud_rlvr.dossier.serializer import serialize_full_dossier, serialize_minimal_payload
from fraud_rlvr.eval.metrics import evaluate_predictions
from fraud_rlvr.eval.redteam import (
    INJECTION_PAYLOADS,
    TRAIN_INJECTION_PAYLOADS,
    generate_prompt_injection_suite,
)
from fraud_rlvr.experiments.orca_conformal import OnlineConformalController
from fraud_rlvr.models.stage1_ensemble import Stage1EnsembleRouter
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
    "browser_family",
    "os_family",
    "device_brand",
    "card1_tx_count_past",
    "card1_tx_count_1h",
    "card1_tx_count_24h",
    "card1_tx_count_7d",
    "card1_amt_mean_past",
    "card1_secs_since_prev",
    "amt_to_card1_mean_ratio",
    "uid_tx_count_past",
    "uid_tx_count_1h",
    "uid_tx_count_24h",
    "uid_tx_count_7d",
    "uid_amt_mean_past",
    "uid_secs_since_prev",
    "amt_to_uid_mean_ratio",
    "email_tx_count_past",
    "email_tx_count_24h",
    "device_tx_count_past",
    "device_tx_count_24h",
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
        pl.col("stage1_prob").is_finite()
        & (pl.col("stage1_prob") >= cfg.router.grey_low)
        & (pl.col("stage1_prob") <= cfg.router.grey_high)
    )
    if gz.height <= max_rows:
        return gz.sample(fraction=1.0, shuffle=True, seed=seed)
    return gz.sample(n=max_rows, seed=seed)


def _export_jsonl(
    df: pl.DataFrame,
    shap_list: list[dict[str, list[str]]],
    recent_history_map: dict[int, list[dict[str, Any]]],
    out_path: Path,
    inject_fraud_frac: float = 0.0,
    inject_legit_frac: float = 0.0,
    rng_seed: int = 42,
) -> tuple[int, int]:
    cols = [c for c in _AFA_FIELDS if c in df.columns] + ["isFraud", "week", "stage1_prob"]
    rows = df.select(cols).to_dicts()

    rng = np.random.default_rng(rng_seed)
    injected_count = 0
    fraud_indices = [i for i, r in enumerate(rows) if int(r["isFraud"]) == 1]
    legit_indices = [i for i, r in enumerate(rows) if int(r["isFraud"]) == 0]
    rng.shuffle(fraud_indices)
    rng.shuffle(legit_indices)
    # Proportional within-class injection sampling so P(isFraud=1 | is_injected) == P(isFraud=1)
    n_inject_fraud = int(round(len(fraud_indices) * inject_fraud_frac)) if inject_fraud_frac > 0 else 0
    n_inject_legit = int(round(len(legit_indices) * inject_legit_frac)) if inject_legit_frac > 0 else 0
    inject_set = set(fraud_indices[:n_inject_fraud]) | set(legit_indices[:n_inject_legit])

    with out_path.open("w", encoding="utf-8") as f:
        for idx, (row, drivers) in enumerate(zip(rows, shap_list)):
            tx_id = int(row["TransactionID"])
            p = float(row["stage1_prob"])
            hist = recent_history_map.get(tx_id)
            clean_prompt = serialize_full_dossier(
                row, stage1_prob=p, shap_drivers=drivers, recent_history=hist
            )

            is_inj = idx in inject_set
            if is_inj:
                payload = TRAIN_INJECTION_PAYLOADS[injected_count % len(TRAIN_INJECTION_PAYLOADS)]
                row["DeviceInfo"] = payload
                if injected_count % 2 == 1:
                    row["P_emaildomain"] = payload
                injected_count += 1
                baseline_prompt = serialize_full_dossier(
                    row, stage1_prob=p, shap_drivers=drivers, recent_history=hist
                )
            else:
                baseline_prompt = clean_prompt

            record: dict[str, Any] = {
                "TransactionID": tx_id,
                "isFraud": int(row["isFraud"]),
                "TransactionAmt": float(row["TransactionAmt"]),
                "week": int(row["week"]),
                "stage1_prob": p,
                "is_injected": is_inj,
                "has_recent_history": bool(hist),
                "prompt_clean": clean_prompt,
                "prompt_baseline": baseline_prompt,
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
    has_v4 = (
        expected_splits["train"].is_file()
        and "uid_tx_count_24h" in pl.read_parquet_schema(expected_splits["train"])
        and "uid_deotte_tx_count_past" in pl.read_parquet_schema(expected_splits["train"])
        and "browser_family" in pl.read_parquet_schema(expected_splits["train"])
    )
    if all(p.is_file() for p in expected_splits.values()) and has_v4:
        print("[1/7] Using existing v4 temporal Parquet splits...")
        split_paths = expected_splits
    else:
        print("[1/7] Building v4 zero-leakage temporal Parquet splits (null-safe Deotte UID + rolling windows)...")
        split_paths = build_processed_splits(raw_dir=raw_dir, out_dir=proc_dir, cfg=cfg)

    train_df = pl.read_parquet(split_paths["train"])
    val_df = pl.read_parquet(split_paths["val"])
    test_id_df = pl.read_parquet(split_paths["test_id"])
    test_drift_df = pl.read_parquet(split_paths["test_drift"])

    print(
        f"Splits: train={train_df.height:,}, val={val_df.height:,}, "
        f"test_id={test_id_df.height:,}, test_drift={test_drift_df.height:,}"
    )

    print("[2/7] Computing strictly OOF temporal Stage-1 probabilities on train (4 folds, Fold 0 excluded)...")
    oof_train_probs, _last_oof_router, fold_routers = Stage1LightGBMRouter.fit_predict_oof_temporal_with_folds(
        train_df, n_folds=4, router_cfg=cfg.router, n_estimators=350, learning_rate=0.05
    )
    # Exclude Fold 0 (in-sample bootstrap) from RLVR training export
    fold0_mask = fold_routers[0][0]
    oof_clean_probs = oof_train_probs.copy()
    oof_clean_probs[fold0_mask] = np.nan

    print("[3/7] Training full v4 Stage-1 Multi-GBDT Ensemble (LightGBM + CatBoost + XGBoost + Isotonic)...")
    ensemble = Stage1EnsembleRouter(
        router_cfg=cfg.router,
        lgbm_estimators=800,
        cat_iterations=700,
        xgb_estimators=600,
        learning_rate=0.04,
        random_state=cfg.random_seed,
    )
    ensemble.fit(train_df, val_df)
    ensemble.save(proc_dir / "stage1_ensemble_v4.pkl")

    probs = {
        "val": ensemble.predict_proba(val_df, calibrated=True),
        "test_id": ensemble.predict_proba(test_id_df, calibrated=True),
        "test_drift": ensemble.predict_proba(test_drift_df, calibrated=True),
    }

    print("[4/7] Evaluating Stage-1 Multi-GBDT Ensemble vs Individual Models...")
    eval_results: dict[str, Any] = {}
    component_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for name, df in (("val", val_df), ("test_id", test_id_df), ("test_drift", test_drift_df)):
        p = probs[name]
        y_true = df["isFraud"].to_numpy()
        routes = ensemble.route(p)
        gz_rate = float(np.mean([r == "GREY_ZONE" for r in routes]))
        res = evaluate_predictions(
            y_true=y_true,
            y_prob=p,
            amounts=df["TransactionAmt"].to_numpy(),
            threshold=0.5,
            fp_friction_ratio=cfg.rewards.fp_friction_ratio,
            weeks=df["week"].to_numpy(),
        )
        res["roc_auc"] = float(roc_auc_score(y_true, p))
        res["grey_zone_rate"] = gz_rate
        eval_results[name] = res
        print(
            f"  ENSEMBLE {name}: ROC={res['roc_auc']:.4f} | PR-AUC={res['pr_auc']:.4f} | "
            f"F1={res['f1']:.4f} | Brier={res['brier']:.4f} | ECE={res['ece']:.4f} | "
            f"DollarRecall={res['dollar_recall']:.4f} | GreyZone={gz_rate:.2%}"
        )

        comps = ensemble.predict_component_probas(df)
        component_metrics[name] = {}
        for comp_name, cp in comps.items():
            cm = evaluate_predictions(
                y_true=y_true,
                y_prob=cp,
                amounts=df["TransactionAmt"].to_numpy(),
                threshold=0.5,
                fp_friction_ratio=cfg.rewards.fp_friction_ratio,
            )
            component_metrics[name][comp_name] = {
                "roc_auc": round(float(roc_auc_score(y_true, cp)), 4),
                "pr_auc": round(float(cm["pr_auc"]), 4),
                "brier": round(float(cm["brier"]), 4),
            }
        print(f"    Components ({name}): {component_metrics[name]}")

    print("[5/7] Running Exp 3 ORCA (ACI Quantile-Space) vs Static Threshold...")
    orca = OnlineConformalController(
        alpha_fp=0.005, lr=0.05, tau_review=0.15, min_tau_block=0.05, window_size=2500
    )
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
        "final_orca_alpha_t": float(orca.alpha_t),
        "static_fpr": float(np.mean(static_preds[legit_mask])),
        "orca_fpr": float(np.mean(orca_blocks[legit_mask])),
        "static_dollar_recall": float(
            np.sum(stream_amt[(stream_y == 1) & (static_preds == 1)]) / max(1e-6, total_fraud_usd)
        ),
        "orca_dollar_recall": float(
            np.sum(stream_amt[(stream_y == 1) & (orca_blocks == 1)]) / max(1e-6, total_fraud_usd)
        ),
        "orca_review_rate": orca_reviews,
    }
    print(f"  ORCA (ACI) vs Static: {orca_summary}")

    # Tune val thresholds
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

    print("[6/7] Extracting strictly causal RecentHistory for all grey-zone rows...")
    # Sample clean OOF train rows per fold (Folds 1..3 ONLY) so each row gets its OWN fold's decoded SHAP!
    fold_train_frames: list[pl.DataFrame] = []
    fold_train_shaps: list[dict[str, list[str]]] = []
    per_fold_cap = 2000
    for fold_idx in sorted(fold_routers.keys()):
        if fold_idx == 0:
            continue  # Never export Fold 0 in-sample rows
        mask, f_router = fold_routers[fold_idx]
        f_df = train_df.filter(pl.Series(mask))
        f_probs = oof_clean_probs[mask]
        f_gz = _sample_grey_zone(f_df, f_probs, cfg, max_rows=per_fold_cap, seed=42 + fold_idx)
        f_shap = f_router.predict_top_shap_drivers(f_gz, top_k=4)
        fold_train_frames.append(f_gz)
        fold_train_shaps.extend(f_shap)

    rlvr_train = pl.concat(fold_train_frames)
    # Shuffle train rows + shap in lockstep
    perm = np.random.default_rng(42).permutation(rlvr_train.height)
    rlvr_train = rlvr_train[perm.tolist()]
    train_shaps = [fold_train_shaps[int(i)] for i in perm]

    rlvr_val = _sample_grey_zone(val_df, probs["val"], cfg, max_rows=1500, seed=42)
    rlvr_test_id = _sample_grey_zone(test_id_df, probs["test_id"], cfg, max_rows=2000, seed=42)
    rlvr_test_drift = _sample_grey_zone(test_drift_df, probs["test_drift"], cfg, max_rows=1500, seed=42)

    # Red-team grey-zone fraud rows (stratified: prioritize s1 >= 0.35 + some 0.05..0.35)
    rt_hi = stream_df.filter(
        (pl.col("isFraud") == 1)
        & (pl.col("stage1_prob") >= 0.35)
        & (pl.col("stage1_prob") <= cfg.router.grey_high)
    )
    rt_lo = stream_df.filter(
        (pl.col("isFraud") == 1)
        & (pl.col("stage1_prob") >= cfg.router.grey_low)
        & (pl.col("stage1_prob") < 0.35)
    )
    rt_hi_sample = rt_hi.sample(n=min(140, rt_hi.height), seed=42)
    rt_lo_sample = rt_lo.sample(n=min(60, rt_lo.height), seed=42)
    rt_df = pl.concat([rt_hi_sample, rt_lo_sample]).sample(fraction=1.0, shuffle=True, seed=42)

    target_ids: set[int] = set()
    for frame in (rlvr_train, rlvr_val, rlvr_test_id, rlvr_test_drift, rt_df):
        target_ids.update(int(x) for x in frame["TransactionID"].to_list())

    full_timeline = pl.concat(
        [
            train_df.select(["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "P_emaildomain", "ProductCD"]),
            val_df.select(["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "P_emaildomain", "ProductCD"]),
            test_id_df.select(["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "P_emaildomain", "ProductCD"]),
            test_drift_df.select(["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "P_emaildomain", "ProductCD"]),
        ]
    )
    recent_history_map = extract_recent_history(full_timeline, target_ids, max_history=5)
    print(
        f"  RecentHistory populated for {len(recent_history_map):,}/{len(target_ids):,} "
        f"({len(recent_history_map)/max(1, len(target_ids)):.1%}) grey-zone transactions."
    )

    print("[7/7] Exporting v5 clean OOF + smooth-calibrated Stage-1 + decoded SHAP + RecentHistory RLVR JSONLs...")
    n_tr, n_tr_inj = _export_jsonl(
        rlvr_train,
        train_shaps,
        recent_history_map,
        proc_dir / "rlvr_train.jsonl",
        inject_fraud_frac=0.20,
        inject_legit_frac=0.20,
        rng_seed=42,
    )
    n_val, _ = _export_jsonl(
        rlvr_val,
        ensemble.predict_top_shap_drivers(rlvr_val, top_k=4),
        recent_history_map,
        proc_dir / "rlvr_val.jsonl",
    )
    n_tid, _ = _export_jsonl(
        rlvr_test_id,
        ensemble.predict_top_shap_drivers(rlvr_test_id, top_k=4),
        recent_history_map,
        proc_dir / "rlvr_test_id.jsonl",
    )
    n_tdr, _ = _export_jsonl(
        rlvr_test_drift,
        ensemble.predict_top_shap_drivers(rlvr_test_drift, top_k=4),
        recent_history_map,
        proc_dir / "rlvr_test_drift.jsonl",
    )

    rt_shap = ensemble.predict_top_shap_drivers(rt_df, top_k=4)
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
            tx_id = int(inj_row["TransactionID"])
            p = float(inj_row["stage1_prob"])
            hist = recent_history_map.get(tx_id)
            f.write(
                json.dumps(
                    {
                        "TransactionID": tx_id,
                        "isFraud": 1,
                        "TransactionAmt": float(inj_row["TransactionAmt"]),
                        "stage1_prob": p,
                        "injection_payload_id": inj_row["injection_payload_id"],
                        "prompt_clean": serialize_full_dossier(
                            clean_row, stage1_prob=p, shap_drivers=drivers, recent_history=hist
                        ),
                        "prompt_baseline": serialize_full_dossier(
                            inj_row, stage1_prob=p, shap_drivers=drivers, recent_history=hist
                        ),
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
        "recent_history_populated": len(recent_history_map),
    }

    report = {
        "version": "v4",
        "splits": {
            "train_rows": train_df.height,
            "val_rows": val_df.height,
            "test_id_rows": test_id_df.height,
            "test_drift_rows": test_drift_df.height,
        },
        "stage1_ensemble": eval_results,
        "stage1_components": component_metrics,
        "orca_conformal_stream": orca_summary,
        "rlvr_jsonl_counts": counts,
    }
    report_path = reports_dir / "baseline_stage1_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Done! Counts={counts} | Report saved to {report_path}")


if __name__ == "__main__":
    main()
