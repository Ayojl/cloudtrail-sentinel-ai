"""Generate S1/S2 corpus, train S5 ML models, and execute S8 evaluation benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentinel.evaluation import run_full_evaluation
from sentinel.ml_models import train_and_save_models
from sentinel.scenarios import generate_all_datasets


def main() -> None:
    print("[1/3] Generating S1/S2 synthetic CloudTrail corpora & ground-truth labels...")
    ds_stats = generate_all_datasets()
    print(json.dumps(ds_stats, indent=2))

    print("\n[2/3] Training S5 Isolation Forest (unsupervised) & Random Forest (supervised)...")
    bundle = train_and_save_models()
    print("5-Fold Training CV Diagnostics:", json.dumps(bundle.cv_metrics, indent=2))

    print("\n[3/3] Running S8 Held-Out Evaluation (Recall/scenario, FPR/identity, Latency Δt)...")
    report = run_full_evaluation()
    print("\n=== GLOBAL HELD-OUT METRICS ===")
    for k, m in report["global_metrics"].items():
        print(
            f"  {k:17s} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
            f"FPR={m['fpr']:.3f} ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f} "
            f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']}, TN={m['tn']})"
        )

    print("\n=== RECALL BY SCENARIO ===")
    for s in report["scenario_comparison"]:
        print(
            f"  {s['scenario_id']:26s} | "
            f"Base Win={s['baseline_window_recall']:.2f} (Ep {s['baseline_episodes_detected']}) | "
            f"IF Win={s['isolation_forest_window_recall']:.2f} (Ep {s['isolation_forest_episodes_detected']}) | "
            f"RF Win={s['random_forest_window_recall']:.2f} (Ep {s['random_forest_episodes_detected']})"
        )

    print("\n=== FPR BY IDENTITY ===")
    for u in report["fpr_by_identity"]:
        print(
            f"  {u['identity_name']:24s} ({u['normal_windows']:3d} norm wins) | "
            f"Base FP={u['baseline_fp']} ({u['baseline_fpr']:.3f}) | "
            f"IF FP={u['isolation_forest_fp']} ({u['isolation_forest_fpr']:.3f}) | "
            f"RF FP={u['random_forest_fp']} ({u['random_forest_fpr']:.3f})"
        )

    print("\n=== DETECTION LATENCY SUMMARY (sec) ===")
    print(json.dumps(report["latency_summary"], indent=2))


if __name__ == "__main__":
    main()
