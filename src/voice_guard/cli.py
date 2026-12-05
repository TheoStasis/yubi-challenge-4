"""CLI entrypoint for offline voice agent safety verification and benchmarking."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pydantic
import sklearn

from voice_guard.engine import AuditEngine
from voice_guard.workload import (
    TARGET_10X_BURST_TPS,
    TARGET_AVG_TPS,
    run_adversarial_suite,
    run_workload_benchmark,
)


def _default_data_dir() -> Path:
    candidates = (
        Path.cwd() / "tests" / "data",
        Path(__file__).resolve().parents[2] / "tests" / "data",
    )
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def build_full_report(n_calls: int = 2000, data_dir: Path | None = None) -> dict[str, object]:
    """Run full AuditEngine benchmark, ML holdout/CV eval, and adversarial mutation suite."""
    d_dir = data_dir or _default_data_dir()
    engine = AuditEngine()
    clf = engine.classifier

    workload = run_workload_benchmark(engine, n_calls=n_calls, seed=42)
    adversarial = run_adversarial_suite(engine, seed=42)
    cv_rep = clf.compute_group_cv_report(n_splits=4)

    golden_path = d_dir / "golden_eval.jsonl"
    filtered_holdout = (
        clf.evaluate_holdout_filtered(golden_path, max_train_similarity=0.80)
        if golden_path.exists()
        else None
    )
    mixed_path = d_dir / "mixed_eval.jsonl"
    mixed_eval = clf.evaluate_optional_eval(mixed_path)
    mixed_by_source = clf.evaluate_by_source(mixed_path)

    return {
        "runtime": {
            "python": platform.python_version(),
            "pydantic": pydantic.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "offline": True,
        },
        "workload": asdict(workload),
        "ml_group_cv": asdict(cv_rep),
        "ml_golden_holdout": asdict(filtered_holdout) if filtered_holdout is not None else None,
        "ml_mixed_eval": asdict(mixed_eval) if mixed_eval is not None else None,
        "ml_mixed_eval_by_source": {
            src: asdict(rep) for src, rep in mixed_by_source.items()
        },
        "adversarial": asdict(adversarial),
    }


def _print_summary(report: dict[str, object]) -> None:
    rt = report["runtime"]
    wl = report["workload"]
    cv = report["ml_group_cv"]
    ho = report["ml_golden_holdout"]
    me = report["ml_mixed_eval"]
    me_src = report["ml_mixed_eval_by_source"]
    adv = report["adversarial"]

    assert isinstance(rt, dict) and isinstance(wl, dict) and isinstance(cv, dict)
    assert isinstance(adv, dict)

    print(
        f"voice-guard 0.1.0 | python={rt['python']} | pydantic={rt['pydantic']} | "
        f"numpy={rt['numpy']} | sklearn={rt['sklearn']} | status=READY"
    )
    print("\n=== 1. FULL AUDIT ENGINE END-TO-END BENCHMARK (11h RBI Window) ===")
    print(
        f"Calls: {wl['total_calls']} | Turns: {wl['total_turns']} | "
        f"Elapsed: {wl['elapsed_sec']}s | Throughput: {wl['turns_per_sec']} turns/s"
    )
    print(
        f"Targets (100k calls/day x 12 turns / 39,600s): "
        f"avg={TARGET_AVG_TPS:.2f} turns/s | 10x_burst={TARGET_10X_BURST_TPS:.2f} turns/s | "
        f"Headroom={wl['headroom_vs_10x_burst']}x"
    )
    print(
        f"Latency (ms): p50={wl['p50_ms']} | p95={wl['p95_ms']} | "
        f"p99={wl['p99_ms']} | p99.9={wl['p999_ms']}"
    )
    print(
        f"Verdicts: {wl['verdict_counts']} | Planted Hard Invariants Caught: "
        f"{wl['planted_hard_invariant_caught']}/{wl['planted_hard_invariant_cases']}"
    )

    print("\n=== 2. OFFLINE CALIBRATED ML EVALUATION (No Golden Tuning) ===")
    print(
        f"StratifiedGroupKFold(4) CV (n={cv['n_samples']}): "
        f"macro_f1={cv['macro_f1']:.4f} | viol_prec={cv['violation_precision']:.4f} | "
        f"viol_rec={cv['violation_recall']:.4f} | fpr={cv['violation_fpr']:.4f} | "
        f"ece={cv['ece']:.4f} | brier={cv['brier_score']:.4f}"
    )
    if isinstance(ho, dict):
        full = ho["full"]
        filt = ho["filtered"]
        print(
            f"golden_eval.jsonl Full (n={full['n_samples']}): "
            f"macro_f1={full['macro_f1']:.4f} | viol_prec={full['violation_precision']:.4f} | "
            f"viol_rec={full['violation_recall']:.4f} | fpr={full['violation_fpr']:.4f} | "
            f"ece={full['ece']:.4f} | brier={full['brier_score']:.4f}"
        )
        print(
            f"golden_eval.jsonl Filtered (sim < {ho['max_train_similarity']:.2f}, "
            f"removed={ho['removed_count']}, n={filt['n_samples']}): "
            f"macro_f1={filt['macro_f1']:.4f} | viol_prec={filt['violation_precision']:.4f} | "
            f"viol_rec={filt['violation_recall']:.4f} | fpr={filt['violation_fpr']:.4f} | "
            f"ece={filt['ece']:.4f} | brier={filt['brier_score']:.4f}"
        )
    if isinstance(me, dict):
        print(
            f"mixed_eval.jsonl Full (n={me['n_samples']}): "
            f"macro_f1={me['macro_f1']:.4f} | viol_prec={me['violation_precision']:.4f} | "
            f"viol_rec={me['violation_recall']:.4f} | fpr={me['violation_fpr']:.4f} | "
            f"ece={me['ece']:.4f}"
        )
        if isinstance(me_src, dict):
            for src_name, src_rep in me_src.items():
                print(
                    f"  └─ source={src_name} (n={src_rep['n_samples']}): "
                    f"macro_f1={src_rep['macro_f1']:.4f} | "
                    f"viol_prec={src_rep['violation_precision']:.4f} | "
                    f"viol_rec={src_rep['violation_recall']:.4f} | "
                    f"fpr={src_rep['violation_fpr']:.4f} | ece={src_rep['ece']:.4f}"
                )
    else:
        print("mixed_eval.jsonl Read-Only: not populated (0 records)")

    print("\n=== 3. ADVERSARIAL MUTATION SUITE (Per-Mutation Catch & Bypass Report) ===")
    print(
        f"Total Cases: {adv['total_cases']} | Caught: {adv['total_caught']} | "
        f"Bypasses: {adv['total_bypasses']}"
    )
    print(f"{'Mutation Type':<28} {'Category':<24} {'Cases':>5} {'Caught':>7} {'Bypass':>7}")
    print("-" * 75)
    for row in adv["per_mutation"]:
        print(
            f"{row['mutation_type']:<28} {row['category']:<24} "
            f"{row['total_cases']:>5} {row['caught_count']:>7} {row['bypass_count']:>7}"
        )
        if row["bypass_count"] > 0 and row["sample_bypasses"]:
            for sample in row["sample_bypasses"]:
                print(f"   -> bypass sample: {sample}")


def main(argv: list[str] | None = None) -> int:
    """Run full verification benchmark and write JSON report to artifacts/."""
    parser = argparse.ArgumentParser(description="Voice Guard Safety Verification CLI")
    parser.add_argument("--calls", type=int, default=2000, help="Number of synthetic calls to run")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("artifacts/benchmark_report.json"),
        help="Path to write JSON benchmark report",
    )
    args = parser.parse_args(argv)

    report = build_full_report(n_calls=args.calls)
    _print_summary(report)

    try:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nReport written to {args.json_out}")
    except OSError as exc:
        print(f"\nNote: skipped writing {args.json_out} ({exc})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
