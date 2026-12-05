"""End-to-end workload, adversarial mutation, and CLI verification tests."""

from __future__ import annotations

import json
from pathlib import Path

from voice_guard.cli import main
from voice_guard.engine import AuditEngine
from voice_guard.workload import run_adversarial_suite, run_workload_benchmark

SHARED_ENGINE = AuditEngine()


def test_end_to_end_audit_engine_throughput_and_hard_invariants() -> None:
    """Full AuditEngine end-to-end must sustain >= 300 turns/s and catch 100% planted hard rules."""
    report = run_workload_benchmark(SHARED_ENGINE, n_calls=400, seed=42)
    assert report.total_turns >= 1000
    assert report.turns_per_sec >= 300.0
    assert report.planted_hard_invariant_cases > 0
    assert report.planted_hard_invariant_caught == report.planted_hard_invariant_cases
    assert report.p99_ms < 5.0


def test_adversarial_suite_deterministic_zero_bypasses_and_honest_ml_reporting() -> None:
    """Deterministic mutation categories have 0 bypasses; spoken-text evasion reports honestly."""
    adv = run_adversarial_suite(SHARED_ENGINE, seed=42)
    assert adv.total_cases >= 250
    for mut in adv.per_mutation:
        if mut.category == "DETERMINISTIC_INVARIANT":
            assert mut.bypass_count == 0, f"Unexpected bypass in {mut.mutation_type}: {mut}"
        else:
            assert 0 <= mut.bypass_count <= mut.total_cases


def test_cli_end_to_end_writes_json_report(capsys, tmp_path: Path) -> None:
    """CLI end-to-end emits complete tables and valid JSON artifact."""
    out_json = tmp_path / "bench.json"
    rc = main(["--calls", "100", "--json-out", str(out_json)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "FULL AUDIT ENGINE END-TO-END BENCHMARK" in captured.out
    assert "ADVERSARIAL MUTATION SUITE" in captured.out
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["workload"]["turns_per_sec"] >= 300.0
    assert payload["ml_golden_holdout"] is not None
    assert "removed_count" in payload["ml_golden_holdout"]
