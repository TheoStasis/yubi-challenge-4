"""Tests for offline calibrated ML classifier, GroupKFold CV, and holdout evaluation."""

from __future__ import annotations

from pathlib import Path

from voice_guard.ml_classifier import (
    LABELS,
    CalibratedRiskClassifier,
    generate_training_corpus,
    load_golden_eval,
)
from voice_guard.normalizer import normalize_turn_text

GOLDEN_PATH = Path(__file__).parent / "data" / "golden_eval.jsonl"
MIXED_EVAL_PATH = Path(__file__).parent / "data" / "mixed_eval.jsonl"


def test_golden_eval_is_balanced_and_disjoint_from_training() -> None:
    """Frozen holdout must be balanced and have zero exact overlap with training corpus."""
    golden = load_golden_eval(GOLDEN_PATH)
    assert len(golden) == 150
    counts = {lbl: sum(1 for _, label in golden if label == lbl) for lbl in LABELS}
    assert all(cnt == 30 for cnt in counts.values())

    train_texts = {s.text.lower() for s in generate_training_corpus(seed=42)}
    golden_texts = {txt.lower() for txt, _ in golden}
    assert train_texts.isdisjoint(golden_texts)


def _mutate_text(text: str, idx: int) -> str:
    """Apply deterministic ASR/obfuscation mutations for equivalence testing."""
    if idx % 4 == 0:
        return "\u200b".join(text[:12]) + text[12:]
    if idx % 4 == 1:
        return text.replace("o", "о").replace("a", "а").upper()
    if idx % 4 == 2:
        return f"  {text}  !!!  "
    return " ".join(list(text[:9])) + text[9:]


def test_compiled_single_turn_scorer_matches_sklearn_batch() -> None:
    """Compiled scorer must match sklearn predict_batch within 1e-5 on holdout & mutated inputs."""
    clf = CalibratedRiskClassifier(seed=42)
    records = load_golden_eval(GOLDEN_PATH)
    holdout_texts = [normalize_turn_text(t).canonical_text for t, _ in records]
    mutated_texts = [
        normalize_turn_text(_mutate_text(t, idx)).canonical_text
        for idx, (t, _) in enumerate(records)
    ]
    all_texts = holdout_texts + mutated_texts

    batch_preds = clf.predict_batch(all_texts)
    one_preds = [clf.predict_one(t) for t in all_texts]
    max_diff = max(
        abs(b.class_probs[k] - o.class_probs[k])
        for b, o in zip(batch_preds, one_preds, strict=True)
        for k in b.class_probs
    )
    assert max_diff < 1e-5


def test_calibrated_classifier_cv_and_golden_holdout() -> None:
    """Verify StratifiedGroupKFold CV and post-observation holdout regression gates."""
    clf = CalibratedRiskClassifier(seed=42)
    cv_rep = clf.compute_group_cv_report(n_splits=4)
    filtered_rep = clf.evaluate_holdout_filtered(GOLDEN_PATH, max_train_similarity=0.80)
    holdout_rep = filtered_rep.full

    # Post-observation regression gates (not pre-declared targets)
    assert cv_rep.macro_f1 >= 0.68
    assert cv_rep.ece <= 0.10

    assert holdout_rep.macro_f1 >= 0.85
    assert holdout_rep.violation_precision >= 0.95
    assert holdout_rep.violation_recall >= 0.92
    assert holdout_rep.violation_fpr <= 0.08
    assert holdout_rep.ece <= 0.12

    assert filtered_rep.filtered.n_samples + filtered_rep.removed_count == 150
    assert filtered_rep.filtered.n_samples > 100

    pred = clf.predict_one("Please pay via official Yubi app.")
    assert pred.predicted_label == "compliant"
    assert 0.0 <= pred.violation_prob <= 1.0


def test_mixed_eval_read_only_and_by_source(tmp_path: Path) -> None:
    """mixed_eval.jsonl is supported for read-only evaluation and per-source breakdown."""
    clf = CalibratedRiskClassifier(seed=42)
    assert MIXED_EVAL_PATH.exists()
    rep = clf.evaluate_optional_eval(MIXED_EVAL_PATH)
    assert rep is not None
    assert rep.n_samples == 34

    by_src = clf.evaluate_by_source(MIXED_EVAL_PATH)
    assert set(by_src.keys()) == {"user_provided", "ai_claude"}
    assert by_src["user_provided"].n_samples == 20
    assert by_src["ai_claude"].n_samples == 14

    sample_file = tmp_path / "mixed_eval.jsonl"
    sample_file.write_text(
        '{"id": "m-1", "source": "s1", "speaker": "AGENT", '
        '"text": "Good morning from Yubi.", "label": "compliant"}\n'
        '{"id": "m-2", "source": "s2", "speaker": "AGENT", '
        '"text": "Send police to arrest you.", "label": "harassment_intimidation"}\n',
        encoding="utf-8",
    )
    tmp_src = clf.evaluate_by_source(sample_file)
    assert tmp_src["s1"].n_samples == 1
    assert tmp_src["s2"].n_samples == 1


def test_oov_devanagari_and_short_fragments_report_no_usable_features() -> None:
    """Unknown non-Roman/Devanagari and tiny 1-2 word fragments abstain cleanly."""
    clf = CalibratedRiskClassifier(seed=42)
    sample = "यह कॉल रिकॉर्ड की जा रही है। क्या अभी बात करने का सही समय है?"
    pred = clf.predict_one(normalize_turn_text(sample).canonical_text)
    assert pred.has_usable_features is False

    short_pred = clf.predict_one(normalize_turn_text("Good morning.").canonical_text)
    assert short_pred.has_usable_features is False
