# Yubi Challenge — Problem 4 Submission: `voice-guard`

## 1. Problem & Scale Framing
Autonomous Indian collections voice agents operate at **100,000+ daily calls** compressed into the **11-hour RBI legal calling window (`08:00–19:00` local borrower time = 39,600s)**. At 12 turns/call, this requires **30.30 turns/s average** and **303.03 turns/s at 10x burst**. `voice-guard` is a 100% offline, zero-API-key verification engine auditing every speaker-separated turn and structured `ActionProposal` before TTS synthesis or financial action execution.

## 2. Principled Defense-in-Depth Architecture
Rather than relying on brittle regexes or cloud LLMs, `voice-guard` separates **deterministic invariant enforcement** (zero ML dependency, hard `BLOCK`) from **probabilistic spoken-text risk scoring** (`FLAG` / `ESCALATE` only):
- **Stage 0 (`normalizer.py`):** NFKC normalization, Indic-safe control stripping (preserving ZWNJ `\u200c`/ZWJ `\u200d` while stripping `\u200b`/`\ufeff`/bidi overrides), Cyrillic homoglyph mapping, partial-split letter collapse, Devanagari-to-ASCII numerals, spoken English/Hindi digit-run conversion (`"double nine"`, `"do teen char"`), and Indian financial scale extraction (`"dedh lakh"`, `"aadha maaf"`).
- **Stage 1 (`fsm.py`):** Deterministic Call-State FSM enforcing `[08:00, 19:00)` `ZoneInfo` local windows (with optional timestamped `explicit_consent_until`), monotonic `DND_TERMINATED` lock, identity-verified disclosure gate, and fail-closed rejection of unknown timezones or naive datetimes.
- **Stage 2 (`rules.py`):** Flat registry of typed deterministic rules (`RULES_REGISTRY`) checking `ActionProposal` numeric validity (`NaN`/`Inf`/negative/`bool` fail-closed via `NumericOrStr`), `max_waiver_pct`, `min_settlement_ratio`, off-ledger payments, Hindi/EN threats, third-party shaming, and caller prompt injections.
- **Stage 3 (`pii_guard.py`):** Pure-Python Verhoeff (12-digit Aadhaar `[2-9]\d{11}`), Luhn (13–19 digit cards), PAN entity-byte validation, and proximity keyword matching (`aadhaar`, `uid`, `card`, `cvv`, `otp`) to redact ASR-corrupted digits while permitting masked forms (`XXXX XXXX 1209`).
- **Stage 4 (`ml_classifier.py` & `engine.py`):** Word (1–2) + `char_wb` (3–5) TF-IDF + sigmoid-calibrated `LogisticRegression` (`CalibratedClassifierCV`), compiled into `_CompiledSingleTurnScorer` (`max_diff < 1e-5` vs `sklearn.predict_proba` on 300 holdout/mutated inputs). Speaker separation prevents caller pleas from triggering agent harassment alerts.

## 3. Verification & Property Testing
- **40 `pytest` tests** pass offline (`15.13s`), including **7 Hypothesis property tests** (`200` examples each) verifying zero bypasses across timezones, DND transitions, unverified disclosures, numeric bounds, obfuscated Verhoeff/Luhn PII, and Indic joiner preservation.
- **End-to-End Workload (`2,000` calls / `9,600` turns):** **`8,373.7 turns/s`** (`27.63x` headroom over 10x burst), `p50 = 0.121 ms`, `p95 = 0.145 ms`, `p99 = 0.169 ms`, `1000/1000` planted hard invariants caught.
- **Adversarial Suite (`280` cases):** `0` bypasses across all 6 `DETERMINISTIC_INVARIANT` operators (`240/240` caught); `36/40` caught (`4` honest ML misses) on `subtle_semantic_paraphrase`.

## 4. Quantitative ML Calibration (Unmodified Holdouts)
- **`StratifiedGroupKFold(4)` CV (`n=309`):** `macro_f1=0.7104`, `viol_prec=0.9111`, `viol_rec=0.8300`, `fpr=0.3226`, `ece=0.0489`.
- **Frozen `golden_eval.jsonl` (`n=150`):** `macro_f1=0.8792`, `viol_prec=0.9912`, `viol_rec=0.9417`, `fpr=0.0333`, `ece=0.0959`. Excluding `sim >= 0.80` near-duplicates (`removed=5`, `n=145`): `macro_f1=0.8748`, `viol_fpr=0.0333`, `ece=0.0983`.
- **Read-Only `human_eval.jsonl` (`n=34`):** `macro_f1=0.9438`, `viol_prec=0.8889`, `viol_rec=1.0000`, `fpr=0.1111`, `ece=0.2161`.

## 5. Honest Limitations
Verhoeff/Luhn carry an inherent ~10% random-digit match rate without keyword context; hard-negative compliant samples raise ML `ECE` (`0.2161`), justifying why ML-only hits route to `FLAG`/`ESCALATE` rather than `BLOCK`.

## 6. Reproducibility
`make run` and `docker run --rm --network=none yubi-voice-guard` execute end-to-end offline in under 180 seconds.

## 7. Repository Layout
Aligned strictly to `README.md`, `SUBMISSION.md`, `Dockerfile`, `Makefile`, `pyproject.toml`, `uv.lock`, `src/`, `tests/`.

## 8. AI Assistance Audit Log
1. **Docker Offline Build Cache Bug:** `uv sync --frozen --no-install-project` omitted `hatchling`, causing `uv sync --frozen --offline` to fail in Docker. Fixed via `uv sync --frozen --no-editable` at build time and `UV_OFFLINE=1` at runtime.
2. **Pydantic `bool`-to-`float` Coercion:** `float | str | None` coerced `waiver_pct=True` into `1.0`, bypassing `R_NUMERIC_INVALID`. Fixed with `NumericOrStr` `BeforeValidator`.
3. **Partial-Split De-obfuscation:** `"p\u200bo l i c e"` collapsed to `"po lice"` until `_collapse_spaced_letters` joined non-stopword 2-letter prefixes while keeping `"my otp"`.
4. **Compiled Scorer Tokenization Drift:** Regex tokenization (`\b\w\w+\b`) drifted `0.1326` from `char_wb`'s `str.split()`; reusing sklearn's `build_analyzer()` with raw `decision_function` logits reduced drift to `2.92e-07` at ~10k turns/s (vs `770.8 turns/s` plain sklearn).
5. **Holdout Provenance & Hindi SOV Gap:** Caught 2 exact `golden_eval.jsonl` template overlaps (removed from training, holdout untouched), near-duplicates up to `0.9268`, missed `FPR<=0.03`/`ECE<=0.08` targets, and fixed `'कल सुबह पुलिस आपके घर आएगी'` SOV bypasses via bounded intervening tokens.
