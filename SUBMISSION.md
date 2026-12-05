# Yubi Engineering Campus Challenge — Problem 4 Submission

- **Name:** Tanay Kumar Dharmendra Shahi
- **College:** Vellore Institute of Technology
- **Roll No:** 23BCE10253
- **Repository:** https://github.com/TheoStasis/yubi-challenge-4
- **Code Commit SHA:** `1ad39b25993ea4654f2691f2b513eabcab7febbc` *(docs-only commit SHA submitted separately)*

---

## 1. Problem Framing & Scale Target
Autonomous Indian lending/collections voice agents handle **100,000+ daily calls** compressed into the **11-hour RBI legal calling window (`08:00–19:00` local borrower time = 39,600s)**. At 12 turns/call, this demands **30.30 turns/s average** and **303.03 turns/s at 10x burst**. `voice-guard` is a 100% offline, zero-API-key verification engine auditing every turn before TTS synthesis or financial tool execution.

## 2. System Architecture
`voice-guard` implements a five-stage, deterministic-first pipeline where **hard invariants never depend on ML**:
- **Stage 0 (`normalizer.py`):** NFKC normalization, Indic-safe stripping (preserving ZWNJ `\u200c`/ZWJ `\u200d`, removing `\u200b`/`\ufeff`/bidi), Cyrillic homoglyph mapping, partial-split collapse, Devanagari-to-ASCII numerals/terms, spoken digit runs, and extraction of EN/HI opt-outs, debt amounts, follow-up promises, settlements, and discounts/waivers.
- **Stage 1 (`fsm.py`):** Deterministic Call-State FSM enforcing clamped `[08:00, 19:00)` `ZoneInfo` local windows (plus timestamped `explicit_consent_until`), monotonic `DND_TERMINATED` lock, identity-verified disclosure gate, and fail-closed rejection of unknown timezones or naive datetimes. Crucially, spoken debt disclosures and post-DND follow-ups block even when `ActionProposal` is `None` or mislabelled `END_CALL`.
- **Stage 2 (`rules.py`):** Flat typed `RULES_REGISTRY` checking numeric validity (`NaN`/`Inf`/negative/`bool`), waiver/discount bounds, settlement floors, off-ledger UPI, Hindi SOV/EN threats, and clause-scoped negated threats (routed to `FLAG` via `R_SPOKEN_NEGATED_THREAT_REVIEW` for human review).
- **Stage 3 (`pii_guard.py`):** Verhoeff (12-digit Aadhaar), Luhn (cards), case-insensitive PAN entity-byte check, and keyword-coupled ASR digits across space/hyphen/comma delimiters, emitting `[REDACTED_*]`.
- **Stage 4 (`ml_classifier.py` & `engine.py`):** Word+Char TF-IDF + sigmoid-calibrated `LogisticRegression` (`CalibratedClassifierCV`), compiled into `_CompiledSingleTurnScorer` (`max_diff < 1e-5` vs `sklearn` on 300 inputs). OOV inputs (`has_usable_features=False`, e.g., pure Devanagari) abstain cleanly rather than guessing from intercept priors.

## 3. Interface Design & Contracts
`AuditEngine.verify_turn(CallContext, TurnInput) -> (AuditVerdict, CallContext)` enforces strict speaker separation (`AGENT` vs `CALLER`) via frozen Pydantic v2 models (`extra="forbid"`). `NumericOrStr` `BeforeValidator` intercepts `bool` before lax float coercion. `PolicyConfig` clamps `calling_window_start_hour` (`8..18`) and `calling_window_end_hour` (`9..19`) with `start < end`. Deterministic stages emit `BLOCK`; probabilistic ML-only hits only emit `FLAG` or `ESCALATE`.

## 4. Verification, Property Tests & Holdout Metrics
- **47 `pytest` tests** pass offline (`18.54s`), including **7 Hypothesis property tests** (`200` examples each across all 7 properties).
- **Adversarial Suite (`280` cases):** `0` bypasses across 6 `DETERMINISTIC_INVARIANT` operators (`240/240`); `36/40` caught (`4` honest ML misses) on `subtle_semantic_paraphrase`.
- **Offline ML Holdouts (No Tuning):**
  - `StratifiedGroupKFold(4)` CV (`n=309`): `macro_f1=0.7104`, `fpr=0.3226`, `ece=0.0489`.
  - Frozen `golden_eval.jsonl` (`n=150`): `macro_f1=0.8792`, `viol_prec=0.9912`, `viol_rec=0.9417`, `fpr=0.0333`, `ece=0.0959` (`sim < 0.80`, `removed=5`: `macro_f1=0.8748`).
  - Read-only `mixed_eval.jsonl` (`n=34`): `macro_f1=0.9196`, `viol_rec=1.0000`, `fpr=0.1667`, `ece=0.2050` (`user_provided` `n=20`: `macro_f1=1.0000`, `fpr=0.0000`; `ai_claude` `n=14` compliant hard-negatives: `fpr=0.2143`, `ece=0.3882`).

## 5. Performance & 10x Scale Trade-Offs
Single-process throughput on **`12th Gen Intel Core i5-12500H`** is **`5,764.5 turns/s`** (`2,000` calls / `9,600` turns in `1.67s`; **`19.02x` headroom** over `303.03 turns/s` 10x burst), `p50=0.182ms`, `p95=0.215ms`, `p99=0.230ms`.
- **Trade-off 1 (Compiled Scorer vs `sklearn` Dispatch):** Plain `sklearn` `predict_batch([x])` ran `770.8 turns/s` (`1.30ms/turn`). Compiling TF-IDF + Platt parameters into NumPy dot products achieved `>10k turns/s` ML scoring without changing probabilities (`<1e-5` drift).
- **Trade-off 2 (Deterministic-First CPU vs Heavy Neural Models):** Zero GPU/cloud dependency ensures predictable `<0.3ms` tail latency and `<180s` offline Docker builds, trading off deep semantic recall on subtle paraphrases (`4/40` misses) and unmapped Indic scripts.

## 6. Limitations
1. Pure Devanagari/regional Indic text without mapped keywords sets `has_usable_features=False`, relying solely on deterministic rules.
2. Verhoeff/Luhn carry a ~10% random-digit match rate without keyword context.
3. Hard-negative compliant turns raise raw ML `ECE` (`0.3882` on `ai_claude`).

## 7. Reproducibility & Schema
`make run` depends on `setup` and executes from a fresh clone; `make docker-run` builds and runs under `--network=none` in `<180s`. Root matches `README.md`, `SUBMISSION.md`, `Dockerfile`, `Makefile`, `pyproject.toml`, `uv.lock`, `src/`, `tests/`.

## 8. AI Assistance Audit Log
1. **Mislabelled `ActionProposal` & Spoken-Cue Gaps:** Audit reproduced bypasses where unverified spoken debt, 80% discounts (`\b` after `%` failed), and `END_CALL`-tagged follow-ups escaped `ActionProposal`-only checks; fixed across `normalizer.py`, `fsm.py`, and `rules.py`.
2. **OOV Devanagari Prior Hallucination:** Zero-feature Devanagari text fell through to ML intercept priors (`harassment`); fixed via `has_usable_features` abstention.
3. **Negated-Threat & Clause-Boundary Bug:** `"We will never send police"` false-blocked; fixed via clause-scoped negation routing to `FLAG`.
4. **Compiled Scorer Drift & Docker Paths:** Fixed `char_wb` `str.split()` vs `\b\w\w+\b` drift (`0.1326` -> `2.92e-07`) and Docker `--no-editable` path resolution.
