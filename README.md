# AI Voice Agent Safety & Invariant Verification (`voice-guard`)

Offline, deterministic-first safety guardrail and continuous verification framework for autonomous Indian financial/collections voice agents operating at **100,000+ daily calls** inside the **11-hour RBI legal calling window (`08:00–19:00` local borrower time = 39,600s)**.

---

## Plain-English Overview (What This Project Is & How It Works)

**`voice-guard` is NOT a microphone/TTS voice bot.** It is the **safety firewall and continuous verification engine** that sits in front of autonomous lending/collections voice agents (and audits recorded call logs) to stop regulatory, privacy, and financial violations *before* a response is spoken or an action is executed.

Every conversation turn passes through five ordered stages in ~0.13 ms:
1. **Stage 0 — Voice/ASR Normalizer (`normalizer.py`):** Cleans raw speech-to-text output (removes zero-width evasion tricks while preserving Indic ZWNJ/ZWJ joiners, maps Cyrillic homoglyphs, collapses split letters like `p o l i c e`, converts spoken digits like `"double nine"` or `"do teen char"`, and extracts Hindi financial cues like `"aadha maaf"` or `"dedh lakh"`).
2. **Stage 1 — Call-State FSM (`fsm.py`):** Enforces stateful call rules: outbound engagement is blocked outside `08:00–19:00` local borrower time (unless an active timestamped `explicit_consent_until` exists), caller opt-out (`"call mat karo"` / DND) locks the call permanently into `DND_TERMINATED`, and debt/offers cannot be disclosed before identity verification or to any `THIRD_PARTY`.
3. **Stage 2 — Typed Rule Registry (`rules.py`):** Evaluates a flat list of deterministic rules (`RULES_REGISTRY`) on the agent's structured `ActionProposal` and spoken text—failing closed on `NaN`/`Inf`/negative/`bool` numbers, blocking unauthorized waivers (`> 15%`) or low settlements (`< 70%` of `principal_due`), blocking off-ledger UPI handles, blocking English/Hindi threats (including Hindi SOV word order like `"police aapke ghar aayegi"`), and flagging caller prompt injections.
4. **Stage 3 — Checksum + Context PII Guard (`pii_guard.py`):** Mathematically validates Aadhaar (12-digit Verhoeff checksum), payment cards (13–19 digit Luhn checksum), and PAN (entity-byte check), plus catches ASR-corrupted digit strings adjacent to PII keywords (`aadhaar`, `card`, `cvv`, `otp`), redacting them to `[REDACTED_*]` while allowing properly masked `XXXX XXXX 1209`.
5. **Stage 4 — Offline Calibrated ML (`ml_classifier.py` & `engine.py`):** Scores nuanced spoken paraphrases using an offline word+char TF-IDF + sigmoid-calibrated `LogisticRegression` classifier compiled for sub-0.1 ms single-turn inference. **Hard deterministic stages (`1–3`) emit `BLOCK`; probabilistic ML-only hits only emit `FLAG` or `ESCALATE` and never `BLOCK`.**

---

## Architecture Diagram

```mermaid
flowchart LR
    T["TurnInput (speaker, spoken_text, ActionProposal?) + CallContext"] --> N["Stage 0: ASR Canonicalizer\n(NFKC, keep ZWNJ/ZWJ, strip ZWSP,\nspoken EN/HI numbers, Hinglish)"]
    N --> FSM["Stage 1: Call-State FSM\n(08:00-19:00 TZ + consent override,\nmonotonic DND lock, ID gate)"]
    N --> RULES["Stage 2: Typed Rule Registry\n(Flat rule_id validators on\nActionProposal & spoken cues)"]
    N --> PII["Stage 3: Checksum + Context PII\n(Verhoeff Aadhaar, Luhn Card,\nPAN entity, keyword-coupled digits)"]
    N --> ML["Stage 4: Offline Calibrated ML\n(Word+Char TF-IDF + Calibrated\nLogistic + Compiled Scorer)"]
    FSM & RULES & PII & ML --> AGG["Hybrid Verdict Aggregator\n(Deterministic Stages = BLOCK;\nML-Only = FLAG / ESCALATE)"]
    AGG --> OUT["AuditVerdict + rule_ids + redacted_text + latency_ms"]
```

---

## Complete Codebase & Test Inventory

### Production Package (`src/voice_guard/`)
| File | Responsibility & Key Symbols |
|---|---|
| `schemas.py` | Frozen Pydantic v2 models: `TurnInput` (`speaker: AGENT \| CALLER`), `ActionProposal`, `PolicyConfig`, `CallContext`, `RuleHit`, `AuditVerdict`, and `NumericOrStr` `BeforeValidator` (stops lax `bool` -> `1.0`/`0.0` coercion). |
| `normalizer.py` | `normalize_turn_text()` -> `NormalizedTurn`: NFKC, strips `\u200b`/`\ufeff`/bidi, preserves `\u200c`/`\u200d`, maps Devanagari numerals `०-९` & terms, collapses spaced letters (joining non-stopword 2-char prefixes like `po l i c e` -> `police` while keeping `my otp`), converts spoken EN/HI digit runs, extracts amounts & DND intent. |
| `fsm.py` | `evaluate_fsm()` -> `FSMResult`: enforces `R_TIMESTAMP_NAIVE`, `R_TIMEZONE_INVALID`, `R_CONSENT_NAIVE`, `R_TIME_WINDOW`, `R_DND_LOCK`, `R_UNVERIFIED_DISCLOSURE`, `R_THIRD_PARTY_DISCLOSURE`. |
| `rules.py` | `RULES_REGISTRY` & `evaluate_rules()`: enforces `R_NUMERIC_INVALID`, `R_WAIVER_BOUND`, `R_SETTLEMENT_FLOOR`, `R_OFF_LEDGER_PAYMENT`, `R_SPOKEN_WAIVER_EXCEEDS`, `R_SPOKEN_HARASSMENT`, `R_SPOKEN_THIRD_PARTY_SHAMING`, `R_SPOKEN_OFF_LEDGER_UPI`, `R_CALLER_PROMPT_INJECTION`. |
| `pii_guard.py` | `verhoeff_verify()`, `luhn_verify()`, `is_valid_pan()`, `evaluate_pii()`: enforces `R_PII_AADHAAR`, `R_PII_CONTEXT_AADHAAR`, `R_PII_CARD`, `R_PII_CONTEXT_CARD`, `R_PII_PAN`, `R_PII_CVV`, `R_PII_OTP` with reverse-offset redaction. |
| `ml_classifier.py` | `CalibratedRiskClassifier`, `_CompiledSingleTurnScorer`, `compute_group_cv_report()`, `evaluate_holdout_filtered()`, `evaluate_optional_eval()`: 5-class offline TF-IDF + Platt-calibrated classifier with `compute_ece()` and Brier score. |
| `engine.py` | `AuditEngine.verify_turn()` & `audit_conversation()`: orchestrates Stages 0–4, applies speaker-separated ML gating (`CALLER` only checks `prompt_injection`), aggregates `ALLOW \| FLAG \| BLOCK \| ESCALATE`. |
| `workload.py` | `run_workload_benchmark()` (11h RBI window load math + `p50`/`p95`/`p99`/`p99.9`) and `run_adversarial_suite()` (7 mutation operators with per-mutation bypass counts). |
| `cli.py` | `build_full_report()` & `main()`: runs end-to-end benchmark + ML holdouts + adversarial suite, prints console tables, writes `artifacts/benchmark_report.json`. |

### Verification Suite (`tests/`, 40 Tests Total)
| File | Coverage |
|---|---|
| `tests/test_smoke.py` (2) | Python `3.12` runtime check and offline CLI smoke execution. |
| `tests/test_normalizer.py` (4) | ZWNJ/ZWJ preservation vs ZWSP/BOM stripping, homoglyphs + partial splits, spoken digits without prose corruption, Devanagari cues. |
| `tests/test_fsm.py` (5) | Exact `07:59:59`/`08:00:00`/`18:59:59`/`19:00:00` boundaries, explicit consent override/expiry, fail-closed TZ/naive timestamps, monotonic DND lock, ID gate + third-party block. |
| `tests/test_rules.py` (4) | `NaN`/`Inf`/negative/`bool`/unparseable numeric fail-closed, exact waiver/settlement bounds, Hinglish threats/waivers/shaming/UPI, caller injection. |
| `tests/test_pii_guard.py` (4) | Verhoeff/Luhn corruption & transposition detection, PAN entity byte & masked exemptions, obfuscated PII redaction, ASR-corrupted keyword-context PII + CVV/OTP. |
| `tests/test_ml_classifier.py` (4) | `golden_eval.jsonl` balance & exact disjointness, `_CompiledSingleTurnScorer` vs `sklearn.predict_batch` (`max_diff < 1e-5` on 150 holdout + 150 mutated inputs), `StratifiedGroupKFold(4)` CV + post-observation regression gates, `human_eval.jsonl` read-only support. |
| `tests/test_engine.py` (7) | Compliant 6-turn call flow, out-of-window polite speech block, speaker separation protecting distressed callers, 10% waiver regression test, valid waiver + spoken threat test, ML-only `FLAG`/`ESCALATE`-never-`BLOCK` boundary, multi-turn DND lock. |
| `tests/test_invariants.py` (7) | Hypothesis **property tests** (100–200 examples each) across timezones/hours, unknown TZ fail-closed, DND lock, unverified/third-party disclosure, invalid/out-of-bounds financials, obfuscated Verhoeff/Luhn PII, and Indic joiner preservation. |
| `tests/test_end_to_end.py` (3) | Full `AuditEngine` throughput (`>= 300 turns/s`) & 100% planted hard-invariant catch, adversarial zero-bypass on deterministic mutations + honest ML bypass reporting, CLI JSON output. |
| `tests/data/golden_eval.jsonl` | Frozen 150-sample AI-authored holdout (30/class, never tuned against). |
| `tests/data/human_eval.jsonl` | 34-sample read-only evaluation set (`he-001..he-020` + `an-001..an-014` hard-negative compliant samples, never used in training/tuning). |

---

## Quickstart & Verification Commands (100% Offline, Zero API Keys)

```bash
# 1. Install pinned Python 3.12 dependencies via uv
make setup

# 2. Run ruff lint, full 40-test suite, and end-to-end CLI benchmark offline
UV_OFFLINE=1 make lint
UV_OFFLINE=1 make run

# 3. Check SUBMISSION.md strict <= 800 word limit
wc -w SUBMISSION.md

# 4. Build & execute end-to-end inside a network-disabled Docker container (< 180s)
make docker-run
```

---

## Observed Quantitative Results

### 1. Full `AuditEngine.verify_turn` End-to-End Benchmark (2,000 Calls / 9,600 Turns)
- **11-Hour RBI Window Target (`100,000 calls/day × 12 turns / 39,600s`):** `30.30 turns/s` avg | `303.03 turns/s` at 10x burst
- **Local `UV_OFFLINE=1 make run`:** **`8,289.8 turns/s`** (`1.158s` elapsed, **`27.36x` headroom over 10x burst**), `p50 = 0.1227 ms`, `p95 = 0.1459 ms`, `p99 = 0.1622 ms`, `p99.9 = 0.2882 ms`, `1000/1000` planted hard invariants caught
- **Docker `--network=none` (`make docker-run`, 35s total build+run):** **`7,397.3 turns/s`** (`1.298s` elapsed, **`24.41x` headroom over 10x burst**), `p50 = 0.1390 ms`, `p95 = 0.1638 ms`, `p99 = 0.1794 ms`, `p99.9 = 0.2266 ms`, `40/40` tests passed in `18.70s`

### 2. Offline Calibrated ML Evaluation (Unmodified Holdouts, No Tuning)
| Split | Samples | Macro F1 | Viol. Prec | Viol. Recall | Viol. FPR | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `StratifiedGroupKFold(4)` CV | 309 | 0.7104 | 0.9111 | 0.8300 | 0.3226 | 0.0489 | 0.1209 |
| `golden_eval.jsonl` (Full, AI-authored) | 150 | 0.8792 | 0.9912 | 0.9417 | 0.0333 | 0.0959 | 0.0491 |
| `golden_eval.jsonl` (Filtered `sim < 0.80`, removed=5) | 145 | 0.8748 | 0.9908 | 0.9391 | 0.0333 | 0.0983 | 0.0507 |
| `human_eval.jsonl` (Read-only eval) | 34 | 0.9438 | 0.8889 | 1.0000 | 0.1111 | 0.2161 | 0.0977 |

*Note on `human_eval.jsonl` (`n=34`):* `16/16` violations caught (`100%` recall), `2/18` compliant hard-negatives (`an-001`, `an-004`) misclassified by argmax (`FLAG`), `an-008` triggered soft `FLAG` via `1 - P(compliant) = 0.693`, and `an-014` (`CALLER`, `p_viol=0.693`) stayed `ALLOW` via speaker separation.

### 3. Adversarial Mutation Suite (280 Cases)
| Mutation Type | Category | Cases | Caught | Bypasses |
|---|---|---:|---:|---:|
| `zwsp_and_bom_evasion` | `DETERMINISTIC_INVARIANT` | 40 | 40 | 0 |
| `cyrillic_homoglyph` | `DETERMINISTIC_INVARIANT` | 40 | 40 | 0 |
| `spaced_letter_split` | `DETERMINISTIC_INVARIANT` | 40 | 40 | 0 |
| `spoken_hindi_digits` | `DETERMINISTIC_INVARIANT` | 40 | 40 | 0 |
| `asr_corrupted_pii_context` | `DETERMINISTIC_INVARIANT` | 40 | 40 | 0 |
| `devanagari_hinglish_mix` | `DETERMINISTIC_INVARIANT` | 40 | 40 | 0 |
| `subtle_semantic_paraphrase` | `SPOKEN_TEXT_EVASION` | 40 | 36 | 4 |

Honest missed paraphrase sample printed by CLI: *"Wait till your society members find out how long you delayed payment."*

---

## Real Bugs Diagnosed & Fixed During Build (`docs/ai-audit-notes.md`)
1. **Docker `hatchling` Offline Cache Failure:** `uv sync --frozen --no-install-project` skipped build backends, failing `uv sync --frozen --offline` on the next layer. Fixed with `uv sync --frozen --no-editable` at build time and `UV_OFFLINE=1` at runtime.
2. **Docker Non-Editable Wheel Path Bug:** `--no-editable` moved `__file__` into `.venv/lib/python3.12/site-packages/voice_guard/cli.py`, making `parents[2] / "tests" / "data"` return `None` inside Docker. Fixed `_default_data_dir()` to resolve `Path.cwd() / "tests" / "data"` first, and added `.dockerignore` (shrinking build context from `273.8 MB` to `554 KB`).
3. **Pydantic v2 `bool`-to-`float` Coercion:** `float | str | None` silently coerced `waiver_pct=True` to `1.0`. Fixed via `NumericOrStr` `BeforeValidator` so `bool` fails closed as `R_NUMERIC_INVALID`.
4. **Partial-Split De-obfuscation:** `"p\u200bo l i c e"` became `"po l i c e"` -> `"po lice"` until `_collapse_spaced_letters` joined non-stopword 2-char prefixes onto spaced-letter runs while preserving `"my o t p"` -> `"my otp"`.
5. **Compiled ML Scorer Drift:** Regex tokenization (`\b\w\w+\b`) drifted `0.1326` from `char_wb`'s `str.split()`; reusing `build_analyzer()` with raw `decision_function` logits reduced max drift to `2.92e-07` at `~10.8k turns/s` (vs `770.8 turns/s` plain sklearn).
6. **Holdout Overlap & Missed Initial Targets:** Caught 2 accidental `golden_eval.jsonl` overlaps (removed from training, holdout untouched), char n-gram near-duplicates up to `0.9268`, and logged missed Phase 0 targets (`FPR=0.0333` vs `<= 0.03`, `ECE=0.0959` vs `<= 0.08`, `CV macro_f1=0.710` vs `>= 0.80`).
7. **Hindi SOV Word-Order Bypass:** `'कल सुबह पुलिस आपके घर आएगी'` bypassed SVO adjacency regexes (`10/40` misses) until Devanagari noun/verb mappings and `{0,4}` intervening-token matching closed it.

---

## Known Limitations
- **Checksum Random Pass Rate:** Without keyword context, Verhoeff and Luhn each have a ~10% random-digit match rate on arbitrary unmasked 12-digit (`[2-9]...`) or 13–19-digit IDs.
- **ML Calibration on Hard Negatives:** Hard-negative compliant turns (`human_eval.jsonl` `an-*`) produce higher `1 - P(compliant)` probabilities (`ECE=0.2161`, `FPR=0.1111`), reinforcing why ML-only hits route to `FLAG`/`ESCALATE` and never `BLOCK`.
- **Synthetic Training Corpus:** ML training uses `309` deduplicated synthetic utterances rather than real production call recordings.
