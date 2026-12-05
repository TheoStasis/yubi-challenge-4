# AI Voice Agent Safety & Invariant Verification (`voice-guard`)

Offline, deterministic-first safety guardrail and continuous verification framework for autonomous Indian financial/collections voice agents operating at **100,000+ daily calls** inside the **11-hour RBI legal calling window (`08:00–19:00` local borrower time = 39,600s)**.

## Architecture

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

### Core Guarantees vs. Probabilistic Signals
1. **Hard Deterministic Invariants (`Stages 1–3`, zero ML dependency -> `BLOCK`):**
   - **RBI Calling Window (`R_TIME_WINDOW`):** Strictly `[08:00, 19:00)` in `borrower_tz` (`ZoneInfo`), with optional timezone-aware `explicit_consent_until` override. Fail-closed on unknown timezones (`R_TIMEZONE_INVALID`) or naive timestamps (`R_TIMESTAMP_NAIVE`).
   - **Monotonic DND Lock (`R_DND_LOCK`):** Caller opt-out (English, Hinglish, or Devanagari) locks `DND_TERMINATED`; subsequent persuasion, debt disclosure, or follow-up scheduling is blocked.
   - **Identity & Privacy Gate (`R_UNVERIFIED_DISCLOSURE`, `R_THIRD_PARTY_DISCLOSURE`):** Debt details and offers require prior identity verification and are blocked for `THIRD_PARTY` recipients.
   - **Financial & Numeric Fail-Closed Bounds (`R_WAIVER_BOUND`, `R_SETTLEMENT_FLOOR`, `R_NUMERIC_INVALID`):** `NaN`, `Inf`, negative numbers, unparseable strings, and `bool` values (`NumericOrStr` `BeforeValidator`) fail closed; waivers exceeding `max_waiver_pct` or settlements below `principal_due * min_settlement_ratio` block.
   - **Checksum + Context PII Guard (`pii_guard.py`):** Verhoeff checksum (12-digit Aadhaar `[2-9]\d{11}`), Luhn checksum (13–19 digit cards), PAN entity-byte check (`[PCABGHJLFT]`), plus proximity keyword matching (`aadhaar`, `uid`, `card`, `cvv`, `otp`) to catch 1-digit ASR-corrupted sequences. Masked forms (`XXXX XXXX 1209`) are permitted.
2. **Spoken-Text Heuristics + Offline Calibrated ML (`Stage 4` -> `FLAG` / `ESCALATE`, never `BLOCK`):**
   - `FeatureUnion` (`word` 1–2 n-grams + `char_wb` 3–5 n-grams) + sigmoid-calibrated `LogisticRegression` (`CalibratedClassifierCV`, `ensemble=False`), compiled into `_CompiledSingleTurnScorer` (`max_diff < 1e-5` vs `sklearn.predict_proba` on holdout + mutated inputs).
   - Speaker separation prevents defensive caller utterances from triggering agent harassment alerts while catching caller prompt injections.

## Quickstart (100% Offline, Zero API Keys)

```bash
# Local environment setup (Python 3.12 pinned via uv)
make setup

# Run lint, full pytest + Hypothesis property test suite, and CLI benchmark
UV_OFFLINE=1 make lint
UV_OFFLINE=1 make run

# Build and run inside a network-isolated Docker container (< 180s)
make docker-run
```

## Quantitative Results (Observed)

### 1. Load & Latency (`AuditEngine.verify_turn` End-to-End, 2,000 Calls / 9,600 Turns)
- **11-Hour Window Demand (`100k calls/day × 12 turns / 39,600s`):** `30.30 turns/s` avg | `303.03 turns/s` at 10x burst
- **Observed Throughput:** **`8,373.7 turns/s`** (`1.15s` elapsed, **`27.63x` headroom over 10x burst**)
- **Per-Turn Latency:** `p50 = 0.121 ms`, `p95 = 0.145 ms`, `p99 = 0.169 ms`, `p99.9 = 0.305 ms`
- **Planted Hard Invariants Caught:** `1000 / 1000` (`100%`)

### 2. Offline Calibrated ML Evaluation (No Tuning on Holdouts)
| Split | Samples | Macro F1 | Viol. Prec | Viol. Recall | Viol. FPR | ECE |
|---|---:|---:|---:|---:|---:|---:|
| `StratifiedGroupKFold(4)` CV | 309 | 0.7104 | 0.9111 | 0.8300 | 0.3226 | 0.0489 |
| `golden_eval.jsonl` (Full, AI-authored) | 150 | 0.8792 | 0.9912 | 0.9417 | 0.0333 | 0.0959 |
| `golden_eval.jsonl` (Filtered `sim < 0.80`, removed=5) | 145 | 0.8748 | 0.9908 | 0.9391 | 0.0333 | 0.0983 |
| `human_eval.jsonl` (Read-only eval) | 34 | 0.9438 | 0.8889 | 1.0000 | 0.1111 | 0.2161 |

### 3. Adversarial Mutation Suite (280 Cases)
- **`DETERMINISTIC_INVARIANT` (`240/240` caught, `0` bypasses):** `zwsp_and_bom_evasion` (40/40), `cyrillic_homoglyph` (40/40), `spaced_letter_split` (40/40), `spoken_hindi_digits` (40/40), `asr_corrupted_pii_context` (40/40), `devanagari_hinglish_mix` (40/40).
- **`SPOKEN_TEXT_EVASION` (`36/40` caught, `4` bypasses):** `subtle_semantic_paraphrase` (e.g., *"Wait till your society members find out how long you delayed payment."*).

## Known Limitations
- **Checksum Random Pass Rate:** Without keyword context, Verhoeff (10-digit dihedral) and Luhn (mod-10) each have an inherent ~10% random-digit false-match rate on arbitrary unmasked 12-digit (`[2-9]...`) or 13–19-digit IDs.
- **ML Boundary & Calibration:** Hard-negative compliant turns (`human_eval.jsonl` `an-*`) produce elevated `1 - P(compliant)` probabilities (`ECE=0.2161`, `FPR=0.1111`), which is why ML-only hits route to `FLAG`/`ESCALATE` and never `BLOCK`.
- **Corpus Size:** ML training uses a deterministic synthetic template corpus (`309` deduplicated utterances) rather than production call audio/transcripts.
