Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Tanay Kumar Dharmendra Shahi
Institution & Roll Identifier: Vellore Institute of Technology | 23BCE10253
GitHub Repository Link: https://github.com/TheoStasis/yubi-challenge-4
Target Commit Hash: 3ca47d86bab6f1407f82e24a1594f33d1b6ce136

## 1. Problem Definition
Autonomous Indian financial/collections voice agents require continuous verification at **100,000 daily calls** compressed into the **11-hour RBI calling window (`08:00–19:00` local borrower time = 39,600s)**. At 12 turns/call, this requires **30.30 turns/s average** and **303.03 turns/s at 10x burst**. A single compliance breach (off-hours calling, ignored opt-out, unverified debt disclosure, unredacted Aadhaar/PAN/Card, unauthorized waiver, threat, or prompt injection) creates severe regulatory liability.

## 2. Solution Approach with usecase
`voice-guard` acts as a synchronous per-turn guardrail before TTS synthesis and an offline CI batch auditor (`make run`):
1. Caller/agent audio transcripts enter `AuditEngine.verify_turn(context, turn)` with optional `ActionProposal`.
2. **Stage 0** canonicalizes ASR/Hinglish/Indic text and extracts opt-out, debt, follow-up, and discount cues.
3. **Stages 1–3** deterministically `BLOCK` hard regulatory/PII violations regardless of `ActionProposal` labels.
4. **Stage 4** scores nuanced paraphrases via calibrated ML (`FLAG`/`ESCALATE` only).
- **Trade-off & Rationale:** Hard invariants never depend on ML (preventing false-allow safety bypasses and false-block ML errors), while ML adds semantic coverage without gating deterministic rules.

## 3. User Interface Design wherever applicable
Because automated evaluation runs headless inside `--network=none` Docker (`<180s`), `voice-guard` provides: (a) a typed Python SDK (`AuditEngine.verify_turn`, `audit_conversation`), and (b) a zero-dependency CLI (`make run` / `voice-guard`) printing benchmark, holdout, and per-mutation adversarial tables while saving `artifacts/benchmark_report.json`.

## 4. System Architecture & Technical Approach
- **Normalizer (`normalizer.py`):** NFKC, preserves Indic ZWNJ/ZWJ while stripping `\u200b`/`\ufeff`/bidi, maps Cyrillic homoglyphs, collapses partial-split tokens, parses compound EN/HI number words (`forty five thousand`), and extracts bidirectional debt/discount/DND cues.
- **Call-State FSM (`fsm.py`):** `ZoneInfo` calling-window gate (clamped `[08:00, 19:00)` plus `explicit_consent_until`), monotonic `DND_TERMINATED` state, and identity/third-party disclosure gate inspecting both `ActionProposal` and spoken cues.
- **Flat Typed Rule Registry (`rules.py`):** `RULES_REGISTRY` checks numeric validity (`NaN`/`Inf`/`bool` via `NumericOrStr`), waiver/settlement bounds, Hindi SOV threats, and clause-scoped negated threats (`FLAG`).
- **PII Guard (`pii_guard.py`):** Pure-Python Verhoeff (Aadhaar), Luhn (cards), case-insensitive PAN entity-byte validator, and keyword-proximity ASR digit redaction across space/hyphen/comma delimiters.
- **Offline ML (`ml_classifier.py`):** Word (1–2) + `char_wb` (3–5) TF-IDF + Platt-calibrated `LogisticRegression` (`CalibratedClassifierCV`), compiled into `_CompiledSingleTurnScorer` (`max_diff < 1e-5` vs `sklearn` on 300 inputs; plain `sklearn` ran `770.8 turns/s` vs `>10k turns/s` compiled).

## 5. Invariants, Concurrency & Edge Conditions
- **Guaranteed Invariants (Deterministic Stages 1–3):** `[08:00, 19:00)` local window clamping, fail-closed unknown TZ/naive timestamps/non-finite numbers, monotonic DND lock, pre-verification/third-party debt disclosure blocks, and Verhoeff/Luhn/PAN redaction.
- **Concurrency Scope:** Single-process engine threading immutable `CallContext` snapshots; multi-threaded thread safety is not tested or claimed.
- **Edge & Adversarial Coverage:** **50 `pytest` tests** including **7 Hypothesis property tests** (`200` examples each) and **240** tested deterministic-invariant mutations (`0` bypasses observed across those tested mutations and property inputs).

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** `12th Gen Intel(R) Core(TM) i5-12500H`, Python 3.12.16, single-process (`UV_OFFLINE=1 make run`, 50/50 tests in `27.89s`).
- **End-to-End Workload (`2,000` calls / `9,600` turns, averaging `4.8 turns/call` vs `12` assumed):** **`5,441.8 turns/s`** (`17.96x` headroom over `303.03` 10x burst), `p50=0.193ms`, `p95=0.232ms`, `p99=0.257ms`, `1000/1000` planted hard invariants caught.
- **Unmodified ML Evaluations:** `StratifiedGroupKFold(4)` CV (`n=309`: `macro_f1=0.7104`, `ece=0.0489`); `golden_eval.jsonl` (`n=150`: `macro_f1=0.8792`, `fpr=0.0333`, `ece=0.0959`; `sim<0.80`, `removed=5`: `macro_f1=0.8748`); `mixed_eval.jsonl` (`n=34`: `macro_f1=0.9196`, `viol_rec=1.0000`, `fpr=0.1667`, `ece=0.2050`; `user_provided` `n=20`: `macro_f1=1.0000`; `ai_claude` `n=14` compliant hard-negatives: `fpr=0.2143`, `ece=0.3882`). Adversarial suite (`280` cases): `240/240` deterministic caught, `36/40` subtle paraphrases caught.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs & Known False Alarms:** Deterministic-first CPU inference avoids GPU/API latency, trading recall on `4/40` subtle paraphrases and OOV Indic scripts (`has_usable_features=False` abstains instead of guessing). Known ML false alarms: `"Interest rate is 18 percent per annum"` (`ESCALATE`, `p=0.860`) and `"You will not be arrested; nobody will visit you"` (`ESCALATE`, `p=0.920`). Verhoeff/Luhn carry a ~10% random-digit match rate without keywords.
- **10x Scale Bottlenecks & Remediation:** Single-process GIL and in-memory `CallContext` cap vertical throughput; scaling 10x+ shards calls horizontally by `call_id` across stateless workers backed by Redis `CallContext` state and batched `predict_batch`.

## 8. AI Assistance Audit Log
- **Tools Used:** Google Antigravity CLI (Gemini) assisted with code/test scaffolding and wrote `golden_eval.jsonl`; `mixed_eval.jsonl` includes 20 user-provided and 14 `ai_claude`-labeled evaluation lines from external review.
- **Diagnosed Bugs Fixed:** (1) `ActionProposal`-only checks missed `"Aapka 12000 rupaye baaki hai"`, `"You owe us forty five thousand"`, `"80% discount"` (`\b` failed after `%`), and `END_CALL`-labelled post-DND follow-ups; (2) OOV Devanagari text fell through to ML intercept priors (`harassment`), fixed via `has_usable_features`; (3) negated threats false-blocked, fixed via clause-scoped `FLAG`; (4) fixed `char_wb` compiled-scorer drift (`0.1326` -> `2.92e-07`), Pydantic `bool`-to-`float` coercion, and Docker `--no-editable` paths.
