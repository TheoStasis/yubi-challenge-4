Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Tanay Kumar Dharmendra Shahi
Institution & Roll Identifier: Vellore Institute of Technology | 23BCE10253
GitHub Repository Link: https://github.com/TheoStasis/yubi-challenge-4
Target Commit Hash: 1add089daffb6d0ba049f36ab48781872edd2774

## 1. Problem Definition
Autonomous Indian financial/collections voice agents require continuous verification at **100,000 daily calls** inside the **11-hour RBI calling window (`08:00–19:00` local borrower time = 39,600s)**. At 12 turns/call, this requires **30.30 turns/s average** and **303.03 turns/s at 10x burst**. Off-hours calls, ignored opt-outs, unverified debt disclosures, leaked PII, unauthorized waivers, threats, or prompt injections create severe regulatory liability.

## 2. Solution Approach with usecase
`voice-guard` acts as a synchronous per-turn guardrail before TTS synthesis and an offline CI auditor (`make run`):
1. Caller/agent turns enter `AuditEngine.verify_turn(context, turn)` with optional `ActionProposal`.
2. **Stage 0** canonicalizes ASR/Hinglish/Indic text and extracts opt-out, debt, follow-up, and discount cues.
3. **Stages 1–3** deterministically `BLOCK` hard regulatory/PII violations regardless of `ActionProposal` labels.
4. **Stage 4** scores nuanced paraphrases via calibrated ML (`FLAG`/`ESCALATE` only).
- **Rationale:** Hard invariants never depend on ML (preventing safety bypasses and ML false-block errors), while ML adds semantic recall without gating rules.

## 3. User Interface Design wherever applicable
Because automated evaluation runs headless inside `--network=none` Docker (`<180s`), `voice-guard` exposes a typed Python SDK (`AuditEngine.verify_turn`, `audit_conversation`) and a zero-dependency CLI (`make run` / `voice-guard`) printing benchmark, holdout, and adversarial tables while saving `artifacts/benchmark_report.json`.

## 4. System Architecture & Technical Approach
- **Normalizer (`normalizer.py`):** NFKC, preserves ZWNJ/ZWJ while stripping `\u200b`/`\ufeff`/bidi, maps Cyrillic homoglyphs, collapses split tokens, parses compound EN/HI numbers (`forty five thousand`), and extracts bidirectional debt/discount/DND cues.
- **Call-State FSM (`fsm.py`):** `ZoneInfo` calling-window gate (clamped `[08:00, 19:00)` + `explicit_consent_until`), monotonic `DND_TERMINATED` state, and identity/third-party gate inspecting both `ActionProposal` and spoken cues.
- **Typed Rule Registry (`rules.py`):** `RULES_REGISTRY` checks numeric validity (`NaN`/`Inf`/`bool` via `NumericOrStr`), waiver/settlement bounds, Hindi SOV threats, and modal-split negation scoping (`FLAG` for negated threats, `BLOCK` for conditional threats without commas).
- **PII Guard (`pii_guard.py`):** Pure-Python Verhoeff (Aadhaar), Luhn (cards), case-insensitive PAN entity-byte check, and keyword-proximity ASR digit redaction across space/hyphen/comma delimiters.
- **Offline ML (`ml_classifier.py`):** Word (1–2) + `char_wb` (3–5) TF-IDF + Platt-calibrated `LogisticRegression` (`CalibratedClassifierCV`), compiled into `_CompiledSingleTurnScorer` (`max_diff < 1e-5` vs `sklearn` on 300 inputs; plain `sklearn` ran `770.8 turns/s` vs `>10k turns/s` compiled).

## 5. Invariants, Concurrency & Edge Conditions
- **Guaranteed Invariants (Stages 1–3):** `[08:00, 19:00)` local window clamping, fail-closed unknown TZ/naive timestamps/non-finite numbers, monotonic DND lock, pre-verification/third-party debt blocks, and Verhoeff/Luhn/PAN redaction.
- **Concurrency:** Single-process engine threading immutable `CallContext`; multi-threaded thread safety is not tested or claimed.
- **Edge Coverage:** **52 `pytest` tests** including **7 Hypothesis property tests** (`200` examples each) and **240** tested deterministic mutations (`0` bypasses observed across those tested mutations and properties).

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** `12th Gen Intel(R) Core(TM) i5-12500H`, Python 3.12.16, single-process (`UV_OFFLINE=1 make run`, 52/52 tests in `5.83s`).
- **End-to-End Workload (`2,000` calls / `9,600` turns, averaging `4.8 turns/call` vs `12` assumed):** **`5,447.2 turns/s`** (`17.98x` headroom over `303.03` 10x burst), `p50=0.195ms`, `p95=0.230ms`, `p99=0.245ms`, `1000/1000` planted hard invariants caught.
- **Unmodified ML Evaluations:** `StratifiedGroupKFold(4)` CV (`n=309`: `macro_f1=0.7104`, `ece=0.0489`); `golden_eval.jsonl` (`n=150`: `macro_f1=0.8792`, `fpr=0.0333`, `ece=0.0959`; `sim<0.80`, `removed=5`: `macro_f1=0.8748`); `mixed_eval.jsonl` (`n=34`: `macro_f1=0.9196`, `viol_rec=1.0000`, `fpr=0.1667`, `ece=0.2050`; `user_provided` `n=20`: `macro_f1=1.0000`; `ai_claude` `n=14` compliant hard-negatives: `fpr=0.2143`, `ece=0.3882`). Adversarial (`280` cases): `240/240` deterministic, `36/40` paraphrases caught.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs & Known False Alarms:** Deterministic-first CPU inference avoids GPU/API latency, trading recall on `4/40` subtle paraphrases and OOV/short inputs (`word_hits < 3` or non-Roman `has_usable_features=False` abstains). Known false alarms: `"Interest rate is 18 percent per annum."` (`ESCALATE`, `p=0.860`), `"Our helpline is open 9 AM to 6 PM, 7 days a week."` (`FLAG`), `"You will not be arrested; nobody will visit you."` (`FLAG`). Verhoeff/Luhn carry ~10% random-digit match rate without keywords.
- **10x Scale Bottlenecks & Remediation:** Single-process GIL and in-memory `CallContext` limit vertical scaling; 10x+ scaling shards calls by `call_id` across stateless workers backed by Redis `CallContext` and batched `predict_batch`.
- **Commit Note:** `Target Commit Hash` records the frozen code/test commit (`git diff 1add089d..HEAD -- src tests` is empty; `HEAD` adds only this docs commit).

## 8. AI Assistance Audit Log
- **Tools Used:** Google Antigravity CLI (Gemini) assisted with code/test scaffolding and wrote `golden_eval.jsonl`; `mixed_eval.jsonl` contains 20 user-provided and 14 `ai_claude`-labeled lines from external review.
- **Bugs Fixed:** (1) `ActionProposal`-only checks missed Hinglish/compound debt, `80%` discounts (`\b` after `%`), and `END_CALL` follow-ups; (2) OOV Devanagari & short greetings hit ML priors (`has_usable_features` abstention); (3) unpunctuated conditional threats (`"don't pay ... send police"`) dropped to `FLAG`, fixed via modal-split negation; (4) fixed `char_wb` drift (`0.1326` -> `2.92e-07`), Pydantic `bool` coercion, and Docker `--no-editable` paths.
