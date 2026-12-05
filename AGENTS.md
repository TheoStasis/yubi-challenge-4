# Project Rules: Yubi Challenge — Problem 4 (AI Voice Agent Safety & Invariant Verification)

## Environment & Machine Context
- OS: Fresh EndeavourOS (Arch Linux) on Dell G15 (Hyprland Wayland, Kitty terminal, Zed editor).
- System Python is 3.14. Pin Python 3.12 via `uv` (`uv python pin 3.12`) in Phase 0 so `numpy`/`scikit-learn` install fast prebuilt wheels.
- System libraries/packages may be missing. Check availability (`command -v <tool>`) and provide exact `pacman`/`uv` install commands if needed.
- Python tooling: Strictly use `uv` (`uv init`, `uv add`, `uv run`, `uv.lock`) for deterministic dependency pinning. Never use unpinned `pip install`.
- Git discipline: Work on feature branches (`feat/...`). Do NOT commit or push without user confirmation; the user reviews diffs in Zed first.

## Hard Non-Negotiables (Disqualification Prevention)
1. **100% Offline & Zero API Keys:** Evaluation runs inside Docker with no internet and no external LLM API keys. NEVER depend on OpenAI, Anthropic, Gemini, or any cloud API for core verification, scoring, or tests.
2. **One-Command Execution Under 3 Minutes:** `make run` and `docker run` must build and execute end-to-end (stress simulation + verification + invariant test suite + benchmark report) cleanly within 180 seconds.
3. **Required Repo Schema:** Keep root strictly aligned to: `README.md`, `SUBMISSION.md`, `Dockerfile`, `Makefile`, `pyproject.toml`, `uv.lock`, `src/`, `tests/`.
4. **No Hardcoding / No Toy Regex-Only Logic:** Use principled architecture (deterministic finite-state policy engine + AST/rule evaluation + checksum/regex PII guard + local calibrated ML classifier + adversarial fuzzer).
5. **Property-Based Invariant Proof:** Use `pytest` + `hypothesis` to prove zero bypasses on hard invariants across randomized/adversarial inputs.
6. **SUBMISSION.md Strict Limit:** Must be at most 800 words (`wc -w SUBMISSION.md`) and include Section 8 (AI Assistance Audit Log with at least one real bug/flawed assumption diagnosed and fixed).

## Working Protocol
- Plan first, code second. Never jump ahead to the next phase until the current phase's verification commands pass and the user approves.
- Keep code modular, strongly typed (`pydantic`, type hints), and clean enough to defend line-by-line in a live platform engineering review.
- Whenever a subtle bug, flawed assumption, or edge case occurs during implementation, log a 3-line note in `docs/ai-audit-notes.md` so it can be distilled into `SUBMISSION.md` Section 8.

## Mandatory Self-Verification Gate (End of Every Phase)
Before declaring ANY phase complete:
1. Write unit and edge-case tests in `tests/` covering every new module and invariant introduced in that phase.
2. Run `UV_OFFLINE=1 uv run ruff check src tests` and `UV_OFFLINE=1 uv run pytest -v` yourself, fixing any failures until 100% pass.
3. End your response with a concise **Phase Verification Summary**:
- Exact files created/modified
- Exact `pytest` pass count and edge cases verified
- One single copy-pasteable smoke command I can run in my Bash pane to verify it myself.
