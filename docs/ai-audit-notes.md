# AI Assistance Audit Notes (for SUBMISSION.md Section 8)

Running log of real bugs, flawed assumptions, and edge cases diagnosed and fixed during development.

<!-- Format: 3-line notes per issue: Symptom / Root Cause / Fix & Verification -->

- **Phase 0 Docker Build Cache Assumption:** `uv sync --frozen --no-install-project` does not pre-fetch `[build-system]` build dependencies (`hatchling`), causing a subsequent `uv sync --frozen --offline` layer to fail. Fixed by running `uv sync --frozen --no-editable` during `docker build` and enforcing `UV_OFFLINE=1` + `--offline --no-sync` at container runtime.
- **Phase 1 Partial-Split De-obfuscation Edge Case:** Stripping ZWSP in `"p\u200bo l i c e"` left `"po l i c e"`, which a naive single-letter run regex collapsed to `"po lice"`. Fixed by joining non-stopword 2-letter prefixes onto adjacent spaced-letter runs while preserving stopword boundaries like `"my o t p"` -> `"my otp"`.
- **Phase 2 Pydantic Bool-to-Float Coercion Bug:** `float | str | None` in Pydantic v2 lax mode silently coerced `waiver_pct=True` into `1.0`, bypassing `R_NUMERIC_INVALID`. Fixed with a `BeforeValidator` (`NumericOrStr`) that intercepts `bool` values before float coercion so `rules.py` fails closed.
