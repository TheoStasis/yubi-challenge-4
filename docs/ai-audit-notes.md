# AI Assistance Audit Notes (for SUBMISSION.md Section 8)

Running log of real bugs, flawed assumptions, and edge cases diagnosed and fixed during development.

<!-- Format: 3-line notes per issue: Symptom / Root Cause / Fix & Verification -->

- **Phase 0 Docker Build Cache Assumption:** `uv sync --frozen --no-install-project` does not pre-fetch `[build-system]` build dependencies (`hatchling`), causing a subsequent `uv sync --frozen --offline` layer to fail. Fixed by running `uv sync --frozen --no-editable` during `docker build` and enforcing `UV_OFFLINE=1` + `--offline --no-sync` at container runtime.
