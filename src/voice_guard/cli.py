"""CLI entrypoint for the offline voice agent safety verification framework."""

from __future__ import annotations

import platform
import sys

import numpy as np
import pydantic
import sklearn


def main() -> int:
    """Run offline environment sanity check (Phase 0 skeleton)."""
    print(
        f"voice-guard 0.1.0 | python={platform.python_version()} | "
        f"pydantic={pydantic.__version__} | numpy={np.__version__} | "
        f"sklearn={sklearn.__version__} | status=READY"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
