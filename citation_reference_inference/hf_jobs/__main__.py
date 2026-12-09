"""Module entry point for `python -m citation_reference_inference.hf_jobs`."""

from __future__ import annotations

import sys

from .hf_job_runner import main

if __name__ == "__main__":
    sys.exit(main())
