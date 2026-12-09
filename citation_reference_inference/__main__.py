"""Module entry point for `python -m citation_reference_inference`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
