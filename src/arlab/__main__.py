"""Enable ``python -m arlab`` as an alternative to the ``arlab`` console script.

Useful when the script directory is not on PATH — a common situation on Windows
and inside fresh virtualenvs.
"""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
