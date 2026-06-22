"""Make the ``src`` layout importable during tests.

This adds the project ``src`` directory to ``sys.path`` so ``import mlproject``
works without an editable install. It mirrors the ``pythonpath`` setting in
pyproject so the tests run the same way from any tool.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
SRC = os.path.abspath(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
