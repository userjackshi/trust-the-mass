"""Pytest bootstrap: put this directory on sys.path so `import metrics` etc. resolve.

The math core (metrics, best_subset) needs only torch, so the
suite in tests/ runs on CPU without a model or GPU.
"""

import os
import sys

_HERE = os.path.dirname(__file__)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
