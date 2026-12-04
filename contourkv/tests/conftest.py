"""Make the package importable when the suite is run from anywhere.

The tests import ``contourkv`` as an installed package would. When the package is not
installed (``pip install -e .`` is optional), put the repository folder that CONTAINS the
package on the path, ahead of everything else, so ``import contourkv`` resolves to
``contourkv/contourkv`` and not to the containing folder itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PACKAGE_PARENT = Path(__file__).resolve().parents[1]

if str(_PACKAGE_PARENT) not in sys.path[:1]:
    sys.path.insert(0, str(_PACKAGE_PARENT))
