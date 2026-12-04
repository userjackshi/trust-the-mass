"""The needle production rule registration.

Importing this module performs the one registration: binding the six registered needle
workload rules (configs/registrations/needle-rules-v1.md, implemented verbatim in
launchers/needle_rules_v1.py from the staged RULER niah_single_2 record) to the
rule-id pair every needle experiment file carries. Foreign or unknown rule pairs stay
unbound and refuse.
kvbench.launchers.core imports this module, so production launches bind here; tests
that need the unbound state clear the registry explicitly and restore it.
"""

from kvbench.launchers.needle_binding import register_needle_binding
from kvbench.launchers.needle_rules_v1 import v1_binding

_V1_BINDING = v1_binding()


def register_production_rules() -> None:
    """Bind the registered needle rules (idempotent: one module-level binding object)."""
    register_needle_binding(_V1_BINDING)


register_production_rules()
