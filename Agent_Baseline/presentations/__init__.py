"""Registry of all presentation strategies, keyed by pipeline name.

Adding a new pipeline variant means adding one `PresentationStrategy` instance
here (or a new small strategy file + registry entry) -- the shared engine
(`Agent_Baseline/engine.py`) and the shared user-response method
(`DesignerUserAgent.respond_to_presentation`) never need to change.
"""
from .no_interaction import NoInteractionPresentation
from .iterative_generation import PRESENTATIONS as _ITERATIVE
from .clarification import PRESENTATIONS as _CLARIFICATION
from .crystallization import PRESENTATIONS as _CRYSTALLIZATION

PRESENTATIONS = {
    "no_interaction": NoInteractionPresentation(),
    **_ITERATIVE,
    **_CLARIFICATION,
    **_CRYSTALLIZATION,
}
