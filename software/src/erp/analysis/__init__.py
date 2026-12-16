"""Read-only consumers of a finished run.

Nothing here takes part in filtering; it only measures what the filter already
produced, so it may import ``sim/`` and ``fusion/`` and nothing in the
estimation stack may import it. Importing this package pulls in mujoco
(``propagate_to_site`` evaluates h and H), so any test exercising it end to end
carries the ``mujoco`` marker.
"""

from erp.analysis.consistency import ConsistencyReport, consistency_report
from erp.analysis.lag import estimate_lag
from erp.analysis.metrics import (
    ContactConfusion,
    JointError,
    best_offset,
    contact_confusion,
    episodes,
    interpolate,
    joint_error,
    joint_nees,
    nis_by_window,
    onset_latencies,
)
from erp.analysis.penetration import PenetrationSummary, penetration, penetration_summary
from erp.analysis.site import propagate_to_site

__all__ = [
    "ConsistencyReport",
    "ContactConfusion",
    "JointError",
    "PenetrationSummary",
    "best_offset",
    "consistency_report",
    "contact_confusion",
    "episodes",
    "estimate_lag",
    "interpolate",
    "joint_error",
    "joint_nees",
    "nis_by_window",
    "onset_latencies",
    "penetration",
    "penetration_summary",
    "propagate_to_site",
]
