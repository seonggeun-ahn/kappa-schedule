from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))        # experiments/boltzmann
SAMPLING_SURROGATE = os.environ.get(
    "SAMPLING_SURROGATE_SRC", os.path.join(_HERE, "..", "..", "src"))
if os.path.isdir(SAMPLING_SURROGATE) and SAMPLING_SURROGATE not in sys.path:
    sys.path.insert(0, SAMPLING_SURROGATE)

from sampling_surrogate import GPSurrogate as _GPSurrogate  # noqa: E402
from sampling_surrogate.features import FeatureMap  # noqa: E402
from sampling_surrogate.features import pair_distances as _pair_distances  # noqa: E402


class GPSurrogate(_GPSurrogate):
    """`sampling_surrogate.GPSurrogate` built from (n_particles, n_dim): pair-distance features by
    default, or a custom feature map (the 2-D driver uses the identity)."""

    def __init__(self, n_particles, n_dim, device, margin=100.0, kappa=0.0, m=4000,
                 refit_every=1000, recondition=True, feat=None, n_feat=None, **kw):
        if feat is None:
            fmap = _pair_distances(n_particles, n_dim)
        else:
            if n_feat is None:
                raise ValueError("a custom feature map needs its output dimension (n_feat)")
            fmap = feat if isinstance(feat, FeatureMap) else FeatureMap(feat, n_feat, "custom")
        super().__init__(fmap, n_particles * n_dim, device, margin=margin, kappa=kappa, m=m,
                         refit_every=refit_every, recondition=recondition, **kw)
        self.n_p, self.n_d = n_particles, n_dim

    def fit(self, force_refit=False):
        return super().fit(force_refit=bool(force_refit))
