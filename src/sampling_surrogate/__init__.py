from .compress import compress_energy, compress_energy_grad_scale
from .features import FeatureMap, pair_distances
from .surrogate import MIN_OBS, GPSurrogate

__version__ = "0.2.0"

__all__ = ["GPSurrogate", "FeatureMap", "pair_distances",
           "compress_energy", "compress_energy_grad_scale", "MIN_OBS"]
