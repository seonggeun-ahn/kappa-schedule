"""Tilt schedules for the sampler training energy mu + kappa_k * sigma."""
import math


def kappa_schedule_value(name, k, K, kappa0=1.0, sign=1.0, switch_frac=0.5):
    """course_opt kappa schedule; k = 0..K-1 is the query round, K the number of rounds.
    'switch' turns kappa off at round switch_frac*K; switch25/switch75 are fixed-fraction aliases."""
    if name == "zero":
        f = 0.0
    elif name == "const":
        f = 1.0
    elif name in ("switch", "switch25", "switch75"):
        frac = {"switch": switch_frac, "switch25": 0.25, "switch75": 0.75}[name]
        f = 1.0 if k < frac * K else 0.0
    elif name == "linear":
        f = max(0.0, 1.0 - k / max(K - 1, 1))
    elif name == "cosine":
        f = 0.5 * (1.0 + math.cos(math.pi * min(k, K - 1) / max(K - 1, 1)))
    else:
        raise ValueError(f"unknown kappa_schedule {name!r}")
    return float(sign * kappa0 * f)
