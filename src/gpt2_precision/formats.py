"""Precision names and configuration, independent of PyTorch imports."""
from dataclasses import dataclass
from fnmatch import fnmatchcase

FORMATS = ("fp32", "fp16", "fp8_e4m3", "fp8_e5m2",
           "block_fp8_e4m3", "block_fp8_e5m2", "block_int8", "bf16",
           "fp6_e2m3", "fp6_e3m2", "fp4_e2m1",
           "block_fp6_e2m3", "block_fp6_e3m2", "block_fp4_e2m1")
ALIASES = {"e4m3": "fp8_e4m3", "e5m2": "fp8_e5m2", "m5m2": "fp8_e5m2",
           "fp8_m5m2": "fp8_e5m2", "block_fp8_m5m2": "block_fp8_e5m2",
           "bfloat16": "bf16", "e2m3": "fp6_e2m3", "e3m2": "fp6_e3m2", "e2m1": "fp4_e2m1"}
# (exponent bits, mantissa bits) of the OCP Microscaling element types. They
# have a sign bit and subnormals, but no infinities or NaNs.
MINIFLOATS = {"e2m3": (2, 3), "e3m2": (3, 2), "e2m1": (2, 1)}


def canonical_format(name):
    name = ALIASES.get(name.lower(), name.lower())
    if name not in FORMATS:
        raise ValueError(f"Unknown weight format {name!r}; choose from {FORMATS}")
    return name


def resolve_format(name, default, rules):
    """Return the first glob rule matching a parameter name, else the default."""
    return next((fmt for pattern, fmt in rules.items() if fnmatchcase(name, pattern)), default)


@dataclass(frozen=True)
class QuantSpec:
    name: str = "fp32"
    block_size: int = 32

    def __post_init__(self):
        object.__setattr__(self, "name", canonical_format(self.name))
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError("block_size must be a positive integer")
