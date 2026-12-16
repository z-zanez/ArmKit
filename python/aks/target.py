from dataclasses import dataclass
from functools import lru_cache
import ctypes
import platform


@lru_cache(maxsize=1)
def _linux_arm_interface():
    # ELF auxiliary capabilities and libc entry points are process-invariant.
    # Vector lengths are thread state and must never be cached here.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.getauxval.argtypes = [ctypes.c_ulong]
    libc.getauxval.restype = ctypes.c_ulong
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    libc.prctl.restype = ctypes.c_int
    cap, cap2 = libc.getauxval(16), libc.getauxval(26)
    features = []
    for name, value, bit in (("sve", cap, 22), ("sve2", cap2, 1), ("sve-bf16", cap2, 12),
                             ("sme", cap2, 23), ("sme2", cap2, 37),
                             ("sme-i16i64", cap2, 24), ("sme-f64f64", cap2, 25),
                             ("sme-i8i32", cap2, 26), ("sme-f16f32", cap2, 27),
                             ("sme-b16f32", cap2, 28), ("sme-f32f32", cap2, 29),
                             ("sme-fa64", cap2, 30)):
        if value & (1 << bit): features.append(name)
    return libc, tuple(features)


@dataclass(frozen=True)
class Target:
    triple: str
    cpu: str = "generic"
    features: tuple = ()
    sve_bits: int | None = None
    sme_bits: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "features", tuple(sorted(set(self.features))))
        object.__setattr__(self, "_feature_set", frozenset(self.features))
        if "sme2" in self.features and "sme" not in self.features:
            raise ValueError("SME2 target must explicitly include SME")
        if any(f.startswith("sme-") for f in self.features) and "sme" not in self.features:
            raise ValueError("SME datatype/extensions require base SME capability")
        for label, bits in (("sve", self.sve_bits), ("sme", self.sme_bits)):
            if bits is not None and (type(bits) is not int or bits < 128 or bits > 2048 or bits % 128):
                raise ValueError(f"invalid {label} vector length: {bits}")
            if bits is not None and label not in self.features:
                raise ValueError(f"{label} vector length requires {label} capability")

    def require(self, *features):
        if self._feature_set.issuperset(features):
            return
        missing = set(features) - self._feature_set
        raise ValueError(f"target {self.cpu} is missing capabilities: {', '.join(sorted(missing))}")

    def to_dict(self):
        return {"triple": self.triple, "cpu": self.cpu, "features": list(self.features),
                "sve_bits": self.sve_bits, "sme_bits": self.sme_bits}

    @classmethod
    def host(cls):
        machine, system = platform.machine().lower(), platform.system().lower()
        if machine not in {"aarch64", "arm64"} or system != "linux":
            return cls(f"{machine}-{system}")
        libc, features = _linux_arm_interface()
        lengths = {}
        for name, operation in (("sve", 51), ("sme", 64)):
            if name in features:
                result = libc.prctl(operation, 0, 0, 0, 0)
                if result < 0: raise OSError(ctypes.get_errno(), f"cannot query {name} vector length")
                lengths[name] = (result & 65535) * 8
        if cls is Target:
            return _observed_host_target(features, lengths.get("sve"), lengths.get("sme"))
        return cls("aarch64-linux-gnu", features=tuple(features),
                   sve_bits=lengths.get("sve"), sme_bits=lengths.get("sme"))


@lru_cache(maxsize=256)
def _observed_host_target(features, sve_bits, sme_bits):
    return Target("aarch64-linux-gnu", features=features, sve_bits=sve_bits, sme_bits=sme_bits)


_DEFAULT_HOST_QUERY = Target.host.__func__


class _NativeHostProbe:
    """Native current-thread query with the same immutable Target value cache."""

    def __init__(self, query, initial):
        self._query, self._initial = query, initial

    def __call__(self):
        host = Target.host
        if (getattr(host, '__func__', None) is not _DEFAULT_HOST_QUERY or
                self._initial.triple != 'aarch64-linux-gnu'):
            return host()
        sve_bits, sme_bits = self._query()
        return _observed_host_target(self._initial.features, sve_bits, sme_bits)
