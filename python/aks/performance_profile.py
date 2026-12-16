"""Read-only machine calibration lookup; normal compilation never benchmarks."""
from functools import lru_cache
import json
import os
from pathlib import Path
import platform

from .candidate_cost import TargetPerformanceProfile


@lru_cache(maxsize=16)
def bundled_profile(name):
    import re
    if not isinstance(name, str) or not re.fullmatch(r'[0-9a-f]{8}-(?:c|llvm)', name):
        raise ValueError('invalid bundled performance profile name')
    path = Path(__file__).with_name('profiles') / (name + '.json')
    profile = TargetPerformanceProfile(json.loads(path.read_text()))
    context = profile.data['context']
    if name != f"{context['midr']:08x}-{context['backend']}":
        raise ValueError('performance profile identity differs from its name')
    return profile


@lru_cache(maxsize=1)
def host_midr():
    if platform.system() != 'Linux' or platform.machine() != 'aarch64':
        return None
    cpus = sorted(os.sched_getaffinity(0))
    if not cpus:
        return None
    path = Path(f'/sys/devices/system/cpu/cpu{cpus[0]}/regs/identification/midr_el1')
    try:
        return int(path.read_text().strip(), 0)
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=16)
def host_profiles(target):
    # Explicit remote targets must not inherit the compiler host's calibration.
    from .target import Target
    midr = host_midr()
    if midr is None or target != Target.host():
        return ()
    result = []
    for backend in ('c', 'llvm'):
        path = Path(__file__).with_name('profiles') / f'{midr:08x}-{backend}.json'
        if not path.is_file():
            continue
        profile = bundled_profile(f'{midr:08x}-{backend}')
        context = profile.data['context']
        if (context['midr'] == midr and context['backend'] == backend
                and context['sve_bits'] == target.sve_bits and context['sme_bits'] == target.sme_bits):
            result.append(profile)
    return tuple(result)


def for_resources(resources, backend, compiler=None, *, include_panel_only=False):
    """Offline selection reads only its explicit resource context."""
    for profile in resources.performance_profiles:
        if not include_panel_only and profile.data.get('scope') == 'row_panels':
            continue
        context = profile.data['context']
        if context['backend'] != backend:
            continue
        if (context.get('sve_bits', resources.target.sve_bits) != resources.target.sve_bits
                or context.get('sme_bits', resources.target.sme_bits) != resources.target.sme_bits):
            continue
        if (context.get('workers') != resources.workers
                or context.get('cache_bytes') != resources.cache_bytes):
            continue
        if compiler is not None:
            identity = compiler.identity
            expected = context.get('compiler')
            if expected is not None and any(identity.get(k) != expected.get(k)
                    for k in ('sha256', 'triple', 'flags')):
                continue
        return profile
    return None
