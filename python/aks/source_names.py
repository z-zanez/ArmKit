"""Strict alpha-equivalence for historical loop-guard temporary identifiers."""
import re

_GUARD = re.compile(r'\bloop_guard_[0-9]+\b')

def equivalent_guard_names(left, right):
    def canonical(source):
        names = {}
        def rename(match):
            name = match.group()
            if name not in names: names[name] = f'loop_guard_{len(names)}'
            return names[name]
        return _GUARD.sub(rename, source)
    return canonical(left) == canonical(right)
