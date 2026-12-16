"""Short-lived scalar snapshots for the loops of one packed memory read."""
from contextlib import contextmanager
import math


@contextmanager
def retain(driver, read, body):
    saved, seen, pending = [], set(), [read.args[2], read.args[-2]]
    try:
        while pending:
            node = pending.pop()
            if node in seen or node in driver.region_values:
                continue
            seen.add(node)
            if node in driver.materialized:
                if node.op == 'input' and node.dtype.value == 'i32' and math.prod(node.shape) == 1:
                    indices = tuple(driver.const(body, 0) for _ in node.shape)
                    driver.region_values[node] = driver.materialized_load(node, indices, body)
                    saved.append(node)
                continue
            pending.extend(node.args)
        yield
    finally:
        for node in saved:
            del driver.region_values[node]
