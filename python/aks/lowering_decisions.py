"""Nonsemantic selection evidence from actual lowering and emitted IR."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Decision:
    path: str
    operation: str
    shape: tuple
    operand_shapes: tuple
    dtype: str
    reason: str | None


def record(driver, path, node, reason=None):
    decisions = getattr(driver, 'lowering_decisions', None)
    if decisions is not None:
        decisions.append(Decision(path, node.op, tuple(node.shape),
            tuple(tuple(a.shape) for a in node.args), node.dtype.value, reason))


def report(program):
    # These markers describe emitted sites, not dynamic execution or speed.
    markers = ('mapped_consumer', 'mapped_epilogue', 'fp32_map_pipeline',
               'column_banks', 'wide_column_banks', 'bf16_column_banks',
               'shared_za', 'retained_loop')
    sites = []
    def visit(block):
        for ins in block:
            selected = {key: ins.attrs[key] for key in markers if ins.attrs.get(key)}
            if selected:
                sites.append(dict(instruction=ins.op, markers=selected))
            visit(ins.body)
    visit(program.setup)
    visit(program.body)
    return dict(scope='lowering-selection-evidence',
        decisions=[dict(site=index, status='selected' if item.reason is None else 'declined',
                        **asdict(item)) for index, item in enumerate(program.lowering_decisions)],
        emitted_sites=sites, exhaustive=False, runtime_execution_proven=False,
        performance_predicted=False)
