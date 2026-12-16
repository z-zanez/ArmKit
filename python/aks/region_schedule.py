"""Named control-region scheduling shared by both code-generation backends."""

from functools import wraps


def region_names(kernel):
    from .control_flow import regions
    found = set()
    def visit(graph):
        seen = set()
        for node in graph.nodes:
            if node.op not in {'loop_result', 'while_result', 'conditional_result'}: continue
            key = (node.op, node.args, tuple((k, v) for k, v in node.attrs if k != 'output_index'))
            if key in seen: continue
            seen.add(key)
            name = dict(node.attrs).get('region_name')
            if name is not None:
                if name in found: raise ValueError('ambiguous region name: ' + name)
                found.add(name)
            for _, child in regions(node): visit(child)
    visit(kernel)
    return found


def configure(lowerer, kernel, schedule):
    names = region_names(kernel)
    policies = {r.name: r for r in schedule.regions}
    missing = policies.keys() - names
    if missing: raise ValueError('unknown scheduled region: ' + ', '.join(sorted(missing)))
    lowerer.region_policies = policies
    lowerer.region_vectorize = schedule.matrix_engine == 'sve'
    lowerer.region_state_rotation = schedule.state_rotation
    lowerer.region_plan = {}


def scoped_region(function):
    @wraps(function)
    def lower(self, node):
        name = dict(node.attrs).get('region_name')
        previous = self.region_vectorize, self.region_state_rotation
        policy = self.region_policies.get(name)
        if policy is not None:
            if policy.vectorize is not None: self.region_vectorize = policy.vectorize
            if policy.state_rotation is not None: self.region_state_rotation = policy.state_rotation
        try:
            if name is not None:
                self.region_plan[name] = dict(name=name, kind=node.op,
                    vectorize=self.region_vectorize, state_rotation=self.region_state_rotation)
            body = function(self, node)
            if name is not None:
                for instruction in body: instruction.attrs.setdefault('_region', name)
            return body
        finally:
            self.region_vectorize, self.region_state_rotation = previous
    return lower
