"""Non-executing source navigation and structural diagnostics for kernel authors."""

import ast
from dataclasses import dataclass
import inspect
import io
import tokenize

from .frontend import _BINARY, _METHODS
from .ir import Tensor


@dataclass(frozen=True)
class Finding:
    message: str
    span: tuple
    severity: int = 2
    code: str = 'aks-syntax'


def api_documentation(name, *, member=False):
    if member:
        if name not in _METHODS | {'T', 'shape', 'dtype'}:
            return None
        value = getattr(Tensor, name, None)
        label = 'Tensor.' + name
    else:
        import aks
        if name not in aks.__all__:
            return None
        value, label = getattr(aks, name), 'aks.' + name
    try:
        signature = str(inspect.signature(value))
    except (ValueError, TypeError):
        signature = ''
    description = inspect.getdoc(value) or (
        'Tensor member; input types and shapes are checked when tracing.' if member
        else 'Public AKS API. See the installed language and API documentation.')
    return dict(label=name, detail=label + signature, documentation=description)


class SourceIndex:
    """Index one in-memory document, without importing it or reading its URI.

    Structural warnings are conservative: specialization may discard an
    unsupported branch. Shape, dtype and target checks still require tracing.
    All spans use zero-based Unicode codepoints, not AST byte offsets.
    """

    def __init__(self, text):
        if not isinstance(text, str):
            raise TypeError('source text must be a string')
        self.text = text
        self.lines = text.splitlines(keepends=True) or ['']
        self.findings, self.tokens, self.functions = [], [], []
        self.modules, self.imports = set(), {}
        self.tree = None
        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                                      tokenize.ENCODING, tokenize.ENDMARKER):
                    self.tokens.append(token)
        except (tokenize.TokenError, IndentationError, SyntaxError):
            pass
        try:
            self.tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError) as error:
            line = max(0, (getattr(error, 'lineno', None) or 1) - 1)
            column = max(0, (getattr(error, 'offset', None) or 1) - 1)
            self.findings.append(Finding(str(getattr(error, 'msg', error)),
                (line, column, line, column + 1), severity=1, code='python-syntax'))
            return
        for node in self.tree.body:
            if isinstance(node, ast.Import):
                self.modules.update(a.asname or a.name for a in node.names if a.name == 'aks')
            elif isinstance(node, ast.ImportFrom) and node.module in ('aks', 'aks.frontend', 'aks.jit') and node.level == 0:
                self.imports.update((a.asname or a.name, a.name) for a in node.names if a.name != '*')
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                    self.resolve(d.func if isinstance(d, ast.Call) else d) in ('kernel', 'jit') for d in node.decorator_list):
                self.functions.append(node)
                self._check(node)

    def resolve(self, node):
        if isinstance(node, ast.Name):
            return self.imports.get(node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.modules:
            return node.attr
        return None

    def span(self, node):
        def position(line, column):
            line = max(0, line - 1)
            text = self.lines[min(line, len(self.lines) - 1)]
            return line, len(text.encode('utf-8')[:column].decode('utf-8', errors='ignore'))
        return (*position(node.lineno, node.col_offset),
                *position(getattr(node, 'end_lineno', node.lineno), getattr(node, 'end_col_offset', node.col_offset + 1)))

    def name_span(self, node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for token in self.tokens:
                if token.start[0] == node.lineno and token.type == tokenize.NAME and token.string == node.name:
                    return (token.start[0] - 1, token.start[1], token.end[0] - 1, token.end[1])
        span = self.span(node)
        name = getattr(node, 'arg', getattr(node, 'id', ''))
        return span[:2] + (span[0], span[1] + len(name)) if name else span

    def _check(self, function):
        def warn(node, message, severity=2):
            self.findings.append(Finding(message, self.span(node), severity))
        from .jit import jit
        decorators = [(self.resolve(d.func if isinstance(d, ast.Call) else d), d) for d in function.decorator_list]
        source_jit = any(name == 'jit' for name, _ in decorators)
        tag = '@jit' if source_jit else '@kernel'
        if isinstance(function, ast.AsyncFunctionDef):
            warn(function, tag+' requires an ordinary, not async, function.', 1)
        if function.args.vararg or function.args.kwarg:
            warn(function.args.vararg or function.args.kwarg, tag+' requires explicit parameters, not *args/**kwargs.', 1)
        if source_jit:
            for arg in function.args.posonlyargs+function.args.args+function.args.kwonlyargs:
                if arg.arg in ('outputs', 'workspace'):
                    warn(arg, arg.arg+' is reserved by the @jit call interface.', 1)
        for name, decorator in decorators:
            if isinstance(decorator, ast.Call) and name == 'kernel':
                warn(decorator, 'Use @kernel without parentheses.', 1)
            elif isinstance(decorator, ast.Call) and name == 'jit':
                if decorator.args: warn(decorator, 'Use @jit or @jit(keyword options) as a decorator.', 1)
                options = set(inspect.signature(jit).parameters)-{'function'}
                for keyword in decorator.keywords:
                    if keyword.arg is not None and keyword.arg not in options:
                        warn(keyword, 'Unknown @jit option: '+keyword.arg, 1)
        statements = (ast.Return, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.If,
                      ast.While, ast.For, ast.With, ast.Pass, ast.Expr, ast.Break, ast.Continue, ast.Assert)
        parents = {child: parent for parent in ast.walk(function) for child in ast.iter_child_nodes(parent)}
        expressions = (ast.Constant, ast.Name, ast.Tuple, ast.List, ast.BinOp, ast.UnaryOp,
                       ast.Compare, ast.BoolOp, ast.IfExp, ast.Subscript, ast.Slice, ast.Attribute, ast.Call)
        for statement in function.body:
            annotations = {id(n) for p in ast.walk(statement) if isinstance(p, ast.AnnAssign)
                           for n in ast.walk(p.annotation)}
            for node in ast.walk(statement):
                if id(node) in annotations:
                    continue
                if isinstance(node, ast.stmt) and not isinstance(node, statements):
                    warn(node, f'{type(node).__name__} is not supported in a traced kernel path.')
                elif isinstance(node, ast.expr) and not isinstance(node, expressions):
                    warn(node, f'{type(node).__name__} is not supported in a traced kernel expression.')
                elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(not isinstance(n, (ast.Name, ast.Tuple, ast.List, ast.Store))
                           for t in targets for n in ast.walk(t)):
                        warn(node, 'Assignments bind local names; tensor mutation is not supported.')
                    if isinstance(node, ast.AnnAssign) and node.value is None:
                        warn(node, 'Local declarations require an initial value.')
                    if isinstance(node, ast.AugAssign) and type(node.op) not in _BINARY:
                        warn(node, 'This augmented operator is not supported by the kernel frontend.')
                elif isinstance(node, ast.Call) and (any(isinstance(a, ast.Starred) for a in node.args)
                                                    or any(k.arg is None for k in node.keywords)):
                    warn(node, 'Starred calls are not supported.')
                elif isinstance(node, ast.BinOp) and type(node.op) not in _BINARY:
                    warn(node, 'This binary operator is not supported by the kernel frontend.')
                elif isinstance(node, (ast.Break, ast.Continue)):
                    ancestor = parents.get(node)
                    while ancestor is not None and not isinstance(ancestor, (ast.For, ast.While)):
                        ancestor = parents.get(ancestor)
                    if ancestor is None:
                        warn(node, 'Loop exits require an enclosing for or while.', 1)
                elif isinstance(node, ast.For) and (not isinstance(node.target, ast.Name)
                                                    or not isinstance(node.iter, ast.Call)):
                    warn(node, 'A kernel for loop requires a local induction name and range/static_range call.')
                elif isinstance(node, ast.Expr) and not (isinstance(node.value, ast.Call) or
                        (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))):
                    warn(node, 'Only supported calls or docstrings can be expression statements.')

    def token_at(self, line, column):
        point = (line + 1, column)
        for index, token in enumerate(self.tokens):
            if token.start <= point < token.end and token.type == tokenize.NAME:
                return index, token
        return None

    def function_at(self, line, column):
        point = (line, column)
        functions = [n for n in self.functions if self.span(n)[:2] <= point <= self.span(n)[2:]]
        return min(functions, key=lambda n: n.end_lineno - n.lineno) if functions else None

    def definition(self, line, column):
        found = self.token_at(line, column)
        if not found:
            return None
        index, token = found
        if index and self.tokens[index - 1].string == '.':
            return None
        function = self.function_at(line, column)
        if function:
            args = function.args.posonlyargs + function.args.args + function.args.kwonlyargs
            matches = [n for n in args if n.arg == token.string]
            matches += [n for s in function.body for n in ast.walk(s) if isinstance(n, ast.Name)
                        and isinstance(n.ctx, ast.Store) and n.id == token.string
                        and self.span(n)[:2] <= (line, column)]
            if matches:
                return self.name_span(max(matches, key=lambda n: self.span(n)[:2]))
        candidates = [n for n in self.functions if n.name == token.string]
        return self.name_span(candidates[0]) if len(candidates) == 1 else None

    def hover(self, line, column):
        found = self.token_at(line, column)
        if not found:
            return None
        index, token = found
        attribute = index > 1 and self.tokens[index - 1].string == '.'
        if attribute:
            module = self.tokens[index - 2].string in self.modules
            doc = api_documentation(token.string, member=not module)
        else:
            function = next((f for f in self.functions if f.name == token.string), None)
            if function:
                doc = dict(detail=function.name + '(' + ast.unparse(function.args) + ')',
                           documentation=ast.get_docstring(function) or 'Source-backed AKS kernel.')
            else:
                doc = api_documentation(self.imports.get(token.string, ''))
        if doc:
            return dict(**doc, span=(token.start[0] - 1, token.start[1], token.end[0] - 1, token.end[1]))
        return None

    def complete(self, line, column):
        import aks
        if line < 0 or line >= len(self.lines):
            return []
        point = (line + 1, column)
        if any(t.type in (tokenize.STRING, tokenize.COMMENT) and t.start <= point <= t.end for t in self.tokens):
            return []
        before = self.lines[line][:column]
        start = len(before)
        while start and (before[start - 1].isalnum() or before[start - 1] == '_'):
            start -= 1
        prefix = before[start:]
        member = before[:start].rstrip().endswith('.')
        if member:
            receiver = before[:start].rstrip()[:-1].rstrip()
            module = any(receiver.endswith(name) and
                         (len(receiver) == len(name) or not (receiver[-len(name)-1].isalnum() or receiver[-len(name)-1] == '_'))
                         for name in self.modules)
            names = aks.__all__ if module else sorted(_METHODS | {'T', 'shape', 'dtype'})
            rows = [api_documentation(n, member=not module) for n in names if n.startswith(prefix)]
        else:
            rows = [dict(api_documentation(original), label=alias) for alias, original in self.imports.items()
                    if alias.startswith(prefix) and api_documentation(original)]
            rows += [dict(label=f.name, detail=f.name + '(' + ast.unparse(f.args) + ')',
                          documentation=ast.get_docstring(f) or 'Source-backed AKS kernel.')
                     for f in self.functions if f.name.startswith(prefix)]
        return [dict(row, span=(line, start, line, column)) for row in rows if row]
