"""Reference executors retain lowering but do not own native scratch buffers."""
from aks.runtime import Compiler


class SyntheticCompiler(Compiler):
    """Do not opt a fake build method into exact-Compiler runtime policies."""
