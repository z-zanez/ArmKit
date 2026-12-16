"""The preceding graph placement, without changing lower-level allocation."""
from unittest.mock import patch

from aks.graph_storage import reuse_graph_storage


def previous():
    return patch('aks.graph_storage.reuse_graph_storage',
                 side_effect=lambda *args, **kw: reuse_graph_storage(*args, **dict(kw, compact_storage=False)))
