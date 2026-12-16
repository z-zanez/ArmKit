"""Test-only activation of the rejected broad signed-layout policy."""
from unittest.mock import patch

from aks.layout_traversal import optimize_lowering
from signed_reduction_lowering import lower_signed_reductions
from aks.sve_reduction import SVEReductionLowerer


def lower(original):
    return lower_signed_reductions(original, optimize_lowering(original, original.lower_default))


def candidate():
    return patch.object(SVEReductionLowerer, 'lower', lower)
