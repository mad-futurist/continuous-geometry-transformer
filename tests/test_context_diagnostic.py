import importlib.util
from pathlib import Path

import numpy as np


def test_context_v1_1_preserves_endpoint_problem():
    from cgt.data import context_pair
    spec=importlib.util.spec_from_file_location("context_diagnostic",Path("scripts/context_diagnostic_v1_1.py"))
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    original=context_pair(8)
    corrected=module.corrected_pair(8)
    for a,b in zip(original,corrected):
        np.testing.assert_array_equal(a.target,b.target)
        # Chosen connection-end locations are unchanged, only the visible support grows.
        selected=np.asarray(a.meta["endpoint_permutation"])%2==1
        np.testing.assert_allclose(a.x[selected,:4],b.x[selected,:4],atol=1e-10)
        np.testing.assert_allclose(b.x[:,4],.8,atol=1e-10)
