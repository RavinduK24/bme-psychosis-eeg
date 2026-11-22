import numpy as np
import pandas as pd

from src.top5_explain import _base_importance, _stability


def test_base_importance_combines_median_and_iqr():
    table = pd.DataFrame({
        "feature": ["frontal__alpha__median", "frontal__alpha__iqr", "central__theta__median"],
        "importance": [2.0, 1.0, 1.0],
        "normalized_importance": [0.5, 0.25, 0.25],
    })
    base = _base_importance(table).set_index("base_feature")
    assert base.loc["frontal__alpha", "importance"] == 3.0
    assert base.loc["frontal__alpha", "normalized_importance"] == 0.75


def test_stability_identical_profiles_are_perfect():
    table = pd.DataFrame({
        "base_feature": [f"r__b{i}" for i in range(6)],
        "normalized_importance": np.arange(1, 7) / 21,
    })
    result = _stability("model", table, table, top_k=3)
    assert np.isclose(result["spearman_rho"], 1.0)
    assert result["top_k_overlap"] == 3
    assert np.isclose(result["top_k_jaccard"], 1.0)
