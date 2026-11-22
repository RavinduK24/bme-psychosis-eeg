import numpy as np
from sklearn.base import clone

from src.refine_30s import representations, subject_table, RepresentationSelector, gru_candidates
from src.refine_30s import registry
from src.config import load_config


def test_pool_before_subject_statistics_and_preserve_order():
    x = np.arange(3*6*4, dtype=float).reshape(3, 6, 4)
    reps = representations([x, x+100])
    np.testing.assert_allclose(reps[3][0][:, 0], x[:, [0, 1]].mean(axis=1))
    np.testing.assert_allclose(reps[1][0][:, 0], x.mean(axis=1))
    table = subject_table(reps)
    for n in (1, 3, 6):
        for iqr in (False, True):
            selector = clone(RepresentationSelector(n, iqr)).fit(table.iloc[:1])
            values = selector.transform(table)
            assert values.shape == (2, n*4*(2 if iqr else 1))
            assert all(c.startswith(f'r{n}__') for c in values)


def test_bounded_search_is_deterministic_and_covers_settings():
    candidates = gru_candidates()
    assert candidates == gru_candidates()
    assert len(candidates) == 12
    for key, expected in {'regions': {1,3,6}, 'hidden': {4,8,16},
                          'learning_rate': {.0003,.001}, 'dropout': {.25,.5},
                          'weight_decay': {.01,.1}}.items():
        assert {c[key] for c in candidates} == expected


def test_classical_pipelines_fit_synthetic_data():
    rng = np.random.default_rng(9)
    table = subject_table(representations([rng.normal(size=(3,6,4)) for _ in range(12)]))
    for spec in registry(load_config()).values():
        model = clone(spec.estimator)
        model.set_params(**{k: v[0] for k,v in spec.parameter_grid.items()})
        model.fit(table, np.tile([0,1],6))
        assert model.predict(table.iloc[:2]).shape == (2,)
