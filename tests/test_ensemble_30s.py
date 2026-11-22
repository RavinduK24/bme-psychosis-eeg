import numpy as np
import pytest
from src.ensemble_30s import average_probabilities, fit_meta_model, stack_scores


def test_equal_weight_probability_average():
    np.testing.assert_allclose(average_probabilities([.1,.8],[.5,.6]),[.3,.7])
    np.testing.assert_allclose(average_probabilities([0,1],[0,1]),[0,1])


@pytest.mark.parametrize('a,b', [([.2],[.2,.3]), ([float('nan')],[.5]), ([-.1],[.5]),([1.2],[.5])])
def test_reject_invalid_ensemble_inputs(a,b):
    with pytest.raises(ValueError):
        average_probabilities(a,b)


def test_meta_model_uses_only_two_oof_probabilities_and_returns_oof_threshold():
    rng = np.random.default_rng(7)
    y = np.tile([0,1],20)
    inner = {'gpc':np.clip(.25+.5*y+rng.normal(0,.15,len(y)),0,1),
             'gru':np.clip(.3+.4*y+rng.normal(0,.18,len(y)),0,1)}
    model,threshold,oof = fit_meta_model(inner,y,np.array(['a']*len(y)),2,2026)
    assert 0 <= threshold <= 1
    assert oof.shape == y.shape
    assert model.n_features_in_ == 2
    scores = stack_scores({'gpc':inner['gpc'],'gru':inner['gru']},model)
    assert set(scores) == {'gpc','gru','equal_ensemble','stack'}
    assert np.all((scores['stack'] >= 0) & (scores['stack'] <= 1))
