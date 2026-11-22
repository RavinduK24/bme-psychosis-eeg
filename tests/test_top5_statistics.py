import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from src.top5_statistics import MODELS, align_predictions, aucs, holm


def test_auc_with_ties_matches_sklearn():
    y = np.array([0,1,0,1,1,0])
    scores = np.array([[.2,.5],[.7,.5],[.2,.5],[.5,.5],[.7,.5],[.9,.5]])
    np.testing.assert_allclose(aucs(y,scores), [roc_auc_score(y,scores[:,i]) for i in range(2)])
    np.testing.assert_allclose(holm([.01,.04,.03]), [.03,.06,.06])


def test_alignment_reorders_and_rejects_label_mismatch():
    frame = pd.DataFrame({'participant_id':['b','a'], 'label':[0,1], 'score':[.2,.7]})
    frames = {name:frame.copy() for name in MODELS}
    frames[MODELS[1]] = frame.iloc[::-1]
    ids,aligned = align_predictions(frames)
    assert ids == ['a','b']
    assert aligned[1].score.tolist() == [.7,.2]
    frames[MODELS[1]] = frame.assign(label=[1,0])
    with pytest.raises(ValueError,match='labels differ'):
        align_predictions(frames)
