import numpy as np
import torch

from src.advanced_features import (_compact_spectrum, _band_covariances,
                                   log_euclidean_mean, TangentSpaceTransformer)
from src.neural import EEGNetwork


def test_compact_spectrum_has_seventeen_finite_features():
    rng=np.random.default_rng(4)
    regional=rng.normal(size=(6,7500))
    features=_compact_spectrum(regional)
    assert len(features)==17
    assert np.isfinite(list(features.values())).all()
    assert sum(name.endswith('__log_relative') for name in features)==12


def test_covariance_and_fold_local_tangent_shapes():
    rng=np.random.default_rng(6)
    participants=[]
    for _ in range(8):
        segments=[_band_covariances(rng.normal(size=(6,7500))) for _ in range(2)]
        participants.append(np.stack([log_euclidean_mean(np.stack(segments)[:,b]) for b in range(4)]))
    matrices=np.asarray(participants)
    transformed=TangentSpaceTransformer().fit_transform(matrices.reshape(8,-1))
    assert transformed.shape==(8,84)
    assert np.isfinite(transformed).all()


def test_deepset_is_permutation_invariant_in_eval_mode():
    torch.manual_seed(2)
    model=EEGNetwork('deepset',6,4,8,.5,np.eye(6,dtype=np.float32)).eval()
    x=torch.randn(2,7,6,4); lengths=torch.tensor([7,7])
    with torch.no_grad():
        original=model(x,lengths)
        permuted=model(x[:,torch.tensor([3,0,6,2,5,1,4])],lengths)
    torch.testing.assert_close(original,permuted)
