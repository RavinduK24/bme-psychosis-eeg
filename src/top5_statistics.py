"""Post-analysis of saved original top-five external predictions; no fitting."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .top5_30s import TOP5_RUN_NAME

MODELS = ('tiny_30s_gru', 'gpc_regional_median_iqr', 'gpc_regional_median',
          'rbf_svm_regional_median_iqr', 'linear_svm_regional_median_iqr')


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def aucs(y, scores):
    y = np.asarray(y, dtype=int)
    n1, n0 = y.sum(), (1-y).sum()
    ranks = rankdata(scores, axis=0)
    return (ranks[y == 1].sum(axis=0) - n1*(n1+1)/2) / (n1*n0)


def align_predictions(frames):
    first = frames[MODELS[0]]
    ids = sorted(first.participant_id.astype(str))
    aligned = []
    for name in MODELS:
        frame = frames[name].copy()
        frame['participant_id'] = frame.participant_id.astype(str)
        if frame.participant_id.duplicated().any() or set(frame.participant_id) != set(ids):
            raise ValueError(f'{name}: duplicate or different external participants')
        frame = frame.set_index('participant_id').loc[ids]
        if not frame.label.isin([0, 1]).all() or not np.isfinite(frame.score).all():
            raise ValueError(f'{name}: invalid labels or scores')
        if aligned and not np.array_equal(frame.label, aligned[0].label):
            raise ValueError(f'{name}: participant labels differ')
        aligned.append(frame)
    if set(aligned[0].label) != {0,1}:
        raise ValueError('Both classes required')
    return ids, aligned


def run_external_statistics(config, paths, permutations=10000, bootstraps=5000):
    if min(permutations, bootstraps) < 100:
        raise ValueError('Use at least 100 resamples')
    directory = paths.results / 'top5_30s' / TOP5_RUN_NAME
    external = directory / 'external'
    ids, frames = align_predictions({name: pd.read_parquet(external / f'{name}_predictions.parquet') for name in MODELS})
    metrics = pd.read_csv(external / 'metrics.csv').set_index('model')
    y = frames[0].label.to_numpy(dtype=int)
    scores = np.column_stack([frame.score.to_numpy() for frame in frames])
    thresholds = np.array([metrics.loc[name, 'threshold'] for name in MODELS])
    decisions = scores >= thresholds
    for j, frame in enumerate(frames):
        if not np.array_equal(decisions[:, j], frame.prediction.to_numpy()):
            raise ValueError(f'{MODELS[j]}: stored predictions disagree with frozen threshold')
    observed = aucs(y, scores)
    if not np.allclose(observed, metrics.loc[list(MODELS), 'roc_auc'], atol=1e-9):
        raise ValueError('Recomputed AUC differs from stored metrics')
    output = external / 'statistics'
    output.mkdir(exist_ok=True)
    manifest = pd.read_parquet(paths.processed / 'manifest.parquet')
    ext = manifest.loc[manifest.role.eq('external')].copy()
    ext['participant_id'] = ext.participant_id.astype(str)
    if ext.participant_id.duplicated().any() or not set(ids).issubset(set(ext.participant_id)):
        raise ValueError('Prediction participants do not match external manifest')
    if set(ids) & set(manifest.loc[manifest.role.eq('development'), 'participant_id'].astype(str)):
        raise ValueError('Development/external participant overlap')
    if not np.array_equal(ext.set_index('participant_id').loc[ids, 'label'].to_numpy(), y):
        raise ValueError('Prediction labels differ from external manifest')
    cache = pd.read_parquet(paths.processed / 'window_diagnostic' / 'segments_30s_multitaper_external.parquet')
    counts = cache.groupby('participant_id').size()
    coverage = ext[['participant_id', 'label', 'qc_pass']].copy()
    coverage['segments_30s'] = coverage.participant_id.map(counts).fillna(0).astype(int)
    coverage['evaluated_all_five'] = coverage.participant_id.isin(ids)
    coverage['status'] = np.select(
        [coverage.evaluated_all_five, ~coverage.qc_pass.eq(True), coverage.segments_30s.eq(0)],
        ['evaluated', 'QC failed or not completed', 'no segment in 30-second cache'],
        default='has segments but absent from predictions: investigate')
    coverage.to_csv(output / 'participant_coverage.csv', index=False)
    print(f'Coverage: {len(ids)}/{len(ext)} external participants, identical across five models', flush=True)
    print(coverage.status.value_counts().to_string(), flush=True)

    seed = int(config['project']['seed'])
    rng = np.random.default_rng(seed)
    ranks = rankdata(scores, axis=0)
    n1, n0 = int(y.sum()), int((1-y).sum())
    exceed = np.zeros(len(MODELS), dtype=int)
    for b in range(permutations):
        shuffled = rng.permutation(y)
        null = (ranks[shuffled == 1].sum(axis=0)-n1*(n1+1)/2)/(n1*n0)
        exceed += null >= observed - 1e-12
    p = (exceed+1)/(permutations+1)
    tests = pd.DataFrame({'model': MODELS, 'auc': observed, 'p_one_sided': p,
                          'p_holm_five_models': holm(p), 'permutations': permutations})
    tests.to_csv(output / 'permutation_tests.csv', index=False)
    print('Frozen-score AUC permutation tests:', flush=True)
    print(tests.to_string(index=False), flush=True)

    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    ba = (decisions[pos].mean(axis=0) + (~decisions[neg]).mean(axis=0))/2
    auc_draws, ba_draws = np.empty((bootstraps,5)), np.empty((bootstraps,5))
    for b in range(bootstraps):
        a, z = rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)
        sample = np.concatenate([a,z])
        auc_draws[b] = aucs(y[sample], scores[sample])
        ba_draws[b] = (decisions[a].mean(axis=0) + (~decisions[z]).mean(axis=0))/2
        if (b+1) % 1000 == 0:
            print(f'Paired participant bootstrap {b+1}/{bootstraps}', flush=True)
    rows = []
    # 10 pairs x 2 outcomes; adjusted intervals use Bonferroni tail levels.
    for a,b in combinations(range(5),2):
        for metric, values, draws in [('roc_auc',observed,auc_draws), ('balanced_accuracy',ba,ba_draws)]:
            delta = draws[:,a]-draws[:,b]
            lo,hi = np.quantile(delta,[.025,.975])
            alo,ahi = np.quantile(delta,[.05/(2*20),1-.05/(2*20)])
            rows.append(dict(model_a=MODELS[a],model_b=MODELS[b],metric=metric,
                             difference_a_minus_b=values[a]-values[b],lower_95=lo,upper_95=hi,
                             lower_bonferroni_20=alo,upper_bonferroni_20=ahi))
    paired = pd.DataFrame(rows)
    paired.to_csv(output / 'paired_differences.csv', index=False)
    np.savez_compressed(output / 'bootstrap_draws.npz', models=np.array(MODELS), auc=auc_draws, balanced_accuracy=ba_draws)
    # Descriptive reliability of probability models; no external recalibration.
    calibration = []
    for j,name in enumerate(MODELS[:3]):
        prob = scores[:,j]
        if np.any((prob < 0) | (prob > 1)):
            raise ValueError(f'{name}: invalid probabilities')
        bins = np.minimum((prob*5).astype(int),4)
        for k in range(5):
            mask = bins == k
            calibration.append(dict(model=name,bin_lower=k/5,bin_upper=(k+1)/5,n=int(mask.sum()),
                                    mean_probability=float(prob[mask].mean()) if mask.any() else np.nan,
                                    observed_fraction=float(y[mask].mean()) if mask.any() else np.nan))
    pd.DataFrame(calibration).to_csv(output / 'calibration_bins.csv', index=False)
    (output / 'methodology.json').write_text(json.dumps({
        'seed':seed,'permutations':permutations,'bootstrap_resamples':bootstraps,
        'n_participants':len(ids),'n_cases':n1,'n_controls':n0,
        'permutation':'One-sided AUC, fixed predictions, participant labels exchangeable; shared permutations; Holm across five models',
        'bootstrap':'Shared class-stratified participant samples; fixed thresholds; conditional on fitted models',
        'paired_intervals':'Percentile 95% and approximate Bonferroni intervals across 20 comparisons; extreme quantiles have Monte Carlo uncertainty',
        'calibration':'Five equal-width probability bins for GRU/GPC; no recalibration; SVM margins excluded',
        'scope':'Original five models only. No model fitting or feature-attribution stability bootstrap.'
    },indent=2),encoding='utf-8')
    print(f'Saved external statistical checks: {output}', flush=True)
    return paired
