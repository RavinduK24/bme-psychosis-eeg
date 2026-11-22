"""Bounded, development-only nested refinement of the five 30-second models."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from .config import config_hash
from .evaluation import (nested_cv_evaluate, fit_locked_model, repeated_subject_splits,
                         classification_metrics, select_threshold)
from .models import build_model_registry
from .neural import SequenceScaler, fit_network, predict, tune, _save_lock
from .tiny_30s import regional_sequences, BANDS
from .top5_30s import _save_result


# Equal weighting of the six existing regional averages; not channel-weighted scalp power.
GROUPS = {1: ((0, 1, 2, 3, 4, 5),),
          3: ((0, 1), (2, 3), (4, 5)),
          6: ((0,), (1,), (2,), (3,), (4,), (5,))}


def representations(sequences):
    return {n: [np.stack([x[:, group, :].mean(axis=1) for group in groups], axis=1)
                for x in sequences] for n, groups in GROUPS.items()}


def subject_table(reps):
    columns = {}
    for n, sequences in reps.items():
        for stat in ('median', 'iqr'):
            values = np.stack([np.median(x, axis=0) if stat == 'median' else
                               np.quantile(x, .75, axis=0) - np.quantile(x, .25, axis=0)
                               for x in sequences]).reshape(len(sequences), -1)
            for i in range(values.shape[1]):
                columns[f'r{n}__{stat}__{i}'] = values[:, i]
    return pd.DataFrame(columns)


class RepresentationSelector(TransformerMixin, BaseEstimator):
    def __init__(self, regions=1, include_iqr=True):
        self.regions = regions
        self.include_iqr = include_iqr

    def fit(self, X, y=None):
        self.columns_ = [c for c in X.columns if c.startswith(f'r{self.regions}__')
                         and (self.include_iqr or '__median__' in c)]
        if not self.columns_:
            raise ValueError('No representation columns')
        return self

    def transform(self, X):
        return X[self.columns_]


def registry(config):
    base = build_model_registry(config, include_xgboost=False)
    result = {}
    for name, original, iqr in (
        ('gpc_median', 'gaussian_process', False),
        ('gpc_median_iqr', 'gaussian_process', True),
        ('rbf_svm', 'rbf_svm', True), ('linear_svm', 'linear_svm', True),
        ('logistic_reference', 'logistic_regression', False), ('dummy', 'dummy', False),
    ):
        spec = base[original]
        estimator = Pipeline([('representation', RepresentationSelector(include_iqr=iqr)),
                              *spec.estimator.steps])
        grid = {'representation__regions': [1, 3, 6]}
        if original == 'gaussian_process':
            grid.update({'model__kernel__k2__length_scale': [1., 4., 16.],
                         'model__kernel__k1__constant_value': [.1, 1.]})
        elif original == 'rbf_svm':
            grid.update({'model__C': [.01, .1, 1., 10.],
                         'model__gamma': [.01, .1, 'scale']})
        elif original != 'dummy':
            grid['model__C'] = [.001, .01, .1, 1.]
        else:
            grid = {'representation__regions': [1]}
            estimator.set_params(model__strategy='prior')
        result[name] = replace(spec, name=name, estimator=estimator, parameter_grid=grid)
    return result


def gru_candidates():
    # Fixed random subset of the full grid limits runtime without using either cohort's outcomes.
    space = list(product((1, 3, 6), (4, 8, 16), (.0003, .001), (.01, .1), (.25, .5)))
    indices = np.random.default_rng(2026).choice(len(space), size=12, replace=False)
    return [dict(zip(('regions', 'hidden', 'learning_rate', 'weight_decay', 'dropout'), space[i]))
            for i in indices]


def select_gru(reps, y, meta, config, seed, candidates):
    best = None
    for number, candidate in enumerate(candidates, 1):
        cfg = copy.deepcopy(config)
        settings = {**cfg['tiny_30s'], **candidate, 'hidden_sizes': [candidate['hidden']],
                    'max_epochs': 20, 'patience': 5}
        cfg['neural'] = settings
        n = candidate['regions']
        chosen, _ = tune('gru', reps[n], y, meta, np.eye(n), cfg, seed)
        print(f"  GRU candidate {number}/{len(candidates)} | inner AUC={chosen['auc']:.3f} | {candidate}", flush=True)
        current = {**chosen, 'settings': settings, 'regions': n}
        if best is None or (current['auc'], -n, -current['hidden']) > (best['auc'], -best['regions'], -best['hidden']):
            best = current
    return best


def run_refinement(config, paths, repeats=1):
    if repeats < 1:
        raise ValueError('repeats must be positive')
    cfg = copy.deepcopy(config)
    cfg['validation'].update(outer_folds=4, outer_repeats=repeats, inner_folds=2, n_jobs=2,
                             bootstrap_resamples=500)
    directory = paths.results / 'refine_30s' / f'bounded_v1_r{repeats}'
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {'config_hash': config_hash(cfg), 'groups': GROUPS, 'gru_candidates': gru_candidates(),
                'classical_grids': {name: spec.parameter_grid for name, spec in registry(cfg).items()},
                'outer_folds': 4, 'repeats': repeats, 'inner_folds': 2,
                'scope': 'Cohort 1 only; spatial representation selected inside inner CV',
                'gru_max_epochs': 20, 'gru_final_seeds': 2,
                'region_weighting': 'equal regional means; three groups: frontocentral, temporal, posterior'}
    protocol_file = directory / 'protocol.json'
    encoded = json.dumps(protocol, indent=2)
    if protocol_file.exists() and protocol_file.read_text() != encoded:
        raise ValueError('Existing refinement protocol differs; preserve it and use a new output root')
    protocol_file.write_text(encoded, encoding='utf-8')
    if (directory / 'summary.csv').exists():
        return pd.read_csv(directory / 'summary.csv')
    manifest = pd.read_parquet(paths.processed / 'manifest.parquet')
    manifest = manifest.loc[manifest.role.eq('development')].copy()
    table = pd.read_parquet(paths.processed / 'window_diagnostic' / 'segments_30s_multitaper.parquet')
    if not set(table.participant_id).issubset(set(manifest.participant_id)):
        raise ValueError('Development cache contains non-development participants')
    sequences, meta, _ = regional_sequences(table, manifest)
    if meta.participant_id.duplicated().any():
        raise ValueError('Duplicate participants')
    reps = representations(sequences)
    X, y = subject_table(reps), meta.label.to_numpy(dtype=int)
    seed = int(cfg['project']['seed'])
    locks = directory / 'locks'
    locks.mkdir(exist_ok=True)
    summaries = []
    for name, spec in registry(cfg).items():
        completed = directory / f'{name}_summary.csv'
        if not completed.exists():
            result = nested_cv_evaluate(X, pd.Series(y), meta, {name: spec}, cfg, retain_fitted_folds=False)
            # Lock before writing completion so interrupted refits resume correctly.
            fit_locked_model(name, spec, X, pd.Series(y), meta, cfg, locks / f'{name}.joblib',
                             threshold=float(result.summary.iloc[0].threshold))
            _save_result(result, directory, name, cfg)
        summaries.append(pd.read_csv(completed))
    predictions, rows = [], []
    for repeat, fold, train, valid in repeated_subject_splits(y, meta.acquisition, 4, repeats, seed):
        fold_file = directory / f'gru_r{repeat}_f{fold}.parquet'
        metric_file = directory / f'gru_r{repeat}_f{fold}.json'
        if fold_file.exists() and metric_file.exists():
            predictions.extend(pd.read_parquet(fold_file).to_dict('records'))
            rows.append(json.loads(metric_file.read_text()))
            continue
        print(f'GRU: repeat {repeat+1}/{repeats}, fold {fold+1}/4', flush=True)
        train_reps = {n: [xs[i] for i in train] for n, xs in reps.items()}
        best = select_gru(train_reps, y[train], meta.iloc[train], cfg, seed+repeat*100+fold, gru_candidates())
        n, settings = best['regions'], best['settings']
        scaler = SequenceScaler().fit(train_reps[n])
        model, _, _ = fit_network('gru', scaler.transform(train_reps[n]), y[train], np.eye(n),
                                  settings, best['hidden'], seed+repeat*100+fold, epochs=best['epochs'])
        scores = predict(model, scaler.transform([reps[n][i] for i in valid]), settings)
        threshold = select_threshold(y[train], best['scores'])
        metrics = classification_metrics(y[valid], scores, threshold)
        row = dict(model='tiny_gru', repeat=repeat, fold=fold, regions=n, hidden=best['hidden'],
                   epochs=best['epochs'], learning_rate=settings['learning_rate'],
                   dropout=settings['dropout'], weight_decay=settings['weight_decay'], **metrics)
        part = [dict(model='tiny_gru', participant_id=meta.iloc[i].participant_id, label=int(y[i]),
                     score=float(s), fold_threshold=threshold, repeat=repeat, fold=fold) for i,s in zip(valid,scores)]
        pd.DataFrame(part).to_parquet(fold_file, index=False)
        metric_file.write_text(json.dumps(row, indent=2), encoding='utf-8')
        predictions.extend(part)
        rows.append(row)
        print(f'GRU completed repeat {repeat+1}, fold {fold+1} | '+ ' | '.join(
            f'{k}={metrics[k]:.3f}' for k in ('accuracy','roc_auc','balanced_accuracy','sensitivity','specificity','precision','f1')), flush=True)
    pred = pd.DataFrame(predictions)
    pd.DataFrame(rows).to_csv(directory / 'gru_fold_metrics.csv', index=False)
    aggregate = pred.assign(vote=pred.score >= pred.fold_threshold).groupby(['participant_id','label'], as_index=False).agg(score=('score','mean'),vote=('vote','mean'))
    threshold = select_threshold(aggregate.label, aggregate.score)
    metrics = classification_metrics(aggregate.label, aggregate.score, threshold)
    decisions = classification_metrics(aggregate.label, aggregate.vote, .5)
    for key in ('accuracy','balanced_accuracy','sensitivity','specificity','precision','f1','tn','fp','fn','tp'):
        metrics[key] = decisions[key]
    print('Selecting final GRU settings using full-development inner CV', flush=True)
    best = select_gru(reps, y, meta, cfg, seed, gru_candidates())
    n, settings = best['regions'], best['settings']
    scaler = SequenceScaler().fit(reps[n])
    # Two locks permit a later seed sensitivity analysis; primary lock uses the CV seed.
    for offset in (0, 1000):
        model, _, _ = fit_network('gru', scaler.transform(reps[n]), y, np.eye(n), settings,
                                  best['hidden'], seed+offset, epochs=best['epochs'])
        _save_lock(locks / f'tiny_gru_seed{seed+offset}.pt', model, scaler,
                   {'regions': n, 'bands': list(BANDS), 'groups': GROUPS[n]},
                   {'hidden': best['hidden'], 'epochs': best['epochs'], 'settings': settings,
                    'threshold': threshold, 'train_ids': meta.participant_id.tolist(),
                    'config_hash': config_hash(cfg), 'architecture': 'gru'})
    pred.to_parquet(directory / 'gru_oof_predictions.parquet', index=False)
    summaries.append(pd.DataFrame([dict(model='tiny_gru', **metrics, decision_source='outer_fold_threshold_votes')]))
    summary = pd.concat(summaries, ignore_index=True).sort_values('roc_auc', ascending=False)
    summary.to_csv(directory / 'summary.csv', index=False)
    return summary
