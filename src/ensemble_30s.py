"""Exploratory equal-weight GRU/GPC ensemble with nested participant evaluation."""
import copy
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import config_hash
from .evaluation import (_inner_splitter, _oof_scores, repeated_subject_splits,
                         classification_metrics, select_threshold, stratified_bootstrap_metrics)
from .models import build_model_registry
from .neural import EEGNetwork, SequenceScaler, tune, fit_network, predict, _save_lock
from .tiny_30s import regional_sequences, regional_adjacency
from .top5_30s import robust_subject_features, _save_result

NAMES = ('gpc', 'gru', 'ensemble')


def average_probabilities(gpc, gru):
    a, b = np.asarray(gpc), np.asarray(gru)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError('Probability vectors must have identical one-dimensional shape')
    if not np.isfinite([a,b]).all() or np.any(a < 0) or np.any(a > 1) or np.any(b < 0) or np.any(b > 1):
        raise ValueError('Ensemble requires finite probabilities in [0,1]')
    return (a+b)/2


def fit_components(X, sequences, meta, config, seed):
    y = meta.label.to_numpy(dtype=int)
    spec = build_model_registry(config, include_xgboost=False)['gaussian_process']
    splits = _inner_splitter(y, meta.acquisition.to_numpy(), int(config['validation']['inner_folds']), seed)
    search = GridSearchCV(spec.estimator, spec.parameter_grid, scoring='roc_auc', cv=splits,
                          n_jobs=int(config['validation'].get('n_jobs',2)), error_score='raise').fit(X,y)
    gp_oof = _oof_scores(search.best_estimator_, X.reset_index(drop=True), y, splits)
    neural_config = copy.deepcopy(config)
    neural_config['neural'] = copy.deepcopy(config['tiny_30s'])
    settings = neural_config['neural']
    adjacency = regional_adjacency()
    best, _ = tune('gru', sequences, y, meta, adjacency, neural_config, seed)
    scaler = SequenceScaler().fit(sequences)
    model, _, _ = fit_network('gru', scaler.transform(sequences), y, adjacency, settings,
                              best['hidden'], seed, epochs=best['epochs'])
    inner = dict(gpc=gp_oof, gru=best['scores'], ensemble=average_probabilities(gp_oof,best['scores']))
    thresholds = {name:select_threshold(y,values) for name,values in inner.items()}
    selected = {'gpc_params':search.best_params_, 'gru_hidden':best['hidden'], 'gru_epochs':best['epochs']}
    return search.best_estimator_, model, scaler, thresholds, selected, inner


def score_components(gpc, gru, scaler, X, sequences, settings):
    a = gpc.predict_proba(X)[:,1]
    b = predict(gru, scaler.transform(sequences), settings)
    return dict(gpc=a, gru=b, ensemble=average_probabilities(a,b))


def run_ensemble(config, paths, repeats=1, external=False):
    if repeats < 1:
        raise ValueError('repeats must be positive')
    cfg = copy.deepcopy(config)
    cfg['validation'].update(outer_folds=4, outer_repeats=repeats)
    directory = paths.results / 'ensemble_30s' / f'gru_gpc_equal_v1_r{repeats}'
    if external:
        return evaluate_ensemble(cfg, paths, directory)
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {'config_hash':config_hash(cfg), 'weights':{'gpc':.5,'gru':.5},
                'scope':'Exploratory follow-up; all fitting and threshold selection use Cohort 1',
                'inner_folds':cfg['validation']['inner_folds'], 'outer_folds':4,'outer_repeats':repeats}
    protocol_file = directory / 'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError('Existing ensemble protocol differs; use a different output root')
    protocol_file.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if (directory / 'complete.json').exists():
        return pd.read_csv(directory / 'comparison_summary.csv')
    manifest = pd.read_parquet(paths.processed / 'manifest.parquet')
    manifest = manifest.loc[manifest.role.eq('development')].copy()
    segments = pd.read_parquet(paths.processed / 'window_diagnostic' / 'segments_30s_multitaper.parquet')
    if not set(segments.participant_id).issubset(set(manifest.participant_id)):
        raise ValueError('Non-development participants in development cache')
    sequences, meta, _ = regional_sequences(segments,manifest)
    if meta.participant_id.duplicated().any():
        raise ValueError('Duplicate development IDs')
    X = robust_subject_features(sequences,meta).drop(columns='participant_id')
    y = meta.label.to_numpy(dtype=int)
    seed = int(cfg['project']['seed'])
    predictions, rows = [], []
    for repeat,fold,train,valid in repeated_subject_splits(y,meta.acquisition,4,repeats,seed):
        prefix = directory / f'r{repeat}_f{fold}'
        if prefix.with_suffix('.parquet').exists() and prefix.with_suffix('.json').exists():
            predictions.extend(pd.read_parquet(prefix.with_suffix('.parquet')).to_dict('records'))
            rows.extend(json.loads(prefix.with_suffix('.json').read_text()))
            continue
        print(f'Ensemble: repeat {repeat+1}/{repeats}, fold {fold+1}/4; tuning components',flush=True)
        gp,gru,scaler,thresholds,chosen,_ = fit_components(X.iloc[train], [sequences[i] for i in train],
            meta.iloc[train].reset_index(drop=True),cfg,seed+repeat*100+fold)
        scores = score_components(gp,gru,scaler,X.iloc[valid],[sequences[i] for i in valid],cfg['tiny_30s'])
        part, fold_rows = [], []
        for name in NAMES:
            metrics = classification_metrics(y[valid],scores[name],thresholds[name])
            fold_rows.append(dict(model=name,repeat=repeat,fold=fold,best_params=json.dumps(chosen),**metrics))
            part.extend(dict(model=name,participant_id=meta.iloc[i].participant_id,label=int(y[i]),
                             score=float(s),fold_threshold=thresholds[name],repeat=repeat,fold=fold)
                        for i,s in zip(valid,scores[name]))
            print(f'{name}: repeat {repeat+1}, fold {fold+1} | '+ ' | '.join(
                f'{k}={metrics[k]:.3f}' for k in ('accuracy','roc_auc','balanced_accuracy','sensitivity','specificity','precision','f1')),flush=True)
        pd.DataFrame(part).to_parquet(prefix.with_suffix('.parquet'),index=False)
        prefix.with_suffix('.json').write_text(json.dumps(fold_rows,indent=2),encoding='utf-8')
        predictions.extend(part)
        rows.extend(fold_rows)
    frame, folds = pd.DataFrame(predictions), pd.DataFrame(rows)
    summary = []
    for name, group in frame.groupby('model'):
        agg = group.assign(vote=group.score >= group.fold_threshold).groupby(['participant_id','label'],as_index=False).agg(score=('score','mean'),vote=('vote','mean'))
        threshold = select_threshold(agg.label,agg.score)
        metrics = classification_metrics(agg.label,agg.score,threshold)
        decisions = classification_metrics(agg.label,agg.vote,.5)
        for k in ('accuracy','balanced_accuracy','sensitivity','specificity','precision','f1','tn','fp','fn','tp'):
            metrics[k] = decisions[k]
        subset = folds.loc[folds.model.eq(name)]
        summary.append(dict(model=name,**metrics,mean_fold_auc=subset.roc_auc.mean(),
                            sd_fold_auc=subset.roc_auc.std(),decision_source='outer_fold_threshold_votes'))
    summary = pd.DataFrame(summary)
    _save_result(SimpleNamespace(predictions=frame,fold_metrics=folds,summary=summary),directory,'comparison',cfg)
    print('Refitting final components using all Cohort 1 participants',flush=True)
    gp,gru,scaler,_,chosen,_ = fit_components(X,sequences,meta,cfg,seed)
    thresholds = summary.set_index('model').threshold.to_dict()
    lock = dict(estimator=gp,thresholds=thresholds,train_ids=meta.participant_id.tolist(),
                feature_columns=X.columns.tolist(),config_hash=config_hash(cfg),chosen=chosen)
    joblib.dump(lock,directory / 'gpc.joblib')
    _save_lock(directory / 'gru.pt',gru,scaler,{}, {'hidden':chosen['gru_hidden']})
    (directory / 'complete.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return summary


def evaluate_ensemble(config,paths,directory):
    if not (directory / 'complete.json').exists():
        raise RuntimeError('Complete ensemble Cohort 1 training first')
    lock = joblib.load(directory / 'gpc.joblib')
    if lock['config_hash'] != config_hash(config):
        raise ValueError('Ensemble lock/config mismatch')
    output = directory / 'external'
    if (output / 'metrics.csv').exists():
        return pd.read_csv(output / 'metrics.csv')
    manifest = pd.read_parquet(paths.processed / 'manifest.parquet')
    manifest = manifest.loc[manifest.role.eq('external')].copy()
    segments = pd.read_parquet(paths.processed / 'window_diagnostic' / 'segments_30s_multitaper_external.parquet')
    if not set(segments.participant_id).issubset(set(manifest.participant_id)):
        raise ValueError('External cache includes unexpected participants')
    sequences,meta,_ = regional_sequences(segments,manifest)
    if meta.participant_id.duplicated().any() or set(meta.participant_id) & set(lock['train_ids']):
        raise ValueError('Duplicate or overlapping participants')
    X = robust_subject_features(sequences,meta).drop(columns='participant_id')
    if X.columns.tolist() != lock['feature_columns']:
        raise ValueError('Feature schema mismatch')
    neural = torch.load(directory / 'gru.pt',map_location='cpu',weights_only=True)
    gru = EEGNetwork('gru',6,4,neural['hidden'],config['tiny_30s']['dropout'],neural['state_dict']['adjacency'])
    gru.load_state_dict(neural['state_dict'])
    scaler = SequenceScaler()
    scaler.mean,scaler.scale = neural['mean'].numpy(),neural['scale'].numpy()
    scores = score_components(lock['estimator'],gru,scaler,X,sequences,config['tiny_30s'])
    output.mkdir(exist_ok=True)
    rows = []
    for name in NAMES:
        threshold = lock['thresholds'][name]
        rows.append(dict(model=name,**classification_metrics(meta.label,scores[name],threshold)))
        pd.DataFrame(dict(participant_id=meta.participant_id,label=meta.label,score=scores[name],
                          prediction=(scores[name]>=threshold).astype(int))).to_parquet(output / f'{name}_predictions.parquet',index=False)
        draws = stratified_bootstrap_metrics(meta.label,scores[name],threshold,
                    int(config['validation']['bootstrap_resamples']),int(config['project']['seed']))
        draws.drop(columns='bootstrap_draw').quantile([.025,.975]).T.to_csv(output / f'{name}_intervals.csv')
    result = pd.DataFrame(rows)
    result.to_csv(output / 'metrics.csv',index=False)
    return result


STACK_NAMES = ('gpc', 'gru', 'equal_ensemble', 'stack')


def fit_meta_model(inner, y, acquisition, folds, seed):
    """Fit ridge logistic stacking on base OOF probabilities only."""
    features = pd.DataFrame({'gpc_probability':inner['gpc'], 'gru_probability':inner['gru']})
    y = np.asarray(y, dtype=int)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError('Non-finite base OOF probabilities')
    meta = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=.1, penalty='l2', class_weight='balanced', max_iter=5000,
                           random_state=seed),
    )
    splits = _inner_splitter(y, np.asarray(acquisition), int(folds), seed + 7000)
    meta_oof = _oof_scores(meta, features, y, splits)
    threshold = select_threshold(y, meta_oof)
    meta.fit(features, y)
    return meta, threshold, meta_oof


def stack_scores(component_scores, meta):
    result = {'gpc':component_scores['gpc'], 'gru':component_scores['gru']}
    result['equal_ensemble'] = average_probabilities(result['gpc'], result['gru'])
    features = pd.DataFrame({'gpc_probability':result['gpc'], 'gru_probability':result['gru']})
    result['stack'] = meta.predict_proba(features)[:,1]
    return result


def _development_inputs(paths):
    manifest = pd.read_parquet(paths.processed / 'manifest.parquet')
    development = manifest.loc[manifest.role.eq('development')].copy()
    segments = pd.read_parquet(paths.processed / 'window_diagnostic' / 'segments_30s_multitaper.parquet')
    if not set(segments.participant_id).issubset(set(development.participant_id)):
        raise ValueError('Non-development participants in development cache')
    sequences, meta, _ = regional_sequences(segments, development)
    if meta.participant_id.duplicated().any():
        raise ValueError('Duplicate development IDs')
    X = robust_subject_features(sequences,meta).drop(columns='participant_id')
    return X, sequences, meta


def run_stacking(config, paths, repeats=1, external=False):
    """Nested participant-level ridge stack of the original GRU and GPC."""
    if repeats < 1:
        raise ValueError('repeats must be positive')
    cfg = copy.deepcopy(config)
    cfg['validation'].update(outer_folds=4, outer_repeats=repeats)
    directory = paths.results / 'stacking_30s' / f'gru_gpc_ridge_v1_r{repeats}'
    if external:
        return evaluate_stacking(cfg, paths, directory)
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {
        'config_hash':config_hash(cfg), 'base_models':['regional_median_iqr_gpc','tiny_30s_gru'],
        'meta_model':'StandardScaler + L2 logistic regression, fixed C=0.1, class_weight=balanced',
        'meta_inputs':['gpc_probability','gru_probability'], 'passthrough':False,
        'scope':'Exploratory follow-up; every fitted parameter and threshold uses Cohort 1 only',
        'inner_folds':int(cfg['validation']['inner_folds']), 'outer_folds':4,
        'outer_repeats':repeats, 'comparison':'components, fixed 50/50 average, ridge stack',
    }
    protocol_file = directory / 'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError('Existing stacking protocol differs; use a different output root')
    protocol_file.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if (directory / 'complete.json').exists():
        return pd.read_csv(directory / 'comparison_summary.csv')
    X, sequences, meta = _development_inputs(paths)
    y = meta.label.to_numpy(dtype=int)
    seed = int(cfg['project']['seed'])
    predictions, rows = [], []
    splits = repeated_subject_splits(y,meta.acquisition,4,repeats,seed)
    for repeat,fold,train,valid in splits:
        prefix = directory / f'r{repeat}_f{fold}'
        if prefix.with_suffix('.parquet').exists() and prefix.with_suffix('.json').exists():
            predictions.extend(pd.read_parquet(prefix.with_suffix('.parquet')).to_dict('records'))
            rows.extend(json.loads(prefix.with_suffix('.json').read_text()))
            continue
        print(f'Stacking: repeat {repeat+1}/{repeats}, fold {fold+1}/4; cross-fitting base models',flush=True)
        train_meta = meta.iloc[train].reset_index(drop=True)
        gp,gru,scaler,base_thresholds,chosen,inner = fit_components(
            X.iloc[train], [sequences[i] for i in train], train_meta, cfg, seed+repeat*100+fold)
        stacker,stack_threshold,_ = fit_meta_model(
            inner,y[train],train_meta.acquisition,int(cfg['validation']['inner_folds']),seed+repeat*100+fold)
        component = score_components(gp,gru,scaler,X.iloc[valid],
                                     [sequences[i] for i in valid],cfg['tiny_30s'])
        scores = stack_scores(component,stacker)
        thresholds = {**base_thresholds, 'equal_ensemble':base_thresholds['ensemble'],
                      'stack':stack_threshold}
        part, fold_rows = [], []
        meta_coef = stacker.named_steps['logisticregression'].coef_.reshape(-1).tolist()
        details = {**chosen, 'meta_C':.1, 'meta_coefficients_standardized':meta_coef}
        for name in STACK_NAMES:
            metrics = classification_metrics(y[valid],scores[name],thresholds[name])
            fold_rows.append(dict(model=name,repeat=repeat,fold=fold,
                                  best_params=json.dumps(details,sort_keys=True),**metrics))
            part.extend(dict(model=name,participant_id=meta.iloc[i].participant_id,label=int(y[i]),
                             score=float(s),fold_threshold=thresholds[name],repeat=repeat,fold=fold)
                        for i,s in zip(valid,scores[name]))
            print(f'{name}: repeat {repeat+1}, fold {fold+1} | '+ ' | '.join(
                f'{key}={metrics[key]:.3f}' for key in
                ('accuracy','roc_auc','balanced_accuracy','sensitivity','specificity','precision','f1')),flush=True)
        pd.DataFrame(part).to_parquet(prefix.with_suffix('.parquet'),index=False)
        prefix.with_suffix('.json').write_text(json.dumps(fold_rows,indent=2),encoding='utf-8')
        predictions.extend(part)
        rows.extend(fold_rows)
    frame,fold_table = pd.DataFrame(predictions),pd.DataFrame(rows)
    summary = []
    for name,group in frame.groupby('model'):
        aggregate = group.assign(vote=group.score >= group.fold_threshold).groupby(
            ['participant_id','label'],as_index=False).agg(score=('score','mean'),vote=('vote','mean'))
        display_threshold = select_threshold(aggregate.label,aggregate.score)
        metrics = classification_metrics(aggregate.label,aggregate.score,display_threshold)
        heldout = classification_metrics(aggregate.label,aggregate.vote,.5)
        for key in ('accuracy','balanced_accuracy','sensitivity','specificity','precision','f1','tn','fp','fn','tp'):
            metrics[key] = heldout[key]
        subset = fold_table.loc[fold_table.model.eq(name)]
        summary.append(dict(model=name,**metrics,mean_fold_auc=subset.roc_auc.mean(),
                            sd_fold_auc=subset.roc_auc.std(),decision_source='outer_fold_threshold_votes'))
    summary = pd.DataFrame(summary).sort_values(['roc_auc','balanced_accuracy'],ascending=False)
    _save_result(SimpleNamespace(predictions=frame,fold_metrics=fold_table,summary=summary),
                 directory,'comparison',cfg)
    print('Fitting final cross-fitted stack using all Cohort 1 participants',flush=True)
    gp,gru,scaler,base_thresholds,chosen,inner = fit_components(X,sequences,meta,cfg,seed)
    stacker,stack_threshold,meta_oof = fit_meta_model(
        inner,y,meta.acquisition,int(cfg['validation']['inner_folds']),seed)
    thresholds = {**base_thresholds,'equal_ensemble':base_thresholds['ensemble'],'stack':stack_threshold}
    lock = dict(estimator=gp,meta_estimator=stacker,thresholds=thresholds,
                train_ids=meta.participant_id.tolist(),feature_columns=X.columns.tolist(),
                config_hash=config_hash(cfg),chosen=chosen,meta_oof_auc=float(
                    classification_metrics(y,meta_oof,stack_threshold)['roc_auc']))
    joblib.dump(lock,directory / 'stack.joblib')
    _save_lock(directory / 'gru.pt',gru,scaler,{}, {'hidden':chosen['gru_hidden']})
    pd.DataFrame({'participant_id':meta.participant_id,'label':y,
                  'gpc_oof_probability':inner['gpc'],'gru_oof_probability':inner['gru'],
                  'stack_meta_oof_probability':meta_oof}).to_parquet(
                      directory / 'final_meta_training_oof.parquet',index=False)
    (directory / 'complete.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return summary


def evaluate_stacking(config,paths,directory):
    if not (directory / 'complete.json').exists():
        raise RuntimeError('Complete Cohort 1 stacking first')
    lock = joblib.load(directory / 'stack.joblib')
    if lock['config_hash'] != config_hash(config):
        raise ValueError('Stack lock/config mismatch')
    output = directory / 'external'
    if (output / 'metrics.csv').exists():
        return pd.read_csv(output / 'metrics.csv')
    manifest = pd.read_parquet(paths.processed / 'manifest.parquet')
    external = manifest.loc[manifest.role.eq('external')].copy()
    segments = pd.read_parquet(paths.processed / 'window_diagnostic' / 'segments_30s_multitaper_external.parquet')
    if not set(segments.participant_id).issubset(set(external.participant_id)):
        raise ValueError('External cache includes unexpected participants')
    sequences,meta,_ = regional_sequences(segments,external)
    if meta.participant_id.duplicated().any() or set(meta.participant_id) & set(lock['train_ids']):
        raise ValueError('Duplicate or overlapping participants')
    X = robust_subject_features(sequences,meta).drop(columns='participant_id')
    if X.columns.tolist() != lock['feature_columns']:
        raise ValueError('Feature schema mismatch')
    neural = torch.load(directory / 'gru.pt',map_location='cpu',weights_only=True)
    gru = EEGNetwork('gru',6,4,neural['hidden'],config['tiny_30s']['dropout'],
                     neural['state_dict']['adjacency'])
    gru.load_state_dict(neural['state_dict'])
    scaler = SequenceScaler()
    scaler.mean,scaler.scale = neural['mean'].numpy(),neural['scale'].numpy()
    component = score_components(lock['estimator'],gru,scaler,X,sequences,config['tiny_30s'])
    scores = stack_scores(component,lock['meta_estimator'])
    output.mkdir(exist_ok=True)
    rows = []
    for name in STACK_NAMES:
        threshold = lock['thresholds'][name]
        rows.append(dict(model=name,**classification_metrics(meta.label,scores[name],threshold)))
        pd.DataFrame({'participant_id':meta.participant_id,'label':meta.label,
                      'score':scores[name],'prediction':(scores[name]>=threshold).astype(int)}).to_parquet(
                          output / f'{name}_predictions.parquet',index=False)
        draws = stratified_bootstrap_metrics(meta.label,scores[name],threshold,
                    int(config['validation']['bootstrap_resamples']),int(config['project']['seed']))
        draws.drop(columns='bootstrap_draw').quantile([.025,.975]).T.to_csv(
            output / f'{name}_intervals.csv')
    result = pd.DataFrame(rows).sort_values(['roc_auc','balanced_accuracy'],ascending=False)
    result.to_csv(output / 'metrics.csv',index=False)
    return result
