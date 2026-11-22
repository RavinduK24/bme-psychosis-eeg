"""Focused advanced experiments over the cleaned 30-second participant data."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dataclasses import replace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import config_hash
from .evaluation import (_inner_splitter, repeated_subject_splits, classification_metrics,
                         select_threshold, stratified_bootstrap_metrics, nested_cv_evaluate,
                         fit_locked_model, evaluate_external)
from .models import build_model_registry, ModelSpec
from .neural import EEGNetwork, SequenceScaler, tune, fit_network, predict, _save_lock
from .tiny_30s import regional_sequences, regional_adjacency, REGIONS, BANDS
from .top5_30s import _save_result
from .advanced_features import build_advanced_features, TangentSpaceTransformer


def _load_sequences(paths, role):
    manifest = pd.read_parquet(paths.processed / 'manifest.parquet')
    subset = manifest.loc[manifest.role.eq(role)].copy()
    suffix = '' if role == 'development' else '_external'
    table = pd.read_parquet(paths.processed / 'window_diagnostic' / f'segments_30s_multitaper{suffix}.parquet')
    if not set(table.participant_id).issubset(set(subset.participant_id)):
        raise ValueError(f'{role} cache contains unexpected participants')
    sequences,meta,schema = regional_sequences(table,subset)
    if meta.participant_id.duplicated().any():
        raise ValueError('Duplicate participants')
    return sequences,meta,schema


def _fixed_oof(architecture,sequences,y,meta,adjacency,settings,hidden,epochs,seeds,folds):
    output = np.zeros((len(y),len(seeds)),dtype=float)
    splits = _inner_splitter(np.asarray(y),meta.acquisition.to_numpy(),folds,seeds[0]+6000)
    for fold,(train,valid) in enumerate(splits):
        train_x = [sequences[i] for i in train]
        valid_x = [sequences[i] for i in valid]
        scaler = SequenceScaler().fit(train_x)
        transformed_train,transformed_valid = scaler.transform(train_x),scaler.transform(valid_x)
        for column,seed in enumerate(seeds):
            model,_,_ = fit_network(architecture,transformed_train,np.asarray(y)[train],adjacency,
                                    settings,hidden,seed+fold,epochs=epochs)
            output[valid,column] = predict(model,transformed_valid,settings)
    return output.mean(axis=1)


def _fit_seed_models(architecture,sequences,y,adjacency,settings,hidden,epochs,seeds):
    scaler = SequenceScaler().fit(sequences)
    transformed = scaler.transform(sequences)
    models = [fit_network(architecture,transformed,y,adjacency,settings,hidden,seed,epochs=epochs)[0]
              for seed in seeds]
    return models,scaler


def _mean_predict(models,scaler,sequences,settings):
    values = np.column_stack([predict(model,scaler.transform(sequences),settings) for model in models])
    return values.mean(axis=1)


def _load_seed_models(directory,architecture,settings):
    metadata = json.loads((directory / 'lock_manifest.json').read_text())
    models,scaler = [],None
    for filename in metadata['lock_files']:
        lock = torch.load(directory / filename,map_location='cpu',weights_only=True)
        model = EEGNetwork(architecture,len(REGIONS),len(BANDS),int(lock['hidden']),
                           settings['dropout'],lock['state_dict']['adjacency'])
        model.load_state_dict(lock['state_dict'])
        models.append(model)
        if scaler is None:
            scaler = SequenceScaler(); scaler.mean,scaler.scale=lock['mean'].numpy(),lock['scale'].numpy()
        elif not np.array_equal(scaler.mean,lock['mean'].numpy()) or not np.array_equal(scaler.scale,lock['scale'].numpy()):
            raise ValueError('Seed locks have different scalers')
    return metadata,models,scaler


def run_sequence_experiment(config,paths,experiment,repeats=1,external=False):
    choices = {'bagged-gru':('gru',5),'deepset':('deepset',1)}
    if experiment not in choices:
        raise ValueError(f'Choose one of {tuple(choices)}')
    if repeats < 1:
        raise ValueError('repeats must be positive')
    architecture,n_seeds = choices[experiment]
    cfg = copy.deepcopy(config)
    cfg['validation'].update(outer_folds=4,outer_repeats=repeats)
    directory = paths.results / 'advanced_30s' / f'{experiment}_v1_r{repeats}'
    if external:
        return _external_sequence(cfg,paths,directory,architecture,experiment)
    directory.mkdir(parents=True,exist_ok=True)
    protocol = {'config_hash':config_hash(cfg),'experiment':experiment,'architecture':architecture,
                'seeds_per_fit':n_seeds,'outer_folds':4,'outer_repeats':repeats,
                'inner_folds':int(cfg['validation']['inner_folds']),
                'scope':'All model selection and thresholds use Cohort 1 only'}
    protocol_file=directory/'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError('Existing protocol differs; use another output root')
    protocol_file.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if (directory/'complete.json').exists():
        return pd.read_csv(directory/'summary.csv')
    sequences,meta,schema=_load_sequences(paths,'development')
    y=meta.label.to_numpy(dtype=int); adjacency=regional_adjacency(); seed=int(cfg['project']['seed'])
    settings=copy.deepcopy(cfg['tiny_30s']); model_cfg=copy.deepcopy(cfg); model_cfg['neural']=settings
    predictions,fold_rows=[],[]
    for repeat,fold,train,valid in repeated_subject_splits(y,meta.acquisition,4,repeats,seed):
        prefix=directory/f'r{repeat}_f{fold}'
        if prefix.with_suffix('.parquet').exists() and prefix.with_suffix('.json').exists():
            predictions.extend(pd.read_parquet(prefix.with_suffix('.parquet')).to_dict('records'))
            fold_rows.append(json.loads(prefix.with_suffix('.json').read_text()))
            continue
        print(f'{experiment}: repeat {repeat+1}/{repeats}, fold {fold+1}/4; selecting architecture size',flush=True)
        train_x=[sequences[i] for i in train]; valid_x=[sequences[i] for i in valid]
        fold_seed=seed+repeat*100+fold
        best,_=tune(architecture,train_x,y[train],meta.iloc[train].reset_index(drop=True),adjacency,model_cfg,fold_seed)
        seeds=[fold_seed+1000*j for j in range(n_seeds)]
        inner=_fixed_oof(architecture,train_x,y[train],meta.iloc[train].reset_index(drop=True),
                         adjacency,settings,best['hidden'],best['epochs'],seeds,int(cfg['validation']['inner_folds']))
        threshold=select_threshold(y[train],inner)
        models,scaler=_fit_seed_models(architecture,train_x,y[train],adjacency,settings,
                                       best['hidden'],best['epochs'],seeds)
        scores=_mean_predict(models,scaler,valid_x,settings)
        metrics=classification_metrics(y[valid],scores,threshold)
        row=dict(model=experiment,repeat=repeat,fold=fold,hidden=best['hidden'],epochs=best['epochs'],
                 seeds=n_seeds,**metrics)
        part=[dict(model=experiment,participant_id=meta.iloc[i].participant_id,label=int(y[i]),
                   score=float(s),fold_threshold=threshold,repeat=repeat,fold=fold) for i,s in zip(valid,scores)]
        pd.DataFrame(part).to_parquet(prefix.with_suffix('.parquet'),index=False)
        prefix.with_suffix('.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
        predictions.extend(part); fold_rows.append(row)
        print(f'{experiment} completed | '+ ' | '.join(f'{k}={metrics[k]:.3f}' for k in
              ('accuracy','roc_auc','balanced_accuracy','sensitivity','specificity','precision','f1')),flush=True)
    frame=pd.DataFrame(predictions); folds=pd.DataFrame(fold_rows)
    aggregate=frame.assign(vote=frame.score>=frame.fold_threshold).groupby(['participant_id','label'],as_index=False).agg(score=('score','mean'),vote=('vote','mean'))
    threshold=select_threshold(aggregate.label,aggregate.score)
    metrics=classification_metrics(aggregate.label,aggregate.score,threshold)
    heldout=classification_metrics(aggregate.label,aggregate.vote,.5)
    for key in ('accuracy','balanced_accuracy','sensitivity','specificity','precision','f1','tn','fp','fn','tp'):
        metrics[key]=heldout[key]
    summary=pd.DataFrame([dict(model=experiment,**metrics,mean_fold_auc=folds.roc_auc.mean(),
                               sd_fold_auc=folds.roc_auc.std(),decision_source='outer_fold_threshold_votes')])
    frame.to_parquet(directory/'oof_predictions.parquet',index=False); folds.to_csv(directory/'fold_metrics.csv',index=False)
    summary.to_csv(directory/'summary.csv',index=False)
    print(f'{experiment}: fitting final Cohort 1 seed models',flush=True)
    best,_=tune(architecture,sequences,y,meta,adjacency,model_cfg,seed)
    seeds=[seed+1000*j for j in range(n_seeds)]
    inner=_fixed_oof(architecture,sequences,y,meta,adjacency,settings,best['hidden'],best['epochs'],seeds,int(cfg['validation']['inner_folds']))
    locked_threshold=select_threshold(y,inner)
    models,scaler=_fit_seed_models(architecture,sequences,y,adjacency,settings,best['hidden'],best['epochs'],seeds)
    lock_files=[]
    for number,(model,member_seed) in enumerate(zip(models,seeds)):
        filename=f'member_{number}.pt'; lock_files.append(filename)
        _save_lock(directory/filename,model,scaler,schema,{'architecture':architecture,'hidden':best['hidden'],
                   'epochs':best['epochs'],'seed':member_seed})
    manifest={'config_hash':config_hash(cfg),'architecture':architecture,'hidden':best['hidden'],
              'epochs':best['epochs'],'threshold':locked_threshold,'train_ids':meta.participant_id.tolist(),
              'lock_files':lock_files,'schema':schema}
    (directory/'lock_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (directory/'complete.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return summary


def _external_sequence(config,paths,directory,architecture,experiment):
    if not (directory/'complete.json').exists():
        raise RuntimeError('Complete Cohort 1 experiment first')
    metadata,models,scaler=_load_seed_models(directory,architecture,config['tiny_30s'])
    if metadata['config_hash'] != config_hash(config):
        raise ValueError('Lock/config mismatch')
    output=directory/'external'
    if (output/'metrics.csv').exists():
        return pd.read_csv(output/'metrics.csv')
    sequences,meta,schema=_load_sequences(paths,'external')
    if schema != metadata['schema'] or set(meta.participant_id)&set(metadata['train_ids']):
        raise ValueError('External schema mismatch or participant overlap')
    scores=_mean_predict(models,scaler,sequences,config['tiny_30s']); threshold=metadata['threshold']
    metrics=classification_metrics(meta.label,scores,threshold)
    output.mkdir(exist_ok=True)
    pd.DataFrame({'participant_id':meta.participant_id,'label':meta.label,'score':scores,
                  'prediction':(scores>=threshold).astype(int)}).to_parquet(output/'predictions.parquet',index=False)
    draws=stratified_bootstrap_metrics(meta.label,scores,threshold,int(config['validation']['bootstrap_resamples']),int(config['project']['seed']))
    draws.drop(columns='bootstrap_draw').quantile([.025,.975]).T.to_csv(output/'intervals.csv')
    result=pd.DataFrame([dict(model=experiment,**metrics)]); result.to_csv(output/'metrics.csv',index=False)
    return result


def _spectral_subject_table(table,participants):
    feature_columns=[column for column in table if column not in ('participant_id','label','segment')]
    rows=[]
    for participant in participants:
        values=table.loc[table.participant_id.astype(str).eq(str(participant)),feature_columns]
        if values.empty:
            raise ValueError(f'No compact spectral segments for {participant}')
        row={}
        for column in feature_columns:
            row[f'{column}__median']=float(values[column].median())
            row[f'{column}__iqr']=float(values[column].quantile(.75)-values[column].quantile(.25))
        rows.append(row)
    return pd.DataFrame(rows)


def _classical_inputs(paths,role,experiment):
    manifest=pd.read_parquet(paths.processed/'manifest.parquet')
    subset=manifest.loc[manifest.role.eq(role)&manifest.qc_pass.eq(True)].copy()
    spectral,covariance=build_advanced_features(manifest,paths.processed,role)
    available=set(spectral.participant_id if experiment=='compact-spectral' else covariance.participant_id)
    meta=subset.loc[subset.participant_id.astype(str).isin(set(map(str,available)))].copy()
    meta=meta.sort_values('participant_id').reset_index(drop=True)
    if experiment=='compact-spectral':
        X=_spectral_subject_table(spectral,meta.participant_id)
    else:
        covariance=covariance.assign(participant_id=covariance.participant_id.astype(str)).set_index('participant_id')
        X=covariance.loc[meta.participant_id.astype(str)].drop(columns='label').reset_index(drop=True)
    return X,meta


def _advanced_registry(config,experiment):
    base=build_model_registry(config,include_xgboost=False)
    if experiment=='compact-spectral':
        return {
            'compact_logistic':replace(base['logistic_regression'],name='compact_logistic'),
            'compact_gpc':replace(base['gaussian_process'],name='compact_gpc'),
        }
    estimator=Pipeline([
        ('tangent',TangentSpaceTransformer()),('scaler',StandardScaler()),
        ('model',LogisticRegression(C=.1,class_weight='balanced',max_iter=5000,
                                    random_state=int(config['project']['seed']))),
    ])
    return {'riemannian_logistic':ModelSpec('riemannian_logistic',estimator,
            {'model__C':[.01,.1,1.]},1)}


def run_classical_experiment(config,paths,experiment,repeats=1,external=False):
    if experiment not in ('compact-spectral','riemannian'):
        raise ValueError('Unknown classical advanced experiment')
    if repeats<1: raise ValueError('repeats must be positive')
    cfg=copy.deepcopy(config); cfg['validation'].update(outer_folds=4,outer_repeats=repeats)
    directory=paths.results/'advanced_30s'/f'{experiment}_v1_r{repeats}'
    if external: return _external_classical(cfg,paths,directory,experiment)
    directory.mkdir(parents=True,exist_ok=True)
    protocol={'config_hash':config_hash(cfg),'experiment':experiment,'outer_folds':4,
              'outer_repeats':repeats,'inner_folds':int(cfg['validation']['inner_folds']),
              'scope':'All transforms, tuning and thresholds fit inside Cohort 1 folds',
              'spectral_note':'17 segment features: 12 macro-regional log-relative bands, 3 slope proxies, posterior alpha peak frequency/residual' if experiment=='compact-spectral' else None,
              'riemannian_note':'Six regional signals, four bands, Ledoit-Wolf covariance, participant log-Euclidean means, fold-local tangent reference' if experiment=='riemannian' else None}
    protocol_file=directory/'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text())!=protocol:
        raise ValueError('Existing protocol differs; use another output root')
    protocol_file.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if (directory/'complete.json').exists(): return pd.read_csv(directory/'summary.csv')
    X,meta=_classical_inputs(paths,'development',experiment); y=meta.label.astype(int).reset_index(drop=True)
    registry=_advanced_registry(cfg,experiment)
    result=nested_cv_evaluate(X,y,meta[['participant_id','acquisition']],registry,cfg,retain_fitted_folds=False)
    _save_result(result,directory,'comparison',cfg)
    locks=directory/'locks'; locks.mkdir(exist_ok=True)
    summary=result.summary.set_index('model')
    for name,spec in registry.items():
        fit_locked_model(name,spec,X,y,meta,cfg,locks/f'{name}.joblib',threshold=float(summary.loc[name,'threshold']))
    result.summary.to_csv(directory/'summary.csv',index=False)
    (directory/'complete.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return result.summary


def _external_classical(config,paths,directory,experiment):
    if not (directory/'complete.json').exists(): raise RuntimeError('Complete Cohort 1 experiment first')
    output=directory/'external'
    if (output/'metrics.csv').exists(): return pd.read_csv(output/'metrics.csv')
    X,meta=_classical_inputs(paths,'external',experiment); y=meta.label.astype(int).reset_index(drop=True)
    output.mkdir(exist_ok=True); rows=[]
    for name in _advanced_registry(config,experiment):
        metrics,predictions=evaluate_external(directory/'locks'/f'{name}.joblib',X,y,meta[['participant_id','cohort']])
        predictions.to_parquet(output/f'{name}_predictions.parquet',index=False)
        rows.append(dict(model=name,**metrics))
        draws=stratified_bootstrap_metrics(y,predictions.score,metrics['threshold'],
                    int(config['validation']['bootstrap_resamples']),int(config['project']['seed']))
        draws.drop(columns='bootstrap_draw').quantile([.025,.975]).T.to_csv(output/f'{name}_intervals.csv')
    result=pd.DataFrame(rows).sort_values(['roc_auc','balanced_accuracy'],ascending=False)
    result.to_csv(output/'metrics.csv',index=False); return result
