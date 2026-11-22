"""Compact domain-robust spectra and regional covariance features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from mne.time_frequency import psd_array_multitaper
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import LedoitWolf

from .tiny_30s import REGIONS, channel_region
from .window_diagnostic import consecutive_blocks

BANDS = {'delta':(1.,4.),'theta':(4.,8.),'alpha':(8.,13.),'beta':(13.,30.)}
MACRO = {'frontocentral':('frontal','central'),
         'temporal':('left_temporal','right_temporal'),
         'posterior':('parietal','occipital')}


def _sym_function(matrix,function,minimum=1e-8):
    values,vectors=eigh((matrix+matrix.T)/2)
    return (vectors*function(np.maximum(values,minimum)))@vectors.T


def spd_log(matrix): return _sym_function(matrix,np.log)
def spd_exp(matrix): return _sym_function(matrix,np.exp,minimum=-100.)
def spd_invsqrt(matrix): return _sym_function(matrix,lambda x:x**-.5)


def log_euclidean_mean(matrices):
    return spd_exp(np.mean([spd_log(value) for value in matrices],axis=0))


def _regional_timeseries(joined,channels):
    assigned={region:[i for i,name in enumerate(channels) if channel_region(name)==region] for region in REGIONS}
    if any(not indices for indices in assigned.values()):
        raise ValueError('Missing one or more required channel regions')
    return np.stack([joined[assigned[region]].mean(axis=0) for region in REGIONS])


def _compact_spectrum(regional,sfreq=250.):
    macro=np.stack([regional[[REGIONS.index(r) for r in members]].mean(axis=0) for members in MACRO.values()])
    psd,freq=psd_array_multitaper(macro,sfreq=sfreq,fmin=1.,fmax=30.,bandwidth=1.,
                                  adaptive=False,low_bias=True,normalization='full',verbose='ERROR')
    tiny=np.finfo(float).tiny
    total=np.trapezoid(psd,freq,axis=-1)
    features={}
    for index,region in enumerate(MACRO):
        for band,(low,high) in BANDS.items():
            mask=(freq>=low)&(freq<high)
            power=np.trapezoid(psd[index,mask],freq[mask])
            features[f'{region}__{band}__log_relative']=float(np.log10(max(power/total[index],tiny)))
        background=(freq>=1)&(freq<=30)&~((freq>=7)&(freq<=14))
        slope,intercept=np.polyfit(np.log10(freq[background]),np.log10(np.maximum(psd[index,background],tiny)),1)
        features[f'{region}__aperiodic_slope_proxy']=float(slope)
        if region=='posterior':
            alpha=(freq>=8)&(freq<=13)
            residual=np.log10(np.maximum(psd[index,alpha],tiny))-(intercept+slope*np.log10(freq[alpha]))
            peak=int(np.argmax(residual))
            features['posterior__alpha_peak_hz']=float(freq[alpha][peak])
            features['posterior__alpha_peak_residual']=float(residual[peak])
    return features


def _band_covariances(regional,sfreq=250.):
    output=[]
    for low,high in BANDS.values():
        filtered=sosfiltfilt(butter(4,[low,high],btype='bandpass',fs=sfreq,output='sos'),regional,axis=-1)
        output.append(LedoitWolf().fit(filtered.T).covariance_)
    return np.stack(output)


def build_advanced_features(manifest,processed,role='development'):
    spectral_path=processed/'advanced_30s'/f'compact_spectral_{role}.parquet'
    covariance_path=processed/'advanced_30s'/f'regional_covariance_{role}.parquet'
    if spectral_path.exists() and covariance_path.exists():
        return pd.read_parquet(spectral_path),pd.read_parquet(covariance_path)
    spectral_rows=[]; covariance_rows=[]
    rows=manifest.loc[manifest.role.eq(role)&manifest.qc_pass.eq(True)]
    for number,record in enumerate(rows.itertuples(index=False),1):
        with np.load(Path(record.artifact_path),allow_pickle=False) as artifact:
            windows=np.asarray(artifact['x_clean_eeg'],dtype=np.float64)
            original=np.asarray(artifact['valid_window_indices'],dtype=int)
            channels=artifact['channels'].astype(str).tolist()
        participant_cov=[]
        for segment,positions in enumerate(consecutive_blocks(original,6)):
            joined=windows[positions].transpose(1,0,2).reshape(windows.shape[1],-1)
            regional=_regional_timeseries(joined,channels)
            spectral_rows.append({'participant_id':str(record.participant_id),'label':int(record.label),
                                  'segment':segment,**_compact_spectrum(regional)})
            participant_cov.append(_band_covariances(regional))
        if participant_cov:
            participant_cov=np.asarray(participant_cov)
            averaged=np.stack([log_euclidean_mean(participant_cov[:,band]) for band in range(len(BANDS))])
            row={'participant_id':str(record.participant_id),'label':int(record.label)}
            for band,name in enumerate(BANDS):
                for i in range(len(REGIONS)):
                    for j in range(len(REGIONS)):
                        row[f'{name}__cov_{i}_{j}']=float(averaged[band,i,j])
            covariance_rows.append(row)
        print(f'Advanced 30-second features: {role} {number}/{len(rows)} {record.participant_id}',flush=True)
    spectral,covariance=pd.DataFrame(spectral_rows),pd.DataFrame(covariance_rows)
    if spectral.empty or covariance.empty:
        raise RuntimeError('Advanced feature extraction produced no participants')
    spectral_path.parent.mkdir(parents=True,exist_ok=True)
    spectral.to_parquet(spectral_path,index=False); covariance.to_parquet(covariance_path,index=False)
    return spectral,covariance


class TangentSpaceTransformer(TransformerMixin,BaseEstimator):
    """Fold-local log-Euclidean references and tangent vectorization."""
    def __init__(self,bands=4,regions=6): self.bands=bands; self.regions=regions
    def _reshape(self,X):
        values=np.asarray(X,dtype=float)
        return values.reshape(len(values),self.bands,self.regions,self.regions)
    def fit(self,X,y=None):
        values=self._reshape(X)
        self.references_=np.stack([log_euclidean_mean(values[:,band]) for band in range(self.bands)])
        self.whiteners_=np.stack([spd_invsqrt(value) for value in self.references_])
        return self
    def transform(self,X):
        values=self._reshape(X); upper=np.triu_indices(self.regions); rows=[]
        for participant in values:
            parts=[]
            for band in range(self.bands):
                tangent=spd_log(self.whiteners_[band]@participant[band]@self.whiteners_[band])
                vector=tangent[upper].copy(); vector[upper[0]!=upper[1]]*=np.sqrt(2.)
                parts.append(vector)
            rows.append(np.concatenate(parts))
        return np.asarray(rows)
