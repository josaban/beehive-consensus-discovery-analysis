"""Classify archived segment summaries using both original candidate transforms."""
import csv
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import pandas as pd
import librosa
from threadpoolctl import threadpool_limits

def main():
    root=Path(os.environ['BEECLIPS_AUDIO_ROOT'])
    columns=[f'pcen_{i}_{op}' for op in ('mean','max') for i in range(40)]
    frame=pd.read_parquet(next((root/'preprocessed_dataset/checkpoints').glob('*segment_extraction_20260212*')),columns=['prefix','segment_idx']+columns)
    target=Path(__file__).resolve().parent/'results_v1/provenance/pcen_replay.csv'
    target.parent.mkdir(parents=True,exist_ok=True)
    seen=set()
    if target.exists():
        with target.open() as f: seen={(r['prefix'],int(r['segment'])) for r in csv.DictReader(f)}
    with target.open('a',newline='') as f,threadpool_limits(limits=1):
        w=csv.writer(f)
        if not seen:w.writerow(['prefix','segment','historical_match','max_error_pcen','max_error_log1p'])
        for i,row in frame.iterrows():
            idx=int(row.segment_idx)
            if (row.prefix,idx) in seen:continue
            wav=root/'sound_files/sound_files'/f'{row.prefix}__segment{idx}.wav'
            y,sr=librosa.load(wav,sr=16000,mono=True)
            power=librosa.feature.melspectrogram(y=y,sr=sr,n_fft=2048,hop_length=512,fmin=60,fmax=2000,n_mels=40,power=2.)
            saved=row[columns].to_numpy(dtype=float)
            err=[]; matches=[]
            for block in (librosa.pcen(power,sr=sr),np.log1p(power+1e-10)):
                v=np.r_[block.mean(axis=1),block.max(axis=1)]
                err.append(np.max(np.abs(v-saved)))
                matches.append(np.allclose(v,saved,rtol=1e-4,atol=1e-6))
            label={(True,False):'pcen',(False,True):'log1p',(True,True):'ambiguous',(False,False):'unresolved'}[tuple(matches)]
            w.writerow([row.prefix,idx,label,*err])
            if i%100==0: f.flush();print(i,label,err,flush=True)
            if i==9 and pd.read_csv(target).empty: f.flush()
if __name__=='__main__':main()
