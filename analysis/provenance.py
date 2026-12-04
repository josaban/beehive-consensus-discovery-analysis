"""Verify cohort membership and initial acoustic histories against the pre-indicator checkpoint."""
import os
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from features import Data, base_of, path, write_json

def main():
    original=Path(os.environ['BEECLIPS_AUDIO_ROOT'])
    d=Data.load(Path(__file__).resolve().parents[1])
    out=path(Path(__file__).resolve().parent/'results_v1/provenance')
    out.mkdir(exist_ok=True,parents=True)
    m=pd.read_csv(original/'all_data_updated.csv')
    source=pd.read_parquet(original/'preprocessed_dataset/checkpoints/checkpoint_after_metadata_merge_20260212_203424.parquet')
    source=source.sort_values(['hive_number','dt']).reset_index(drop=True)
    assert source.orig_file.tolist()==d.frame.orig_file.tolist()
    assert np.array_equal(source.queen_presence,d.y)
    keys=['hive number','file name']
    kept=source[['hive_number','orig_file','queen_presence']].rename(columns={'hive_number':keys[0],'orig_file':keys[1]})
    audit=m.merge(kept,on=keys,how='left',indicator=True,validate='many_to_one')
    retained=audit._merge.eq('both')
    assert retained.sum()==1222 and (audit.loc[retained,'queen presence']==audit.loc[retained,'queen_presence']).all()
    audit[keys+['queen presence','_merge']].to_csv(out/'recording_inventory.csv',index=False)
    bases=sorted({base_of(p) for p in d.parents})
    first=source.groupby('hive_number',sort=False).head(1)
    leading=[(int(row.hive_number),col) for _,row in first.iterrows() for col in bases if not np.isfinite(row[col])]
    np.testing.assert_allclose(source[bases].to_numpy().astype('float32'),d.frame[bases].to_numpy(),equal_nan=True)
    timing=[]
    for h,g in source.groupby('hive_number'):
        t=pd.DatetimeIndex(g.dt)
        for w in ['6h','12h','24h']:
            pos=t.searchsorted(t-pd.Timedelta(w),side='right')-1
            ok=pos>=0
            timing.append(dict(hive=h,window=w,missing_lag=int((~ok).sum()),
                         max_gap_hours=g.dt.diff().max()/pd.Timedelta(hours=1),
                         max_lag_age_hours=(t[ok]-t[pos[ok]]).max()/pd.Timedelta(hours=1)))
    pd.DataFrame(timing).to_csv(out/'verified_elapsed_hours.csv',index=False)
    write_json(out/'audit.json',dict(metadata_rows=len(m),retained=int(retained.sum()),excluded=int((~retained).sum()),
               excluded_missing_label=int(audit.loc[~retained,'queen presence'].isna().sum()),
               retained_labels_match=True,retained_base_values_match=True,screenable_base_count=len(bases),
               nonfinite_initial_values=leading))
    print((out/'audit.json').read_text()[:1000])
if __name__=='__main__':main()
