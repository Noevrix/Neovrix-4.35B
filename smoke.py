"""Exercise training and replay with generated numbers, no network and no credentials."""
import os
import subprocess
import sys
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

def run(root):
    rng=np.random.default_rng(42)
    folder=root/'data/numerai8/1'
    folder.mkdir(parents=True)
    names=[f'f{j}' for j in range(350)]
    targets=['target_jupiter_60','target_jupiter_20']
    (folder/'features.json').write_text(json.dumps(dict(targets=targets,
        feature_sets=dict(small=names[:100],medium=names,signals=[]))),'utf8')
    for split,start,n,size in [('train','2016',12,4096),('validation','2020',6,128),('live','2025',1,128)]:
        df=pd.DataFrame(rng.integers(0,5,(n*size,len(names)),dtype=np.int8),columns=names)
        df['numerai_ticker']=['fake'+str(i%size) for i in range(len(df))]
        df['date']=np.repeat(pd.date_range(start,periods=n,freq='7D').strftime('%Y-%m-%d'),size)
        df['data_type']=split
        if split!='live':
            for key in targets:df[key]=rng.random(len(df))
        else:
            df[['numerai_ticker']].to_csv(folder/'live_example_preds.csv',index=False)
        df.to_parquet(folder/(split+'.parquet'),index=False)
    env=dict(os.environ,NEOVRIX_HOME=str(root),NEOVRIX_SNAPSHOT='1',PYTHONUTF8='1')
    for args in [['train.py'],['compete.py','--replay','1','20250101']]:
        subprocess.run([sys.executable,*args],cwd=Path(__file__).parent,env=env,check=True)
    receipt=json.loads(next((root/'ready').rglob('*.json')).read_text('utf8'))
    assert receipt['rows']==128 and not receipt['submitted'] and receipt['status']=='OFFLINE_ONLY'

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp:run(Path(temp))
    print('Synthetic training and inference passed.')
