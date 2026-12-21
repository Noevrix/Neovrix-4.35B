"""用临时合成数据验证金融问答与量化预测，无需联网或账号。"""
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
    os.environ['CUDA_VISIBLE_DEVICES']='-1'  # 演练固定使用处理器，不与本机训练争用显存。
    with tempfile.TemporaryDirectory() as temp:run(Path(temp))
    from reason import Finance,train_writer,fit
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        data=[[f"第{i}家企业持有的哪项属于流动资产？",["存货","商誉","厂房","专利权"],[1,0,0,0],
              "流动资产是指在正常营业周期内变现或耗用的资产。"] for i in range(128)]
        train_writer([(q,a) for q,_,_,a in data],folder,epochs=1)
        fit(data,len(data),folder)
        model=Finance(data,folder)
        assert '训练解析' in model.explain('什么是流动资产？')
        assert model.predict([data[0][:2]]).shape==(1,4)
    print('量化和金融问答模拟训练通过。')
