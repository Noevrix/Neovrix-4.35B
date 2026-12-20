"""Read-only Classic v6 runner. Never sends a prediction or uses staking methods."""
import argparse
import datetime as dt
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from quant import n12_quant as q
from quant import n11_quant,n9_quant
from threadpoolctl import threadpool_limits

def check(ok,why):
    if not ok:
        raise ValueError(why)

def phase(meta,now,opened):
    check(meta['target']==q.TARGET,'Unexpected target')
    check(now>=meta['openTime'],'Round not yet available')
    if now>=meta['closeStakingTime']:
        return 'LATE_CHECK_WEBSITE'
    check(opened,'No confirmed window')
    return 'REGULAR'

def verify(table,ref):
    check(list(table)==['numerai_ticker','prediction'],'CSV header')
    ids=table.numerai_ticker
    check(len(ids)>0 and ids.notna().all() and ids.is_unique and ids.equals(ref.numerai_ticker),'Universe or order')
    v=table.prediction
    check(np.isfinite(v).all() and v.between(0,1).all() and v.nunique()>len(v)*.95,'Prediction range or ties')

@threadpool_limits.wrap(limits=2)
def infer(p,stamp):
    q.torch.set_num_threads(3)
    for folder in (q.OUT,n11_quant.OUT,n9_quant.OUT):
        for name,h in json.loads((folder/'run.json').read_text('utf8'))['files'].items():
            if name.endswith(('.pt','.txt')) or name=='逐期验证.csv':
                check(Path(name).name==name and q.sha(folder/name)==h,'Changed artifact '+name)
    cols=json.loads((q.OUT/'fit.json').read_text('utf8'))['cols']
    info=json.loads((p/'features.json').read_text('utf8'))
    check(q.TARGET in info['targets'] and cols==[c for c in info['feature_sets']['medium'] if c!='feature_country'],'Changed schema')
    ref=pd.read_csv(p/'live_example_preds.csv',usecols=['numerai_ticker'])
    t=pd.read_parquet(p/'live.parquet',columns=['numerai_ticker','date',*cols]).set_index('numerai_ticker')
    check(t.index.is_unique and t.index.notna().all() and ref.numerai_ticker.is_unique and set(t.index)==set(ref.numerai_ticker),'Missing or duplicate ticker')
    check(t.date.notna().all() and t.date.nunique()==1,'Mixed or missing dates')
    day=str(t.date.iloc[0])
    check(day.replace('-','')==str(stamp),'Wrong live date')
    x=q.features(t.loc[ref.numerai_ticker],cols)
    past=pd.read_csv(q.OUT/'逐期验证.csv')
    check(past.iloc[:,0].is_monotonic_increasing and past.iloc[:,0].is_unique,'Bad history order')
    w,cut,_=q.weights(day,past.values.tolist())
    z=q.bydate(x,q.evaluator(cols)(x),w)[:,4]
    check(np.isfinite(z).all(),'Invalid model outputs')
    return ref.assign(prediction=q.pct(z)),ref,cut

def get_round(api):
    n=api.get_current_round()
    meta=api.list_rounds(number=n)[0]
    check(n==meta['number'],'Round changed')
    return meta

def run(replay=None,allow_late=False):
    if replay:
        n,stamp=replay
        status='OFFLINE_ONLY'
    else:
        import numerapi
        api=numerapi.NumerAPI()
        meta=get_round(api)
        n,stamp=meta['number'],meta['dataDatestamp']
    p=q.ROOT/'data'/'numerai8'/str(int(n))
    if not replay:
        p.mkdir(exist_ok=True,parents=True)
        for key in ('features.json','live_example_preds.csv','live.parquet'):
            if not (p/key).exists():
                with tempfile.TemporaryDirectory(dir=p) as temp:
                    target=Path(temp)/key
                    api.download_dataset('v6.0/'+key,dest_path=str(target),round_num=n)
                    target.replace(p/key)
    table,ref,cut=infer(p,stamp)
    verify(table,ref)
    if not replay:
        fresh=get_round(api)
        check((fresh['number'],fresh['dataDatestamp'])==(n,stamp),'Round changed during inference')
        opened=api.check_round_open()
        status=phase(fresh,dt.datetime.now(dt.timezone.utc),opened)
        if status!='REGULAR' and not allow_late:
            raise SystemExit('常规窗口已结束。仅在官网仍接受该轮迟交时使用 --allow-late。')
    folder=q.ROOT/'ready'/str(n)/status
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/f'Neovrix_Quant_{n}_{status}.csv'
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path=Path(temp)/file.name
        table.to_csv(path,index=False,float_format='%.12f')
        verify(pd.read_csv(path),ref)
        path.replace(file)
    receipt=dict(round=int(n),date=str(stamp),rows=len(table),last_label=cut,status=status,
        sha256=q.sha(file),submitted=False,checked=dt.datetime.now(dt.timezone.utc).isoformat(),
        cutoff=None if replay else fresh['closeStakingTime'].isoformat())
    file.with_suffix('.json').write_text(json.dumps(receipt,indent=2),'utf8')
    print(file,receipt)
    print({'OFFLINE_ONLY':'仅离线演练，不能用作当轮确认。',
           'REGULAR':'常规窗口开放。请在截止前核对网站轮次并手动提交。',
           'LATE_CHECK_WEBSITE':'常规窗口已结束。只在官网仍接受该轮迟交时使用，不能跨轮复用。'}[status])
    print('没有自动上传或质押。')
    return file

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay',nargs=2,type=int,metavar=('ROUND','YYYYMMDD'))
    parser.add_argument('--allow-late',action='store_true')
    args=parser.parse_args()
    run(args.replay,args.allow_late)
