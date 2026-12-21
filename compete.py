"""读取 Classic v6 公开数据，在本机生成预测，不上传或质押。"""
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
    check(meta['target']==q.TARGET,'目标发生变化')
    check(now>=meta['openTime'],'轮次尚未开始')
    if now>=meta['closeStakingTime']:
        return 'LATE_CHECK_WEBSITE'
    check(opened,'未确认常规窗口')
    return 'REGULAR'

def verify(table,ref):
    check(list(table)==['numerai_ticker','prediction'],'表头不匹配')
    ids=table.numerai_ticker
    check(len(ids)>0 and ids.notna().all() and ids.is_unique and ids.equals(ref.numerai_ticker),'股票集合或顺序不符')
    v=table.prediction
    check(np.isfinite(v).all() and v.between(0,1).all() and v.nunique()>len(v)*.95,'分值越界或重复过多')

@threadpool_limits.wrap(limits=2)
def infer(p,stamp,expanded_dir=None):
    q.torch.set_num_threads(3)
    for folder in (q.OUT,n11_quant.OUT,n9_quant.OUT):
        for name,h in json.loads((folder/'run.json').read_text('utf8'))['files'].items():
            if name.endswith(('.pt','.txt')) or name=='逐期验证.csv':
                check(Path(name).name==name and q.sha(folder/name)==h,'文件发生变化 '+name)
    cols=json.loads((q.OUT/'fit.json').read_text('utf8'))['cols']
    info=json.loads((p/'features.json').read_text('utf8'))
    check(q.TARGET in info['targets'] and cols==[c for c in info['feature_sets']['medium'] if c!='feature_country'],'特征定义已变动')
    read_cols=cols
    if expanded_dir is not None:
        from quant.expanded import predictor,blend,extra
        cfg=json.loads((expanded_dir/'result.json').read_text('utf8'))
        check(q.sha(expanded_dir/'expanded.pt')==cfg['sha'],'扩展模型校验失败')
        read_cols,expert=predictor(expanded_dir)
        check(read_cols==[c for c in info['feature_sets']['all'] if c not in info['feature_sets']['signals']],'扩展特征定义变化')
        check(cfg['weight'] in (0,.1,.2,.35,.5) and cfg['weight']==cfg['weights'][int(np.argmax(cfg['dev']))],'权重与选择期不一致')
    ref=pd.read_csv(p/'live_example_preds.csv',usecols=['numerai_ticker'])
    t=pd.read_parquet(p/'live.parquet',columns=['numerai_ticker','date',*read_cols]).set_index('numerai_ticker')
    check(t.index.is_unique and t.index.notna().all() and ref.numerai_ticker.is_unique and set(t.index)==set(ref.numerai_ticker),'股票代码缺失或重复')
    check(t.date.notna().all() and t.date.nunique()==1,'数据日期混杂或缺失')
    day=str(t.date.iloc[0])
    check(day.replace('-','')==str(stamp),'数据日期不符')
    x=q.features(t.loc[ref.numerai_ticker],cols)
    past=pd.read_csv(q.OUT/'逐期验证.csv')
    check(past.iloc[:,0].is_monotonic_increasing and past.iloc[:,0].is_unique,'历史记录顺序错误')
    w,cut,_=q.weights(day,past.values.tolist())
    z=q.bydate(x,q.evaluator(cols)(x),w)[:,4]
    if expanded_dir is not None:
        full=q.features(t.loc[ref.numerai_ticker],read_cols)
        a,b=expert(full)
        z=blend(z,extra(full,a,b),cfg['weight'])
    check(np.isfinite(z).all(),'预测结果无效')
    return ref.assign(prediction=q.pct(z)),ref,cut

def get_round(api):
    n=api.get_current_round()
    meta=api.list_rounds(number=n)[0]
    check(n==meta['number'],'轮次已切换')
    return meta

def run(replay=None,allow_late=False,expanded_dir=None):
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
    table,ref,cut=infer(p,stamp,expanded_dir)
    verify(table,ref)
    if not replay:
        fresh=get_round(api)
        check((fresh['number'],fresh['dataDatestamp'])==(n,stamp),'推理期间轮次已切换')
        opened=api.check_round_open()
        status=phase(fresh,dt.datetime.now(dt.timezone.utc),opened)
        if status!='REGULAR' and not allow_late:
            raise SystemExit('常规窗口已结束。仅在官网仍接受该轮迟交时使用 --allow-late。')
    folder=q.ROOT/'ready'/str(n)/status
    folder.mkdir(parents=True,exist_ok=True)
    model='Expanded' if expanded_dir is not None else 'Quant'
    file=folder/f'Neovrix_{model}_{n}_{status}.csv'
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path=Path(temp)/file.name
        table.to_csv(path,index=False,float_format='%.12f')
        verify(pd.read_csv(path),ref)
        path.replace(file)
    receipt=dict(model=model,round=int(n),date=str(stamp),rows=len(table),last_label=cut,status=status,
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
    parser.add_argument('--expanded-dir',type=Path,help='扩展模型训练结果目录')
    args=parser.parse_args()
    run(args.replay,args.allow_late,args.expanded_dir)
