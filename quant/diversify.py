"""用独立抽样训练两种期限的混合目标，逐周对照冻结组合。"""
from .expanded import base,batches,extra,predictor,blend
import numpy as np
import lightgbm as lgb
import pandas as pd
import json

def fit(cols,out):
    rng=np.random.default_rng(322)
    blocks=[]
    times=set()
    for j,t in enumerate(batches('train',cols)):
        a=t[(t.date>='2008')&(t.date<'2018-09-01')&(rng.random(len(t))<.15)]
        if len(a):
            x=base.features(a,cols)
            y=.7*a[base.TARGET]+.3*a[base.T20]
            y=(y-y.groupby(a.date).transform('mean')).to_numpy('f')
            blocks.append(((x*2).astype('int8'),y))
            times.update(a.date)
        if j%60==0:print('train',j)
    x,y=map(np.concatenate,zip(*blocks))
    del blocks
    print('samples',x.shape,len(times))
    params=dict(learning_rate=.045,num_leaves=15,min_data_in_leaf=500,max_bin=7,
                feature_fraction=.28,bagging_fraction=.80,bagging_freq=1,
                lambda_l2=20,num_threads=3,force_col_wise=True,verbosity=-1,seed=32)
    model=lgb.train(params,lgb.Dataset(x.astype('f')*.5,label=y),num_boost_round=250)
    (out/'tree.txt').write_text(model.model_to_string(),'utf8')
    return dict(rows=len(y),weeks=len(times),start=min(times),end=max(times))

def evaluate(src,out):
    out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((src/'result.json').read_text('utf8'))
    if base.sha(src/'expanded.pt')!=cfg['sha']:raise ValueError('原组合模型校验失败')
    cols,infer=predictor(src)
    if not (out/'training.json').exists():
        record=fit(cols,out)
        record.update(sha=base.sha(out/'tree.txt'),cols=cols)
        (out/'training.json').write_text(json.dumps(record),'utf8')
    rec=json.loads((out/'training.json').read_text('utf8'))
    if cols!=rec['cols'] or base.sha(out/'tree.txt')!=rec['sha']:raise ValueError('新增模型或特征变动')
    tree=lgb.Booster(model_str=(out/'tree.txt').read_text('utf8'))
    old=json.loads((base.OUT/'fit.json').read_text('utf8'))['cols']
    idx=[cols.index(c) for c in old]
    hist=pd.read_csv(base.OUT/'逐期验证.csv').values.tolist()
    original=base.evaluator(old)
    records=[]
    weights=[0,.1,.2,.3,.4]
    def score(df):
        if not len(df):return
        x=base.features(df,cols)
        small=np.ascontiguousarray(x[:,idx])
        m=original(small)
        a,b=infer(x)
        h=tree.predict(x,num_threads=3)
        for day,i in df.groupby('date').indices.items():
            y=df.iloc[i][base.TARGET].to_numpy()
            w,_,_=base.weights(day,hist)
            z=base.bydate(small[i],m[i],w)[:,4]
            e=extra(x[i],a[i],b[i])
            prior=blend(z,e,cfg['weight'])
            t=base.normal(h[i])
            records.append([day,len(y),base.corr(t,y),*[base.corr((1-u)*prior+u*t,y) for u in weights]])
    tail=None
    for j,t in enumerate(batches('validation',cols)):
        if tail is not None:t=pd.concat([tail,t],ignore_index=True)
        mask=t.date==t.date.max()
        tail=t[mask].copy()
        score(t[~mask])
        if j%30==0:print('weeks',len(records))
    score(tail)
    table=pd.DataFrame(records,columns=['date','rows','tree',*weights])
    ref=pd.read_csv(src/'weekly.csv')
    if not (table.date.equals(ref.date) and table.rows.equals(ref.rows)):
        raise ValueError('验证周或样本量与基准不符')
    if not np.allclose(table[0],ref[str(cfg['weight'])],atol=5e-5):
        raise ValueError('无法复现原组合的周度指标')
    dev=table.loc[table.date<'2023-09-01',weights].mean()
    selected=float(dev.idxmax())
    hold=table[table.date>='2024']
    gap=hold[selected]-hold[0]
    table.to_csv(out/'weekly.csv',index=False)
    report=dict(weight=selected,dev=dev.tolist(),weights=weights,weeks=len(hold),rows=int(hold.rows.sum()),
       baseline=float(hold[0].mean()),candidate=float(hold[selected].mean()),tree=float(hold.tree.mean()),
       delta=list(map(float,base.metrics(gap))),wins=int((gap>0).sum()),yearly=gap.groupby(hold.date.str[:4]).mean().to_dict())
    (out/'result.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    base.torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        evaluate(base.ROOT/'private_experiment',base.ROOT/'tree_experiment')
