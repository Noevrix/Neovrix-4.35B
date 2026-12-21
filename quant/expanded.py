"""使用早期验证周选择扩展模型的融合比例，保留后续周用于复核。"""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from . import feedback as base

def batches(kind,cols):
    path=base.P/(kind+'.parquet')
    with base.pq.ParquetFile(path) as f:
        for b in f.iter_batches(batch_size=16384,columns=['date','data_type',base.TARGET,base.T20,*cols],use_threads=False):
            t=b.to_pandas(use_threads=False)
            t=t.loc[t.data_type.eq(kind)&t[base.TARGET].notna()&t[base.T20].notna()]
            if len(t):yield t

def network(n):
    return nn.Sequential(nn.Dropout(.18),nn.Linear(n,128),nn.LayerNorm(128),nn.SiLU(),
                         nn.Dropout(.35),nn.Linear(128,2))

def fit(cols,dest):
    rng=np.random.default_rng(3112)
    torch.manual_seed(3112)
    # 每个训练日随机抽取约四分之一股票，降低内存开销。
    samples={}
    for j,t in enumerate(batches('train',cols)):
        if j%60==0:print('读取训练批次',j,flush=True)
        a=t[(t.date>='2008')&(t.date<'2018-09-01')&(rng.random(len(t))<.25)]
        if not len(a):continue
        x=a[cols].fillna(2).to_numpy(np.int8)
        assert x.min()>=0 and x.max()<=4
        y=a[[base.TARGET,base.T20]].to_numpy(np.float32)
        for day,i in a.groupby('date').indices.items():
            samples.setdefault(day,[]).append((x[i],y[i]))
    if not samples or max(samples)>='2018-09-01':raise ValueError('训练时间越界')
    bank=[]
    cov=np.zeros((len(cols),len(cols)))
    xy=np.zeros((len(cols),2))
    for day in sorted(samples):
        a,b=map(np.vstack,zip(*samples.pop(day)))
        bank.append((torch.from_numpy(a),torch.from_numpy(b)))
        x=a.astype(np.float32)*.5-1
        x-=x.mean(0)
        cov+=x.T@x/len(x)
        xy+=x.T@(b-b.mean(0))/len(x)
    beta=np.linalg.solve(cov+len(bank)*.10*np.eye(len(cols)),xy)
    nets=[]
    for seed in [31,3101]:
        torch.manual_seed(seed)
        m=network(len(cols))
        opt=torch.optim.AdamW(m.parameters(),lr=.0012,weight_decay=.08)
        for epoch in range(5):
            scores=[]
            for j in rng.permutation(len(bank)):
                x,y=bank[j]
                z=m(x.float()*.5-1)
                z=z-z.mean(0)
                y=y-y.mean(0)
                corr=(z*y).sum(0)/(z.norm(dim=0)*y.norm(dim=0)).clamp_min(.0001)
                loss=-.65*corr[0]-.35*corr[1]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                scores.append(-loss.item())
            print(seed,epoch,np.mean(scores),flush=True)
        nets.append(m.state_dict())
    torch.save(dict(cols=cols,nets=nets,beta=torch.from_numpy(beta),weeks=len(bank),rows=sum(len(x) for x,y in bank)),dest/'expanded.pt')

def predictor(dest):
    d=torch.load(dest/'expanded.pt',map_location='cpu',weights_only=True)
    nets=[]
    for w in d['nets']:
        m=network(len(d['cols']))
        m.load_state_dict(w)
        nets.append(m.eval())
    @torch.inference_mode()
    def infer(x):
        a=np.mean([m(torch.from_numpy(x)).numpy() for m in nets],axis=0)
        return a,x@d['beta'].numpy()
    return d['cols'],infer

def extra(x,a,b):
    norm=base.normal
    raw=.50*norm(a[:,0])+.20*norm(a[:,1])+.20*norm(b[:,0])+.10*norm(b[:,1])
    xc=x-x.mean(0)
    # 用按特征方差缩放的暴露做部分校正。
    exposure=xc.T@raw/(np.sum(xc**2,axis=0)+30)
    risk=xc@exposure
    return norm(raw-.28*risk/(np.std(risk)+1e-8))

def blend(z,e,w):
    return (1-w)*base.normal(z)+w*e

def run(dest,train=True):
    torch.set_num_threads(3)
    dest.mkdir(exist_ok=True,parents=True)
    info=json.loads((base.P/'features.json').read_text('utf8'))
    cols=[c for c in info['feature_sets']['all'] if c not in info['feature_sets']['signals']]
    if not cols or 'feature_country' in cols or len(set(cols))!=len(cols):
        raise ValueError('无可用离散字段')
    if train and (dest/'expanded.pt').exists():
        raise FileExistsError('已有扩展模型，请为新实验使用另一目录。')
    if train:fit(cols,dest)
    cols,infer=predictor(dest)
    old=json.loads((base.OUT/'fit.json').read_text('utf8'))['cols']
    idx=[cols.index(c) for c in old]
    hist=pd.read_csv(base.OUT/'逐期验证.csv')
    ref=hist.set_index('日期')
    original=base.evaluator(old)
    records=[]
    weights=[0,.1,.2,.35,.5]
    def score(df):
        if not len(df):return
        x=base.features(df,cols)
        small=np.ascontiguousarray(x[:,idx])
        m=original(small)
        a,b=infer(x)
        for day,i in df.groupby('date').indices.items():
            y=df.iloc[i][base.TARGET].to_numpy()
            w,cut,_=base.weights(day,hist.values.tolist())
            z=base.bydate(small[i],m[i],w)[:,4]
            e=extra(x[i],a[i],b[i])
            scores=[base.corr(blend(z,e,u),y) for u in weights]
            if abs(scores[0]-ref.loc[day,'60日_四代滚动'])>5e-5:raise ValueError(day)
            records.append([day,len(y),*scores])
    tail=None
    for j,t in enumerate(batches('validation',cols)):
        if tail is not None:t=pd.concat([tail,t],ignore_index=True)
        mask=t.date==t.date.max()
        tail=t[mask].copy()
        score(t[~mask])
        if j%30==0:print('验证周数',len(records),flush=True)
    score(tail)
    table=pd.DataFrame(records,columns=['date','rows',*weights])
    assert table.date.tolist()==hist['日期'].tolist()
    # 选择期和复核期之间留出超过 112 天。
    dev=table[table.date<'2023-09-01']
    if dev.empty or not (table.date>='2024').any():
        raise ValueError('快照未覆盖历史选择期和复核期')
    selected=float(dev[weights].mean().idxmax())
    hold=table[table.date>='2024'].copy()
    gap=hold[selected]-hold[0]
    table.to_csv(dest/'weekly.csv',index=False)
    report=dict(weight=selected,dev=dev[weights].mean().tolist(),weights=weights,
       weeks=len(hold),rows=int(hold.rows.sum()),baseline=float(hold[0].mean()),candidate=float(hold[selected].mean()),
       delta=list(map(float,base.metrics(gap))),wins=int((gap>0).sum()),yearly=gap.groupby(hold.date.str[:4]).mean().to_dict(),
       sha=base.sha(dest/'expanded.pt'))
    (dest/'result.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report)
if __name__=='__main__':
    with threadpool_limits(limits=3):run(base.ROOT/'private_experiment')
