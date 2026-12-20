"""Neovrix Quant. Local baseline for Numerai Classic v6.0. No external writes."""
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq,torch,json,sys,hashlib
from torch import nn
from scipy.special import ndtri
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import os
ROOT=Path(os.environ.get('NEOVRIX_HOME',Path(__file__).resolve().parents[1]/'private')).resolve()
SNAPSHOT=int(os.environ.get('NEOVRIX_SNAPSHOT','1420'))
if not __debug__:raise RuntimeError('Run without -O to preserve training checks')
TARGET='target_jupiter_60'
MODELS=['线性','神经网络','等权混合']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pct(x):
    return rankdata(x,method='average')/len(x)
def signal(a,b):
    # Average Gaussian ranks, with interior quantiles to avoid infinite tails.
    def gaussian(x):return ndtri((rankdata(x,method='average')-.5)/len(x))
    return (gaussian(a)+gaussian(b))*.5
def corr(pred,y):
    # Numerai CORR, average rank, Gaussian percentiles and signed powers.
    assert len(pred)==len(y) and len(pred)>1
    x=ndtri((rankdata(pred,method='average')-.5)/len(y))
    z=np.asarray(y,dtype=np.float64)
    z=z-z.mean()
    def power(v):return np.sign(v)*np.abs(v)**1.5
    return float(np.corrcoef(power(x),power(z))[0,1])
def calendar(p,kind):
    df=pd.read_parquet(p,columns=['date','data_type',TARGET])
    assert df.date.notna().all()
    v=df.loc[df.data_type.eq(kind)&df[TARGET].notna()].groupby('date').size()
    print(kind,'rows',len(df),'types',df.data_type.value_counts().to_dict(),'labelled',len(v),v.index[0],v.index[-1],flush=True)
    return v
def blocks(p,kind,used,cols):
    with pq.ParquetFile(p) as f:
        for b in f.iter_batches(batch_size=65536,columns=['date','data_type',TARGET,'numerai_ticker',*cols],use_threads=False):
            t=b.to_pandas(use_threads=False)
            t=t.loc[t.data_type.eq(kind)&t.date.isin(used)&t[TARGET].notna()]
            if len(t):yield t
def features(t,cols):
    a=t[cols].to_numpy(dtype=np.float32,copy=True)
    a=np.nan_to_num(a,nan=2.0)
    assert a.min()>=0 and a.max()<=4
    return np.ascontiguousarray((a-2)/2)
def network(d):
    return nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Dropout(.15),nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
def metrics(t):
    x=t.to_numpy()
    m=x.mean()
    rng=np.random.default_rng(81420)
    # Circular blocks of 16 weekly dates, to allow for overlapping 60-day labels.
    means=[]
    for _ in range(3000):
        pos=(rng.integers(len(x),size=(len(x)+15)//16)[:,None]+np.arange(16))%len(x)
        means.append(x[pos.ravel()[:len(x)]].mean())
    return [m,x.std(ddof=1),(x>0).mean(),*np.quantile(means,[.025,.975])]
def check_csv(path,ref,header):
    a=pd.read_csv(path)
    assert list(a.columns)==['numerai_ticker',header]
    assert a.numerai_ticker.equals(ref.numerai_ticker) and a.numerai_ticker.is_unique
    assert a[header].between(0,1).all() and a[header].nunique()>len(ref)*.95
    return a[header].values
@threadpool_limits.wrap(limits=2)
def run(rnd):
    torch.manual_seed(81420)
    torch.set_num_threads(3)
    p=ROOT/'data'/'numerai8'/str(rnd)
    out=ROOT/'交付'/'Neovrix Quant'/str(rnd)
    out.mkdir(exist_ok=True,parents=True)
    info=json.loads((p/'features.json').read_text('utf8'))
    cols=[v for v in info['feature_sets']['small'] if v not in info['feature_sets']['signals']]
    assert len(cols)==100 and TARGET in info['targets']
    tr=p/'train.parquet';va=p/'validation.parquet'
    tr_dates=calendar(tr,'train')
    va_dates=calendar(va,'validation')
    # Predefined sampling, no tuning on validation. 100 calendar days between observations.
    dates=tr_dates[pd.to_datetime(tr_dates.index)+pd.Timedelta(days=100)<pd.Timestamp(va_dates.index[0])].iloc[::4]
    assert pd.Timestamp(dates.index[-1])+pd.Timedelta(days=100)<pd.Timestamp(va_dates.index[0])
    x=np.empty((int(dates.sum()),len(cols)),np.float32)
    y=np.empty(len(x),np.float32)
    cursor=0
    for t in blocks(tr,'train',dates.index,cols):
        end=cursor+len(t)
        x[cursor:end]=features(t,cols)
        y[cursor:end]=t[TARGET].to_numpy()-.5
        cursor=end
    assert cursor==len(x) and np.isfinite(y).all()
    print('training',len(x),len(dates),dates.index[0],dates.index[-1],flush=True)
    beta=np.linalg.solve((x.T@x).astype(float)+len(x)*.04*np.eye(x.shape[1]),x.T@y)
    net=network(len(cols))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03)
    tx,ty=torch.from_numpy(x),torch.from_numpy(y)
    history=[]
    for epoch in range(3):
        net.train()
        sq=0.
        for idx in torch.randperm(len(x)).split(4096):
            opt.zero_grad(set_to_none=True)
            loss=(net(tx[idx])[:,0]-ty[idx]).square().mean()
            loss.backward()
            opt.step()
            sq+=loss.item()*len(idx)
        history.append(sq/len(tx))
        print(epoch+1,history[-1],flush=True)
    del tx,ty,x,y
    torch.save(net.state_dict(),out/'network.pt')
    np.save(out/'beta.npy',beta)
    net.eval()
    @torch.inference_mode()
    def infer(t):
        f=features(t,cols)
        return f@beta,net(torch.from_numpy(f))[:,0].numpy()
    preds=[]
    for t in blocks(va,'validation',va_dates.index,cols):
        r=t[['date','numerai_ticker',TARGET]].copy()
        r['a'],r['b']=infer(t)
        preds.append(r)
    table=pd.concat(preds,ignore_index=True)
    assert len(table)==va_dates.sum() and not table.duplicated(['date','numerai_ticker']).any()
    assert np.isfinite(table[['a','b',TARGET]].values).all()
    scores=[]
    for dt,g in table.groupby('date'):
        a,b,v=g.a.values,g.b.values,g[TARGET].values
        scores.append([dt,len(g),corr(a,v),corr(b,v),corr(signal(a,b),v)])
    daily=pd.DataFrame(scores,columns=['日期','股票数',*MODELS]).set_index('日期')
    assert len(daily)==len(va_dates) and np.isfinite(daily.values).all()
    daily.to_csv(out/'逐期验证.csv',encoding='utf-8-sig')
    results=pd.DataFrame([[s,*metrics(daily[s])] for s in MODELS],columns=['模型','平均相关性','逐期标准差','正相关比例','区间下限','区间上限']).set_index('模型')
    results.to_csv(out/'验证对照.csv',encoding='utf-8-sig')
    print(results.round(6).to_string(),flush=True)
    ref=pd.read_csv(p/'live_example_preds.csv',usecols=['numerai_ticker'])
    live=pd.read_parquet(p/'live.parquet',columns=['numerai_ticker','date',*cols])
    assert live.numerai_ticker.is_unique and live.date.nunique()==1
    assert set(live.numerai_ticker)==set(ref.numerai_ticker) and len(ref)==len(live)
    live=live.set_index('numerai_ticker').loc[ref.numerai_ticker]
    assert pd.Timestamp(va_dates.index[-1])<pd.Timestamp(live.date.iloc[0])
    a,b=infer(live)
    values=pct(signal(a,b))
    # Keep a sample-header copy separate from the documented API CSV.
    for header,path in [('prediction',f'prediction_{rnd}.csv'),('signal',f'example_format_{rnd}.csv')]:
        t=ref.copy()
        t[header]=values
        t.to_csv(out/path,index=False,float_format='%.12f')
        assert np.allclose(check_csv(out/path,ref,header),values,atol=1.e-11,rtol=0.)
    cfg=dict(round=rnd,version='v6.0',source_live_date=str(live.date.iloc[0]),live_rows=len(live),features=cols,target=TARGET,
        train=[str(dates.index[0]),str(dates.index[-1]),len(dates),int(dates.sum())],
        validation=[str(va_dates.index[0]),str(va_dates.index[-1]),len(va_dates),len(table)],loss=history,
        source_hashes={f.name:sha(f) for f in p.iterdir() if f.is_file() and f.suffix in ('.csv','.parquet','.json')},
        submitted=False,model='average Gaussian ranks of ridge and MLP, re-ranked')
    (out/'run.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),'utf8')
    print('verified',rnd,len(live),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
