"""Second-generation weekly models. Archived Numerai v6 only, offline comparison and replay."""
from .n8_quant import *
import lightgbm as lgb
import gc
P=ROOT/'data'/'numerai8'/str(SNAPSHOT)
BASE=ROOT/'交付'/'Neovrix Quant'/str(SNAPSHOT)
OUT=BASE.parent/'第二代'/str(SNAPSHOT)
OUT.mkdir(exist_ok=True,parents=True)
T20='target_jupiter_20'
SEED=91420
NAMES=['一代混合','残差网络60','树模型60','残差网络20','树模型20','二代混合','二代半中性']
class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(nn.Linear(350,96),nn.SiLU())
        self.res=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Dropout(.3),nn.Linear(96,96))
        self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,2))
    def forward(self,x):
        z=self.first(x)
        return self.head(z+self.res(z))
def normal(a):
    return ndtri((rankdata(a,method='average')-.5)/len(a))
def combine(x,m):
    r=np.column_stack([normal(v) for v in m.T])
    # Weights and degree of neutralization fixed before scoring.
    mix=r@np.array([.3,.25,.25,.10,.10])
    xx=x.astype(np.float64)
    xx-=xx.mean(axis=0)
    coef=np.linalg.solve(xx.T@xx+np.eye(x.shape[1])*10,xx.T@mix)
    return np.column_stack([m,mix,mix-.5*(xx@coef)])
def blocks9(p,kind,dates,cols):
    with pq.ParquetFile(p) as f:
        for b in f.iter_batches(batch_size=65536,columns=['date','data_type',TARGET,T20,*cols],use_threads=False):
            t=b.to_pandas(use_threads=False)
            t=t.loc[t.data_type.eq(kind)&t.date.isin(dates)&t[TARGET].notna()&t[T20].notna()]
            if len(t):yield t
def fit(cols,dates):
    if (OUT/'fit.json').exists():return
    rng=np.random.default_rng(SEED)
    X=np.empty((int(dates.sum()),len(cols)),np.int8)
    Y=np.empty((len(X),2),np.float32)
    pos=0
    for b in blocks9(P/'train.parquet','train',dates.index,cols):
        end=pos+len(b)
        X[pos:end]=b[cols].fillna(2).to_numpy(np.int8)
        Y[pos:end]=b[[TARGET,T20]].to_numpy(np.float32)-.5
        pos=end
    assert pos==len(X) and X.min()>=0 and X.max()<=4
    print('rows',pos,flush=True)
    tx=torch.from_numpy(X)
    ty=torch.from_numpy(Y)
    net=Dual()
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.08)
    hist=[]
    for epoch in range(4):
        net.train()
        sq=0.
        for ix in torch.randperm(len(X)).split(4096):
            opt.zero_grad(set_to_none=True)
            out=net(tx[ix].float()*.5-1.)
            loss=(out-ty[ix]).square().mean()
            loss.backward()
            opt.step()
            sq+=loss.item()*len(ix)
        hist.append(sq/len(X))
        print('network',epoch,hist[-1],flush=True)
    torch.save(net.state_dict(),OUT/'dual.pt')
    del tx,ty,net,opt
    # Regular subsample fixed by seed before validation; cap temporary memory for histogram construction.
    sel=rng.permutation(len(X))[:480000]
    subset=X[sel].astype(np.float32)
    del X
    gc.collect()
    for j,key in enumerate(['tree60','tree20']):
        ds=lgb.Dataset(subset,label=Y[sel,j],params={'max_bin':7})
        tree=lgb.train(dict(objective='regression',num_leaves=15,min_data_in_leaf=2800,feature_fraction=.26,
            bagging_fraction=.7,bagging_freq=1,learning_rate=.032,num_threads=3,verbosity=-1,seed=SEED,
            deterministic=True,force_col_wise=True,max_bin=7),ds,num_boost_round=160)
        (OUT/(key+'.txt')).write_text(tree.model_to_string(),'utf8')
        del ds,tree
        gc.collect()
        print(key,'saved',flush=True)
    (OUT/'fit.json').write_text(json.dumps(dict(cols=cols,rows=pos,first=str(dates.index[0]),last=str(dates.index[-1]),epochs=hist,seed=SEED,trees=len(sel)),indent=1),'utf8')
def evaluator(cols):
    old=json.loads((BASE/'run.json').read_text('utf8'))
    indices=[cols.index(k) for k in old['features']]
    net=Dual()
    net.load_state_dict(torch.load(OUT/'dual.pt',map_location='cpu',weights_only=True))
    net.eval()
    trees=[lgb.Booster(model_str=(OUT/(s+'.txt')).read_text('utf8')) for s in ['tree60','tree20']]
    prior=network(100)
    prior.load_state_dict(torch.load(BASE/'network.pt',map_location='cpu',weights_only=True))
    prior.eval()
    beta=np.load(BASE/'beta.npy')
    @torch.inference_mode()
    def infer(x):
        oldx=np.ascontiguousarray(x[:,indices])
        a=oldx@beta
        b=prior(torch.from_numpy(oldx))[:,0].numpy()
        m=net(torch.from_numpy(x)).numpy()
        return np.column_stack([a,b,m[:,0],trees[0].predict(x*2+2,num_threads=3),m[:,1],trees[1].predict(x*2+2,num_threads=3)])
    return infer
def bydate(x,m):
    return combine(x,np.column_stack([signal(m[:,0],m[:,1]),m[:,2:]]))
def live(p,folder,cols):
    ref=pd.read_csv(p/'live_example_preds.csv',usecols=['numerai_ticker'])
    t=pd.read_parquet(p/'live.parquet',columns=['date','numerai_ticker',*cols]).set_index('numerai_ticker')
    assert set(ref.numerai_ticker)==set(t.index) and t.index.is_unique and t.date.nunique()==1
    x=features(t.loc[ref.numerai_ticker],cols)
    m=bydate(x,evaluator(cols)(x))
    for j,key in [(5,'prediction'),(6,'neutral')]:
        table=ref.copy()
        table['prediction']=pct(m[:,j])
        path=folder/(key+'_'+p.name+'.csv')
        table.to_csv(path,index=False,float_format='%.12f')
        assert np.allclose(check_csv(path,ref,'prediction'),table.prediction.values,atol=1.e-11,rtol=0.)
    return str(t.date.iloc[0]),len(t)
@threadpool_limits.wrap(limits=2)
def run9():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    info=json.loads((P/'features.json').read_text('utf8'))
    cols=[v for v in info['feature_sets']['medium'] if v!='feature_country']
    assert len(cols)==350
    dates=calendar(P/'train.parquet','train')
    va=calendar(P/'validation.parquet','validation')
    dates=dates[pd.to_datetime(dates.index)+pd.Timedelta(days=100)<pd.Timestamp(va.index[0])].iloc[::4]
    fit(cols,dates)
    assert json.loads((OUT/'fit.json').read_text('utf8'))['cols']==cols
    infer=evaluator(cols)
    # Only retain a single validation batch and the last incomplete weekly cross-section.
    tail=None
    records=[]
    risks=[]
    last=''
    def score(df):
        nonlocal last
        if not len(df):return
        x=features(df,cols)
        m=infer(x)
        for day,ix in df.groupby('date',sort=True).indices.items():
            assert day>last
            last=day
            f=x[ix];y=df.iloc[ix][[TARGET,T20]].values
            z=bydate(f,m[ix])
            records.append([day,len(ix),*[corr(v,g) for g in y.T for v in z.T]])
            for j in [0,5,6]:
                w=normal(z[:,j])
                a=f-f.mean(axis=0)
                risk=np.abs(a.T@w)/(np.sqrt((a*a).sum(0)*(w@w))+1e-10)
                risks.append([day,NAMES[j],risk.max(),np.sqrt(np.mean(risk**2)),cols[int(risk.argmax())]])
    for b in blocks9(P/'validation.parquet','validation',va.index,cols):
        if tail is not None:b=pd.concat([tail,b],ignore_index=True)
        end=b.date.max()
        tail=b.loc[b.date==end].copy()
        score(b.loc[b.date!=end])
        if len(records)%50<10:print('validation',len(records),flush=True)
    score(tail)
    table=pd.DataFrame(records,columns=['日期','股票数',*[f'{h}日_{k}' for h in (60,20) for k in NAMES]]).set_index('日期')
    assert len(table)==len(va) and table['股票数'].sum()==va.sum()
    old=pd.read_csv(BASE/'逐期验证.csv',index_col=0)
    assert old.index.equals(table.index)
    print('baseline error',abs(table.iloc[:,1]-old['等权混合']).max(),flush=True)
    assert abs(table.iloc[:,1]-old['等权混合']).max()<5.e-5
    table.to_csv(OUT/'逐期验证.csv',encoding='utf-8-sig')
    risk=pd.DataFrame(risks,columns=['日期','模型','最高绝对暴露','均方根暴露','最大暴露特征'])
    risk.to_csv(OUT/'特征暴露.csv',index=False,encoding='utf-8-sig')
    by=table.iloc[:,1:].groupby(table.index.str[:4]).mean()
    by.index.name='年份'
    by.to_csv(OUT/'分年验证.csv',encoding='utf-8-sig')
    stats=[]
    for name in table.columns[1:]:
        data=table[name]
        diff=data-table[name[:4]+NAMES[0]]
        stats.append([name,*metrics(data),*np.array(metrics(diff))[[0,3,4]]])
    summary=pd.DataFrame(stats,columns=['模型','平均相关性','逐期标准差','正相关比例','区间下限','区间上限','比一代增量','增量下限','增量上限']).set_index('模型')
    summary.to_csv(OUT/'验证对照.csv',encoding='utf-8-sig')
    print(summary.round(6).to_string(),flush=True)
    dt,size=live(P,OUT,cols)
    (OUT/'run.json').write_text(json.dumps(dict(snapshot=SNAPSHOT,date=dt,rows=size,validation_rows=int(va.sum()),periods=len(table),
        targets=[TARGET,T20],submitted=False,weights=[.3,.25,.25,.1,.1],files={f.name:sha(f) for f in OUT.iterdir() if f.suffix in ('.pt','.txt','.csv')}),indent=1),'utf8')
    print('verified',dt,size)
if __name__=='__main__':run9()
