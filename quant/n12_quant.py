"""Fourth-generation weekly network and lagged out-of-sample combination."""
from .n9_quant import *
from .n9_quant import OUT as TWO,evaluator as previous,bydate as second
from .n11_quant import OUT as THREE, evaluator as prior,bydate as third
OUT=TWO.parent.parent/'第四代'/str(SNAPSHOT)
OUT.mkdir(exist_ok=True,parents=True)
SEED=121420
NAMES=['二代半中性','三代半中性','近期网络','四代固定','四代滚动']
def neural():
    return nn.Sequential(nn.Linear(350,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.3),nn.Linear(128,48),nn.SiLU(),nn.Linear(48,2))
def fit(cols,dates):
    if (OUT/'fit.json').exists():return
    rng=np.random.default_rng(SEED)
    byweek={}
    for b in blocks9(P/'train.parquet','train',dates.index,cols):
        for day,g in b.groupby('date'):
            byweek.setdefault(day,[]).append((g[cols].fillna(2).to_numpy(np.int8),g[[TARGET,T20]].to_numpy(np.float32)))
    assert set(byweek)==set(dates.index)
    bank=[]
    for day in dates.index:
        x,y=map(np.vstack,zip(*byweek.pop(day)))
        assert len(y)==dates[day] and x.min()>=0 and x.max()<=4
        bank.append((torch.from_numpy(x),torch.from_numpy(y)))
    print('training',len(bank),int(dates.sum()),flush=True)
    net=neural()
    opt=torch.optim.AdamW(net.parameters(),lr=.00125,weight_decay=.08)
    hist=[]
    for epoch in range(5):
        losses=[]
        for i in rng.permutation(len(bank)):
            x,y=bank[i]
            ix=torch.randperm(len(x))[:2048]
            p=net(torch.nn.functional.dropout(x[ix].float()*.5-1.,p=.10,training=True))
            z=y[ix]
            p=p-p.mean(0)
            z=z-z.mean(0)
            cc=(p*z).sum(0)/(p.norm(dim=0)*z.norm(dim=0)).clamp_min(.0001)
            loss=-.6*cc[0]-.4*cc[1]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.item())
        hist.append(float(-np.mean(losses)))
        print(epoch,hist[-1],flush=True)
    torch.save(net.state_dict(),OUT/'weekly.pt')
    (OUT/'fit.json').write_text(json.dumps(dict(cols=cols,seed=SEED,first=dates.index[0],last=dates.index[-1],weeks=len(bank),rows=int(dates.sum()),corr=hist),indent=1),'utf8')
def evaluator(cols):
    old=prior(cols)
    net=neural()
    net.load_state_dict(torch.load(OUT/'weekly.pt',map_location='cpu',weights_only=True))
    net.eval()
    @torch.inference_mode()
    def infer(x):
        return np.column_stack([old(x),net(torch.from_numpy(x)).numpy()])
    return infer

def weights(day,past):
    # Weekly 60-trading-day outcomes remain quarantined for 112 calendar days.
    eligible=[r for r in past if (pd.Timestamp(day)-pd.Timestamp(r[0])).days>112][-78:]
    prior=np.array([.30,.45,.25])
    if len(eligible)<26:return prior,None,0
    a=np.asarray([r[2:5] for r in eligible])
    exp=np.exp((a.mean(0)-a.mean())*55)
    return .5*prior+.5*exp/exp.sum(),eligible[-1][0],len(a)
def bydate(x,m,w):
    v=third(x,m[:,:8])
    weekly=.6*normal(m[:,8])+.4*normal(m[:,9])
    xx=x.astype(np.float64);xx-=xx.mean(axis=0)
    beta=np.linalg.solve(xx.T@xx+10*np.eye(x.shape[1]),xx.T@weekly)
    weekly-=.5*(xx@beta)
    z=np.column_stack([normal(t) for t in (v[:,1],v[:,4],weekly)])
    return np.column_stack([z,z@np.array([.30,.45,.25]),z@w])
def live(p,folder,cols):
    ref=pd.read_csv(p/'live_example_preds.csv',usecols=['numerai_ticker'])
    t=pd.read_parquet(p/'live.parquet',columns=['date','numerai_ticker',*cols]).set_index('numerai_ticker')
    assert set(ref.numerai_ticker)==set(t.index) and t.index.is_unique and t.date.nunique()==1
    x=features(t.loc[ref.numerai_ticker],cols)
    past=pd.read_csv(OUT/'逐期验证.csv').values.tolist()
    w,date,n=weights(str(t.date.iloc[0]),past)
    print('latest weights',w,date,n)
    m=bydate(x,evaluator(cols)(x),w)
    (folder/'最新权重.json').write_text(json.dumps(dict(weights=w.tolist(),last=date,n=n)),encoding='utf8')
    for j,key in [(3,'prediction'),(4,'neutral')]:
        table=ref.copy()
        table['prediction']=pct(m[:,j])
        path=folder/(key+'_'+p.name+'.csv')
        table.to_csv(path,index=False,float_format='%.12f')
        assert np.allclose(check_csv(path,ref,'prediction'),table.prediction.values,atol=1.e-11,rtol=0.)
    return str(t.date.iloc[0]),len(t)
@threadpool_limits.wrap(limits=2)
def run12():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    info=json.loads((P/'features.json').read_text('utf8'))
    cols=[v for v in info['feature_sets']['medium'] if v!='feature_country']
    assert len(cols)==350
    dates=calendar(P/'train.parquet','train')
    va=calendar(P/'validation.parquet','validation')
    dates=dates[pd.to_datetime(dates.index)+pd.Timedelta(days=100)<pd.Timestamp(va.index[0])].iloc[::1]
    dates=dates[dates.index>="2012"]
    fit(cols,dates)
    assert json.loads((OUT/'fit.json').read_text('utf8'))['cols']==cols
    infer=evaluator(cols)
    # Only retain a single validation batch and the last incomplete weekly cross-section.
    tail=None
    records=[];history=[]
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
            w,cut,num=weights(day,records)
            history.append([day,cut,num,*w])
            z=bydate(f,m[ix],w)
            records.append([day,len(ix),*[corr(v,g) for g in y.T for v in z.T]])
            for j in [1,2,4]:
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
    pd.DataFrame(history,columns=['日期','最近采用标签日','期数','二代','三代','近期网络']).to_csv(OUT/'逐期权重.csv',encoding='utf-8-sig',index=False)
    old=pd.read_csv(THREE/'逐期验证.csv',index_col=0)
    assert old.index.equals(table.index) and np.allclose(old["60日_三代半中性"],table["60日_三代半中性"],atol=5.e-5)
    print('baseline error',abs(table.iloc[:,1]-old['60日_二代半中性']).max(),flush=True)
    assert abs(table.iloc[:,1]-old['60日_二代半中性']).max()<5.e-5
    table.to_csv(OUT/'逐期验证.csv',encoding='utf-8-sig')
    risk=pd.DataFrame(risks,columns=['日期','模型','最高绝对暴露','均方根暴露','最大暴露特征'])
    risk.to_csv(OUT/'特征暴露.csv',index=False,encoding='utf-8-sig')
    by=table.iloc[:,1:].groupby(table.index.str[:4]).mean()
    by.index.name='年份'
    by.to_csv(OUT/'分年验证.csv',encoding='utf-8-sig')
    stats=[]
    for name in table.columns[1:]:
        data=table[name]
        diff=data-table[name[:4]+NAMES[1]]
        stats.append([name,*metrics(data),*np.array(metrics(diff))[[0,3,4]]])
    summary=pd.DataFrame(stats,columns=['模型','平均相关性','逐期标准差','正相关比例','区间下限','区间上限','比三代半中性增量','增量下限','增量上限']).set_index('模型')
    summary.to_csv(OUT/'验证对照.csv',encoding='utf-8-sig')
    print(summary.round(6).to_string(),flush=True)
    dt,size=live(P,OUT,cols)
    (OUT/'run.json').write_text(json.dumps(dict(snapshot=SNAPSHOT,date=dt,rows=size,validation_rows=int(va.sum()),periods=len(table),
        targets=[TARGET,T20],submitted=False,weights=[.30,.45,.25],files={f.name:sha(f) for f in OUT.iterdir() if f.suffix in ('.pt','.txt','.csv')}),indent=1),'utf8')
    print('verified',dt,size)
if __name__=='__main__':run12()
