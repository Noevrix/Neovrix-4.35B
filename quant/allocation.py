"""按已到期的历史周评估扩展模型权重。默认参赛配置独立保留。"""
from .expanded import base,batches,predictor,extra,blend
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

def allocation(day,history):
    # 只根据已成熟的基线、扩展单模型两条相关性序列做收缩。
    recent=[x for x in history if (pd.Timestamp(day)-pd.Timestamp(x[0])).days>112][-78:]
    if len(recent)<26:return .5,None
    diff=np.array([r[2]-r[1] for r in recent])
    return float(.5+.35*np.tanh(diff.mean()/(diff.std()+1e-6)*3)),recent[-1][0]

def run(src,out):
    out.mkdir(exist_ok=True,parents=True)
    meta=json.loads((src/'result.json').read_text('utf8'))
    if base.sha(src/'expanded.pt')!=meta['sha'] or meta['weight']!=.5:
        raise ValueError('需要冻结的等权扩展组合')
    old=json.loads((base.OUT/'fit.json').read_text('utf8'))['cols']
    cols,infer=predictor(src)
    idx=[cols.index(c) for c in old]
    original=base.evaluator(old)
    past=pd.read_csv(base.OUT/'逐期验证.csv').values.tolist()
    rows=[]
    history=[]
    def score(df):
        if not len(df):return
        x=base.features(df,cols)
        small=np.ascontiguousarray(x[:,idx])
        m=original(small)
        a,b=infer(x)
        for day,i in df.groupby('date').indices.items():
            if history and day<=history[-1][0]:raise ValueError('日期顺序错误')
            w,cut=allocation(day,history)
            z=base.bydate(small[i],m[i],base.weights(day,past)[0])[:,4]
            e=extra(x[i],a[i],b[i])
            y=df.iloc[i][base.TARGET].to_numpy()
            history.append((day,base.corr(z,y),base.corr(e,y)))
            rows.append([day,len(y),w,cut,*[base.corr(blend(z,e,r),y) for r in (.5,.65,.8,1.,w)]])
    tail=None
    for j,t in enumerate(batches('validation',cols)):
        if tail is not None:t=pd.concat([tail,t],ignore_index=True)
        mask=t.date==t.date.max()
        tail=t[mask].copy()
        score(t[~mask])
        if j%45==0:print('weeks',len(rows),flush=True)
    score(tail)
    methods=['equal','65','80','solo','adaptive']
    table=pd.DataFrame(rows,columns=['date','rows','weight','cut',*methods])
    ref=pd.read_csv(src/'weekly.csv')
    if not (table.date.equals(ref.date) and table.rows.equals(ref.rows) and
            np.allclose(table.equal,ref['0.5'],atol=5e-5)):
        raise ValueError('基线复算失败')
    dev=table.loc[table.date<'2023-09-01',methods].mean()
    selected=dev.idxmax()
    hold=table[table.date>='2024']
    gap=hold[selected]-hold.equal
    report=dict(selected=selected,dev=dev.to_dict(),test=hold[methods].mean().to_dict(),
                weeks=len(hold),rows=int(hold.rows.sum()),wins=int((gap>0).sum()),
                delta=list(map(float,base.metrics(gap))),years=gap.groupby(hold.date.str[:4]).mean().to_dict())
    table.to_csv(out/'weekly.csv',index=False)
    (out/'result.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report)
if __name__=='__main__':
    base.torch.set_num_threads(2)
    with threadpool_limits(limits=2):run(base.ROOT/'private_experiment',base.ROOT/'allocation_experiment')
