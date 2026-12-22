"""用未参加当前折训练及检索的样本学习每次修正带来的对数损失变化。"""
import torch
import torch.nn.functional as F
from recurrent import mean,train

def describe(before,after,tree,gains,k,step,votes):
    a,b=before.softmax(1),after.softmax(1)
    p,q=a.topk(2).values,b.topk(2).values
    u,v=a.argmax(1),b.argmax(1)
    axis=torch.arange(len(a))
    delta=after-before
    return torch.stack([p[:,0],p[:,0]-p[:,1],q[:,0]-q[:,1],delta.std(1),
        delta[axis,u]-delta.mean(1),delta[axis,v]-delta.mean(1),(u!=v).float(),
        (tree.argmax(1)==u).float(),(tree.argmax(1)==v).float(),gains[:,k],
        (votes==u).float().mean(0),(votes==v).float().mean(0),
        a.new_full((len(a),),k),a.new_full((len(a),),step)],1)

@torch.inference_mode()
def samples(nets,x,t,y):
    hs,starts=map(list,zip(*(m.begin(x) for m in nets)))
    origin=.75*mean(starts)+.25*t
    records=[]
    def propose(states,before,k,step):
        updated,res=map(list,zip(*(m.review(x,h,k) for h,m in zip(states,nets))))
        after=origin+mean(res)
        gains=mean([m.values(h,before) for m,h in zip(nets,states)])
        votes=torch.stack([(origin+d).argmax(1) for d in res])
        features=describe(before,after,t,gains,k,step,votes)
        gain=F.cross_entropy(before,y,reduction='none')-F.cross_entropy(after,y,reduction='none')
        records.append(torch.cat([features,gain[:,None]],1))
        return updated,after
    for k in (0,1):
        h,z=propose(hs,origin,k,0)
        propose(h,z,1-k,1)
    return torch.cat(records)

def fold_examples(raw,labels,mask):
    tree,mu,std,nets=train(raw,labels,None,fold_mask=mask)
    x=((torch.from_numpy(raw[~mask])-mu)/std).clamp(-4,4)
    t=torch.tensor(tree.predict(raw[~mask].reshape(-1,435),raw_score=True,num_threads=2).reshape(-1,4),dtype=torch.float32)
    y=torch.from_numpy(labels[~mask].argmax(1))
    return samples(nets,x,t,y)

def fit_verifier(examples):
    x,y=examples[:,:-1].double(),examples[:,-1].double()
    mu=x.mean(0)
    std=x.std(0).clamp_min(1e-5)
    z=((x-mu)/std).clamp(-5,5)
    # 对每个动作进行有正则化的线性收益估计，保留零为接受阈值。
    coef=torch.linalg.solve(z.T@z+len(x)*.01*torch.eye(z.shape[1],dtype=z.dtype),z.T@(y-y.mean()))
    return dict(mu=mu.float(),std=std.float(),coef=coef.float(),bias=y.mean().float())

def approve(cfg,features):
    v=((features-cfg['mu'])/cfg['std']).clamp(-5,5)
    return v@cfg['coef']+cfg['bias']>0

def features_for_fold(data,n,k):
    """按规范化题干分组，将当前折的同题解析一并移出索引。"""
    import hashlib
    import numpy as np
    from evidence import Index,clean
    keys=[clean(r[0]) for r in data[:n]]
    groups=np.array([int(hashlib.sha256(s.encode()).hexdigest()[:12],16)%3 for s in keys])
    excluded={keys[i] for i in np.flatnonzero(groups==k)}
    docs=[r for r in data if clean(r[0]) not in excluded]
    if not excluded or not docs or np.all(groups==k):raise ValueError('题干分组不足')
    index=Index(docs)
    x=index.features([r[:2] for r in data[:n]])
    return x,groups,np.array([r[2] for r in data[:n]])

def calibrate(data,n,folder):
    parts=[]
    for k in range(3):
        x,groups,y=features_for_fold(data,n,k)
        parts.append(fold_examples(x,y,groups!=k))
    torch.save(fit_verifier(torch.cat(parts)),folder/'verifier.pt')
