"""四选一联合学习。共享特征只提取一次，按预测收益执行可选专家。"""
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import lightgbm as lgb

RADIUS=.6
def split_fields():
    # 原值、与均值之差、与最大值之差；每组 44 个措辞、75 个局部、26 个全库统计。
    return [[145*j+i for j in range(3) for i in range(lo,hi)] for lo,hi in [(0,44),(44,145)]]

class Reasoner(nn.Module):
    def __init__(self):
        super().__init__()
        self.fields=split_fields()
        self.start=nn.Sequential(nn.Dropout(.15),nn.Linear(435,96),nn.SiLU(),nn.Dropout(.25),nn.Linear(96,32),nn.SiLU())
        self.read=nn.Linear(32,1)
        self.experts=nn.ModuleList(nn.Sequential(nn.Dropout(.18),nn.Linear(len(f),64),nn.SiLU(),
                    nn.Dropout(.22),nn.Linear(64,32),nn.Tanh()) for f in self.fields)
        self.memory=nn.GRUCell(64,32)
        self.adjust=nn.Linear(32,1,bias=False)
        self.gain=nn.Sequential(nn.Linear(66,24),nn.SiLU(),nn.Linear(24,2))

    def begin(self,x):
        h=self.start(x)
        return h,self.read(h).squeeze(-1)

    def review(self,x,h,k):
        e=self.experts[k](x[:,:,self.fields[k]])
        shared=h.mean(1,keepdim=True).expand_as(h)
        state=self.memory(torch.cat([shared,e],-1).flatten(0,1),h.flatten(0,1)).view_as(h)
        return state,RADIUS*torch.tanh(self.adjust(state).squeeze(-1))

    def values(self,h,z):
        p=z.softmax(-1).topk(2).values
        return self.gain(torch.cat([h.mean(1),h.amax(1),p],1).detach())

    def objective(self,x,y):
        # 两种专家顺序都展开，用下一步的实际交叉熵改善监督收益头。
        h,o=self.begin(x)
        def cost(z):return F.cross_entropy(z,y,label_smoothing=.035,reduction='none')
        start=cost(o)
        gain=self.values(h,o)
        loss=start
        for k in range(2):
            a,r=self.review(x,h,k)
            first=cost(o+r)
            _,s=self.review(x,a,1-k)
            second=cost(o+s)
            more=self.values(a,o+r)[:,1-k]
            loss=loss+.25*(first+second)+3*((gain[:,k]-(start-first).detach()).square()+
                                               (more-(first-second).detach()).square())
        return loss.mean()

def mean(xs):
    return torch.stack(xs).mean(0)

@torch.inference_mode()
def route(nets,x,tree,weight=.75,cost=.0,early=True,mode='learned',verifier=None):
    """树与主干的联合分数为固定原点，修正绝不逐步累加。"""
    hs,starts=map(list,zip(*(m.begin(x) for m in nets)))
    o=weight*mean(starts)+(1-weight)*tree
    if not torch.isfinite(o).all():raise ValueError('无效的初始分数')
    top=o.topk(2).values
    safe=top[:,0]-top[:,1]>2*RADIUS+1e-5
    active=~safe if early else torch.ones_like(safe)
    trace=torch.zeros((len(x),2),dtype=torch.long,device=x.device)
    used=torch.zeros_like(trace,dtype=torch.bool)
    z=o.clone()
    for step in range(2):
        if mode=='base' or not active.any():break
        gains=mean([m.values(h,z) for m,h in zip(nets,hs)]).masked_fill(used,-torch.inf)
        val,which=gains.max(1)
        if mode=='learned':active=active & (val>cost)
        elif mode=='both':which.fill_(step)
        else:raise ValueError(mode)
        for k in (0,1):
            ids=torch.where(active & which.eq(k))[0]
            if len(ids)==0:continue
            trace[ids,step]=k+1
            used[ids,k]=True
            residuals=[]
            states=[]
            for m,h in zip(nets,hs):
                state,r=m.review(x[ids],h[ids],k)
                states.append(state)
                residuals.append(r)
            proposal=o[ids]+mean(residuals)
            if verifier is None:
                keep=torch.ones_like(ids,dtype=torch.bool)
            else:
                from verify_update import approve,describe
                votes=torch.stack([(o[ids]+r).argmax(1) for r in residuals])
                features=describe(z[ids],proposal,tree[ids],gains[ids],k,step,votes)
                keep=approve(verifier,features)
                trace[ids[~keep],step]=-(k+1)
            # 被拒绝的动作已消耗调用预算，但不改写任何选项记忆或分数。
            for h,state in zip(hs,states):h[ids[keep]]=state[keep]
            z[ids[keep]]=proposal[keep]
    return z,trace,safe

class Engine:
    def __init__(self,folder):
        d=torch.load(folder/'controller.pt',map_location='cpu',weights_only=True)
        self.nets=[]
        for state in d['nets']:
            m=Reasoner()
            m.load_state_dict(state)
            self.nets.append(m.eval())
        self.mu,self.std=d['mu'],d['std']
        self.cfg=d['cfg']
        if (folder/'verifier.pt').is_file():
            self.cfg={**self.cfg,'verifier':torch.load(folder/'verifier.pt',map_location='cpu',weights_only=True)}
        self.tree=lgb.Booster(model_str=(folder/'rank.txt').read_text('utf8'))

    def prepare(self,raw):
        z=self.tree.predict(raw.reshape(-1,435),raw_score=True,num_threads=2).reshape(-1,4)
        return ((torch.from_numpy(raw)-self.mu)/self.std).clamp(-4,4),torch.tensor(z,dtype=torch.float32)

    def run(self,inputs,**options):
        return route(self.nets,*inputs,**{**self.cfg,**options})

def train(raw,labels,folder,*,fold_mask=None):
    if raw.shape!=(len(labels),4,435) or not np.all(labels.sum(1)==1):raise ValueError('训练格式有误')
    torch.set_num_threads(2)
    keep=np.arange(len(raw))%7!=0
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def fit(mask):
        tree=lgb.train(dict(objective='binary',learning_rate=.045,num_leaves=15,min_data_in_leaf=80,
            feature_fraction=.65,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,seed=31,
            num_threads=3,verbosity=-1,force_col_wise=True),lgb.Dataset(raw[mask].reshape(-1,435),
            label=labels[mask].ravel()),num_boost_round=160)
        a=torch.from_numpy(raw[mask]).to(device)
        y=torch.from_numpy(labels[mask].argmax(1)).to(device)
        mu=a.mean((0,1))
        std=a.std((0,1)).clamp_min(.001)
        a=((a-mu)/std).clamp(-4,4)
        nets=[]
        for seed in ((32,73) if fold_mask is not None else (32,73,152,227)):
            torch.manual_seed(seed)
            net=Reasoner().to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03)
            for epoch in range(10):
                for ix in torch.randperm(len(a),device=device).split(256):
                    loss=net.objective(a[ix],y[ix])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
            nets.append(net.cpu().eval())
            print('fit',len(a),seed,flush=True)
        return tree,mu.cpu(),std.cpu(),nets
    if fold_mask is not None:
        return fit(fold_mask)
    tree,mu,std,nets=fit(keep)
    x=((torch.from_numpy(raw[~keep])-mu)/std).clamp(-4,4)
    t=torch.tensor(tree.predict(raw[~keep].reshape(-1,435),raw_score=True,num_threads=2).reshape(-1,4),dtype=torch.float32)
    y=torch.from_numpy(labels[~keep].argmax(1))
    choices=[]
    for w in (.5,.75,1.):
        for c in (-.002,0.,.002,.005,.01):
            z,path,_=route(nets,x,t,w,c)
            loss=F.cross_entropy(z,y).item()
            calls=path.ne(0).sum().item()/len(y)
            choices.append(dict(weight=w,cost=c,loss=loss,calls=calls,criterion=loss+.001*calls))
    best=min(choices,key=lambda a:a['criterion'])
    cfg={k:best[k] for k in ('weight','cost')}
    print('selected',best,flush=True)
    tree,mu,std,nets=fit(np.ones(len(raw),bool))
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'rank.txt').write_text(tree.model_to_string(),'utf8')
    (folder/'selection.json').write_text(json.dumps(choices,indent=2),'utf8')
    torch.save(dict(nets=[m.state_dict() for m in nets],mu=mu,std=std,cfg=cfg),folder/'controller.pt')
