"""Bounded answer updates with an answer-preserving early exit."""
import torch
from torch import nn

RADIUS=0.6

def settled(o):
    """For finite inputs, later logits always use the SAME anchor o."""
    lead=o.topk(2,dim=-1).values
    return o.isfinite().all(-1) & (lead[:,0]-lead[:,1] > 2*RADIUS+1e-5)

def inputs(o,v,neg,s=None,x=None):
    a=o.new_zeros(len(o),4,19)
    a[:,:,:5]=torch.cat([o.unsqueeze(-1),v.transpose(1,2)*3],2)
    a[:,:,5]=neg[:,None]
    if s is not None:
        a[:,:,6]=s*6
        a[:,:,7]=1
    if x is not None:
        a[:,:,8:17]=x*2
        a[:,:,17]=1
    a[:,:,18]=float(x is None and s is None)
    a[:,:,:5]-=a[:,:,:5].mean(1,keepdim=True)
    return a.clamp(-4,4)

class State(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=nn.GRUCell(19+24,24)
        self.update=nn.Linear(24,1,bias=False)
        self.gain=nn.Sequential(nn.Linear(51,16),nn.Tanh(),nn.Linear(16,2))
    def forward(self,o,a,h=None):
        if h is None:h=a.new_zeros(len(a),4,24)
        shared=h.mean(1,keepdim=True).expand_as(h)
        h=self.cell(torch.cat([a,shared],2).flatten(0,1),h.flatten(0,1)).view(-1,4,24)
        z=o+RADIUS*torch.tanh(self.update(h).squeeze(-1))
        prob=z.softmax(1)
        gap=-prob.topk(2).values.diff().flatten()
        confidence=torch.stack([gap,prob.max(1).values,(h.amax(1)-h.amin(1)).mean(1)],1)
        value=self.gain(torch.cat([h.mean(1),h.amax(1),confidence],1).detach())
        return h,z,value

def paths(m,o,acts):
    h,_,g=m(o,acts[0])
    states=[(h,o,g)]
    for i,j in [(0,1),(0,2),(1,2),(2,1)]:
        states.append(m(o,acts[j],states[i][0]))
    return states

def decide(g,used):
    gain=g.masked_fill(used,-torch.inf)
    val,k=gain.max(1)
    return torch.where(val>.025,k,-1)



def route(model, o, votes, polarity, semantic, retrieval, early=True):
    """Callbacks receive batch indices and return [m,4] or [m,4,9] evidence.
    Only the winning index is preserved by early exit. Route traces may differ.
    """
    if not torch.isfinite(o).all():
        raise ValueError('Non-finite anchor')
    winner=o.argmax(1).clone()
    used=torch.zeros(len(o),2,dtype=torch.bool,device=o.device)
    active=~settled(o) if early else torch.ones_like(winner,dtype=torch.bool)
    h,_,g=model(o,inputs(o,votes,polarity))
    for _ in range(2):
        actions=decide(g,used)
        active=active & (actions>=0)
        if not active.any():break
        for k,callback in enumerate((semantic,retrieval)):
            t=torch.where(active & (actions==k))[0]
            if not len(t):continue
            used[t,k]=True
            data=callback(t)
            if not torch.isfinite(data).all():raise ValueError('Non-finite evidence')
            a=inputs(o[t],votes[t],polarity[t],**{('s','x')[k]:data})
            state,z,values=model(o[t],a,h[t])
            winner[t]=z.argmax(1)
            h[t],g[t]=state,values
    return winner,used
