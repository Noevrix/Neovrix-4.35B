"""从本地解析建立字符词表，随机初始化多层 GRU 并学习条件概率。"""
import json,re
from collections import Counter
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

def normalize(s):
    return re.sub(r'\s+','',s).replace('【','').replace('】','')

class Writer(nn.Module):
    def __init__(self,vocab,embed=160,width=256,layers=2):
        super().__init__()
        self.vocab=vocab
        self.index={c:i+4 for i,c in enumerate(vocab)}
        self.embed=nn.Embedding(len(vocab)+4,embed,padding_idx=0)
        self.rnn=nn.GRU(embed,width,layers,batch_first=True,dropout=.16)
        self.out=nn.Linear(width,len(vocab)+4)

    def tokens(self,s):
        return [self.index.get(c,1) for c in normalize(s)]

    def pair(self,q,a):
        left=[2]+self.tokens(q)[-46:]+[3]
        right=self.tokens(a)[:96]+[2]
        return left+right[:-1],[0]*(len(left)-1)+right

    def losses(self,x,y):
        states,_=self.rnn(self.embed(x))
        logits=self.out(states)
        return F.cross_entropy(logits.transpose(1,2),y,ignore_index=0,reduction='none')

    @torch.inference_mode()
    def score(self,q,sentences):
        x,y=tensors([self.pair(q,a) for a in sentences],self.embed.weight.device)
        return (-self.losses(x,y).sum(1)/y.ne(0).sum(1)).cpu().numpy()

    @torch.inference_mode()
    def draft(self,q,limit=80):
        device=self.embed.weight.device
        x=torch.tensor([[2]+self.tokens(q)[-46:]+[3]],device=device)
        h=None
        seq=[]
        for _ in range(limit):
            z,h=self.rnn(self.embed(x),h)
            p=self.out(z[0,-1])
            p[[0,1,3]]=-torch.inf
            for i in range(len(seq)-2):
                if seq[i:i+2]==seq[-2:]:p[seq[i+2]]=-torch.inf
            k=int(p.argmax())
            if k==2:break
            seq.append(k)
            if self.vocab[k-4]=='。':break
            x=torch.tensor([[k]],device=device)
        return ''.join(self.vocab[k-4] for k in seq)

def tensors(rows,device):
    n=max(len(x) for x,y in rows)
    return tuple(torch.tensor([z+[0]*(n-len(z)) for z in group],device=device) for group in zip(*rows))

def train_writer(pairs,folder,epochs=6,*,large=False,wide=False,report_pairs=None):
    torch.manual_seed(3101)
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    train=[r for i,r in enumerate(pairs) if i%20]
    valid=pairs[::20]
    counts=Counter(c for q,a in train for c in normalize(q+a))
    vocab=''.join(c for c,n in counts.most_common(4800) if n>=2)
    config=dict(embed=384,width=1024,layers=3) if large else {}
    if wide:config=dict(embed=512,width=1536,layers=3)
    if report_pairs is not None:
        # 保留原有词表与验证集，补充材料仅进入训练侧。
        train.extend(report_pairs)
        config=dict(embed=512,width=1920,layers=3)
        wide=True
    m=Writer(vocab,**config).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.001 if wide else .0015 if large else .003)
    def prepare(data):
        data=sorted([m.pair(q,a) for q,a in data],key=lambda r:len(r[0]))
        return [tensors(data[i:i+64],device) for i in range(0,len(data),64)]
    tr,va=map(prepare,[train,valid])
    curve=[]
    best=float('inf')
    for e in range(epochs):
        if (large or wide) and e==4:opt.param_groups[0]['lr']=.00035 if wide else .0005
        m.train()
        for j in torch.randperm(len(tr)).tolist():
            x,y=tr[j]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',enabled=device=='cuda',dtype=torch.bfloat16):
                loss=m.losses(x,y).sum()/y.ne(0).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
        m.eval()
        with torch.no_grad():
            val=float(sum(m.losses(x,y).sum() for x,y in va)/sum(y.ne(0).sum() for x,y in va))
            print(e+1,val,flush=True)
            curve.append(val)
            if val<best:
                best=val
                torch.save(dict(vocab=vocab,weights=m.state_dict(),config=config),folder/'writer.pt')
    stats=dict(train=len(train),valid=len(valid),vocab=len(vocab),device=device,
        params=sum(p.numel() for p in m.parameters()),loss=curve)
    (folder/'writer.json').write_text(json.dumps(stats,indent=2),'utf8')
    return stats

def load_writer(folder):
    data=torch.load(Path(folder)/'writer.pt',map_location='cpu',weights_only=True)
    m=Writer(data['vocab'],**data.get('config',{}))
    m.load_state_dict(data['weights'])
    return m.eval()
