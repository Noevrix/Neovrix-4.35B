"""中文控制器。从问题和可用寄存器生成短程序，验证程序仅使用数值原语。"""
from pathlib import Path
import json,random,re
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import HashingVectorizer

OPS=['STOP','ADD','SUB','MUL','DIV','POWER','PCT','RATIO','GT']
KEYS=['_','1','营业收入','上年收入','营业成本','净利润','总资产','总负债','流动资产','流动负债','存货',
      '本金','年利率','期限','未来现金流','折现率','初始投资','经营现金流','资本开支','每股收益','每股股价',
      '每股净资产','期初余额','现金流入','现金流出','投资限额','拟投资','销售单价','单位变动成本','固定成本',
      'R1','R2','R3','R4','R5']
TASKS=[
('毛利率|销售毛利率|毛利占收入的比例','SUB 营业收入 营业成本;PCT R1 营业收入'),
('毛利|销售毛利|毛利额','SUB 营业收入 营业成本'),
('净利率|销售净利率|净利润占收入的比例','PCT 净利润 营业收入'),
('营业收入同比增长率|营收同比增幅|收入增速|收入增长率','SUB 营业收入 上年收入;PCT R1 上年收入'),
('资产负债率|负债占总资产的百分比','PCT 总负债 总资产'),
('流动比率|流动资产是流动负债的几倍','RATIO 流动资产 流动负债'),
('速动比率|扣除存货后的流动比率','SUB 流动资产 存货;RATIO R1 流动负债'),
('营运资本|净营运资金|流动资产超过流动负债多少','SUB 流动资产 流动负债'),
('复利终值|按年复利的终值|复利本息合计|复利到期本利和|复利到期本息','ADD 1 年利率;POWER R1 期限;MUL 本金 R2'),
('按年复利的利息|复利利息总额|复利利息收入','ADD 1 年利率;POWER R1 期限;MUL 本金 R2;SUB R3 本金'),
('单利终值|单利本息合计|按单利到期本利和','MUL 年利率 期限;MUL 本金 R1;ADD 本金 R2'),
('单利利息|单利收益|按单利计算的利息','MUL 年利率 期限;MUL 本金 R1'),
('现金流现值|折现到今天值多少|单笔款项的现值','ADD 1 折现率;POWER R1 期限;DIV 未来现金流 R2'),
('净现值|项目净现值|NPV','ADD 1 折现率;POWER R1 期限;DIV 未来现金流 R2;SUB R3 初始投资'),
('自由现金流|经营现金流扣除资本开支后的余额','SUB 经营现金流 资本开支'),
('市盈率|每股股价是每股收益的几倍|PE倍数','RATIO 每股股价 每股收益'),
('市净率|股价是每股净资产的几倍|PB倍数','RATIO 每股股价 每股净资产'),
('期末余额|最后剩下多少钱|结余金额','ADD 期初余额 现金流入;SUB R1 现金流出'),
('是否超限|是否超过投资限额|拟投资是否高于上限','GT 拟投资 投资限额'),
('盈亏平衡销量|保本销售量|盈亏平衡点销量','SUB 销售单价 单位变动成本;DIV 固定成本 R1'),
('权益总额|所有者权益|资产扣除负债的净额','SUB 总资产 总负债')]
STEPS=5
vector=HashingVectorizer(analyzer='char',ngram_range=(1,3),n_features=2048,alternate_sign=True,dtype=np.float32)
def inputs(rows):
    mat=vector.transform([s for s,k in rows]).toarray()
    bits=np.zeros((len(rows),len(KEYS)),dtype='f')
    for j,(_,keys) in enumerate(rows):
        for k in keys:bits[j,KEYS.index(k)]=1.
    return torch.from_numpy(np.column_stack([mat,bits]))

def triple(s):
    o,a,b=s.split()
    return [OPS.index(o),KEYS.index(a),KEYS.index(b)]

def curriculum(n=17500):
    rng=random.Random(3501)
    rows=[];targets=[]
    for i in range(n):
        phrases,p=TASKS[i%len(TASKS)]
        program=[triple(step) for step in p.split(';')]
        req={KEYS[c] for step in program for c in step[1:] if 1<c<30}
        keys=set(req)|set(rng.sample(KEYS[2:30],rng.randrange(6)))
        label=rng.choice(phrases.split('|'))
        if i%11==0:
            keys.remove(rng.choice(sorted(req)))
            program=[]
        elif i%13==0:
            label=rng.choice(['解释一下原因','能否投资','收入情况如何','税率多少','风险如何','怎么处理','未知'])
            program=[]
        q=rng.choice(['求','请计算','算一下','请给出','那么',''])+label+rng.choice(['','是多少','为多少','的数值','是多少呢'])
        rows.append((q,sorted(keys)))
        targets.append(program+[[0,0,0]]*(STEPS-len(program)))
    return inputs(rows),torch.tensor(targets)

class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(2048+len(KEYS),128),nn.SiLU(),nn.Dropout(.12))
        self.emb=nn.Embedding(len(OPS)+2*len(KEYS),48)
        self.cell=nn.GRU(48,128,batch_first=True)
        self.head=nn.Linear(128,len(OPS)+2*len(KEYS))
        self.register_buffer('offset',torch.tensor([0,len(OPS),len(OPS)+len(KEYS)]))
    def forward(self,x,teacher=None):
        h=self.project(x)[None]
        token=torch.zeros(len(x),1,3,device=x.device,dtype=torch.long)
        if teacher is not None:
            prev=torch.cat([token,teacher[:,:-1]],1)
            z,_=self.cell(self.emb(prev+self.offset).sum(2),h)
            return self.head(z).split([len(OPS),len(KEYS),len(KEYS)],-1)
        logits=[]
        for _ in range(STEPS):
            z,h=self.cell(self.emb(token+self.offset).sum(2),h)
            l=self.head(z).split([len(OPS),len(KEYS),len(KEYS)],-1)
            logits.append(l)
            token=torch.stack([a.argmax(-1) for a in l],-1)
        return [torch.cat(group,1) for group in zip(*logits)]

def train(folder):
    torch.manual_seed(35)
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x,y=[m.to(device) for m in curriculum()]
    m=Planner().to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    curve=[]
    for epoch in range(24):
        if epoch==18:opt.param_groups[0]['lr']=.0008
        acc=0.
        for ids in torch.randperm(len(x),device=device).split(256):
            target=y[ids]
            pred=m(x[ids],target)
            loss=sum(nn.functional.cross_entropy(a.transpose(1,2),target[:,:,i]) for i,a in enumerate(pred))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            acc+=loss.detach()*len(ids)
        curve.append(float(acc/len(x)))
        if epoch%4==3:print(epoch+1,curve[-1],flush=True)
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(m.cpu().state_dict(),folder/'planner.pt')
    stats=dict(train=len(y),tasks=len(TASKS),params=sum(p.numel() for p in m.parameters()),device=device,loss=curve)
    (folder/'planner.json').write_text(json.dumps(stats,indent=2),'utf8')
    return stats

class Decoder:
    def __init__(self,folder):
        self.net=Planner()
        self.net.load_state_dict(torch.load(folder/'planner.pt',weights_only=True,map_location='cpu'))
        self.net.eval()
    @torch.inference_mode()
    def predict(self,rows):
        heads=self.net(inputs(rows))
        p,i=torch.stack([a.softmax(-1).max(-1).values for a in heads],-1),torch.stack([a.argmax(-1) for a in heads],-1)
        out=[]
        for seq,probs in zip(i.tolist(),p.tolist()):
            steps=[];score=1.
            for (o,a,b),pr in zip(seq,probs):
                score=min(score,pr[0])
                if o==0:break
                score=min(score,*pr)
                steps.append((OPS[o],KEYS[a],KEYS[b]))
            else:score=0.
            out.append((steps,score))
        return out
    @torch.inference_mode()
    def alternatives(self,row,valid_prefix,width=5):
        """遇到执行失败时按联合概率寻找其他候选，不读取参考答案。"""
        import itertools,math
        h=self.net.project(inputs([row]))[None]
        beam=[(0.,[],h,[0,0,0])]
        done=[]
        for _ in range(STEPS):
            pool=[]
            for score,seq,state,token in beam:
                a=torch.tensor([[token]])+self.net.offset
                z,new=self.net.cell(self.net.emb(a).sum(2),state)
                logits=self.net.head(z)[0,0].split([len(OPS),len(KEYS),len(KEYS)])
                groups=[]
                for head in logits:
                    prob,ids=head.log_softmax(0).topk(3)
                    groups.append(list(zip(ids.tolist(),prob.tolist())))
                for (op,po),(left,pl),(right,pr) in itertools.product(*groups):
                    total=score+po+pl+pr
                    if total<math.log(.001):continue
                    if op==0:
                        if seq and left==right==0:done.append((total,seq))
                        continue
                    nxt=seq+[(OPS[op],KEYS[left],KEYS[right])]
                    if valid_prefix(nxt):pool.append((total,nxt,new,[op,left,right]))
            beam=sorted(pool,key=lambda v:-v[0])[:width]
            if not beam:break
        return [p for _,p in sorted(done,key=lambda v:-v[0])[:width]]
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    print(train(ap.parse_args().folder))
