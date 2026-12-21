"""金融选择题的证据学习。按题排除同题检索，分别建模支持、反例及解析。"""
import re,json,math
from collections import Counter
import numpy as np
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer

def clean(s):
    return re.sub(r'[^一-鿿a-z0-9]','',s.lower())

def negative(s):
    return bool(re.search('不正确|不属于|有误|错误|不包括|不可能|不符合|不恰当|不合理|不需要|不应|不能|不适用|除外|不包含',s[-48:]))

def topic(s):
    return clean(re.sub('以下|下列|各项中|有关|关于|正确的是|错误的是|不正确的是|表述|说法|选项|属于|包括','',s))

def gram(s):
    return {s[i:i+2] for i in range(len(s)-1)}

class Index:
    def __init__(self,rows):
        self.rows=rows
        self.keys=np.array([clean(q) for q,*_ in rows],dtype=object)
        docs=[]
        self.memory=[]
        for q,o,y,a in rows:
            pos=[clean(t) for t,f in zip(o,y) if bool(f)!=negative(q)]
            bad=[clean(t) for t,f in zip(o,y) if bool(f)==negative(q)]
            if len(o)==2 and set(o)<=set(['是','否','正确','错误','对','错']):
                pos,bad=([topic(q)],[]) if pos and pos[0] in ('是','对','正确') else ([],[topic(q)])
            stem=topic(q)
            body=clean(a[:480])
            docs.append(stem+' '+' '.join(sorted(map(clean,o)))+' '+body)
            self.memory.append((stem,pos,bad,body))
        self.v=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,sublinear_tf=True,dtype=np.float32)
        self.docs=self.v.fit_transform(docs).T.tocsr()
        self.stems=self.v.transform([m[0] for m in self.memory]).T.tocsr()

        self.occ=Counter()
        self.exclude={}
        for key,(_,positive,negative_items,body) in zip(self.keys,self.memory):
            text=' '.join([body,*positive])
            self.exclude.setdefault(key,[]).append(text)
            for n in (2,4):
                self.occ.update({text[i:i+n] for i in range(len(text)-n+1) if ' ' not in text[i:i+n]})

    def nearest(self,pairs):
        qs=[topic(q) for q,o in pairs]
        a=self.v.transform(qs)
        b=self.v.transform([s+' '+' '.join(sorted(map(clean,o))) for s,(_,o) in zip(qs,pairs)])
        w=(.35*(a@self.stems)+.35*(a@self.docs)+.30*(b@self.docs)).toarray()
        result=[]
        for row,(q,_) in zip(w,pairs):
            best=np.argpartition(-row,min(len(row)-1,36))[:36]
            ids=[(int(i),float(row[i])) for i in best[np.argsort(-row[best])] if row[i]>.012 and self.keys[i]!=clean(q)]
            result.append(ids[:15])
        return result

    def phrasing(self,q,t,choices,j):
        exceptions=self.exclude.get(clean(q),[])
        vals=[]
        for n in (2,4):
            parts=set(t[k:k+n] for k in range(len(t)-n+1))
            counts=[self.occ[g]-sum(g in s for s in exceptions) for g in parts] or [0]
            vals.extend((min(counts),max(counts),sum(math.log1p(z) for z in counts)/len(counts),
                         counts.count(0)/len(counts),sum(z>2 for z in counts)/len(counts)))
        chars=set(t)
        votes=Counter(c for option in choices for c in set(option))
        vals.extend([sum(votes[k] for k in chars)/max(1,len(chars)),
                     sum(votes[k]==1 for k in chars)/max(1,len(chars)),
                     sum(votes[k]==3 for k in chars),len(chars&set(clean(q)))/max(1,len(chars)),
                     int(bool(re.search('未|不|无|非|少于|低于|小于',t))),
                     int(bool(re.search('增加|上升|提高|大于|多于',t)))])
        return vals

    def global_support(self,pairs):
        # 用题干和选项各自独立检索，衡量它们共同指向同一文档的强度。
        q=self.v.transform([topic(t) for t,o in pairs])
        joint=(q@self.docs).toarray()+.5*(q@self.stems).toarray()
        eligible=[]
        for i,(t,opts) in enumerate(pairs):
            j=np.where(self.keys==clean(t))[0]
            joint[i,j]=0
            eligible.append(j)
        v=self.v.transform([clean(a) for t,o in pairs for a in o])
        a=(v@self.docs).toarray().reshape(len(pairs),4,-1)
        for i,j in enumerate(eligible):a[i,:,j]=0
        weight=joint[:,None,:]
        overlap=(v.multiply(q[np.arange(len(pairs)).repeat(4)])).sum(1).A1.reshape(-1,4)
        stats=[overlap,a.max(-1),a.sum(-1),(a*a).sum(-1)]
        for z in [a*weight,a*weight**2,a*a*weight]:
            stats.extend([z.max(-1),z.sum(-1)])
        # 对选项间共同出现的词降权。
        avg=a.mean(1,keepdims=True)
        b=np.maximum(0,a-avg)
        stats.extend([(b*weight).max(-1),(b*weight).sum(-1),b.sum(-1)])
        return np.stack(stats,-1)

    def features(self,pairs):
        if len(pairs)>32:
            return np.concatenate([self.features(pairs[i:i+32]) for i in range(0,len(pairs),32)])
        support=self.global_support(pairs)
        result=[]
        for (q,opts),sources in zip(pairs,self.nearest(pairs)):
            context=gram(topic(q))
            sign=-1 if negative(q) else 1
            def item(s):return s,gram(s)
            refs=[(w,item(st),list(map(item,p)),list(map(item,n)),item(a))
                  for i,w in sources for st,p,n,a in [self.memory[i]]]
            vectors=[]
            choices=[gram(clean(t)) for t in opts]
            normalized=list(map(clean,opts))
            for j,text in enumerate(opts):
                t=clean(text)
                tokens=choices[j]
                unique=tokens-set.union(*(v for k,v in enumerate(choices) if k!=j))
                def ratio(a,b):return len(a&b)/max(len(a),1)
                def sim(pair):
                    s,g=pair
                    return 1. if t==s else len(tokens&g)/max(1,len(g)*len(tokens))**.5
                base=[len(t),len(context),sign,len(unique),ratio(tokens,context),ratio(context,tokens),
                      sum(ratio(tokens,g) for g in choices),float(negative(text)),
                      int(bool(re.search('均|只有|必须|都|任何|一定|只能|绝对|一律|完全',t))),
                      int(bool(re.search('可能|可以|一般|通常|适当|原则上|往往',t))),
                      int(bool(re.search('[0-9]',t))),int(t in clean(q))]
                style=self.phrasing(q,t,normalized,j)
                base+=style+[sign*a for a in style]
                block=[]
                for w,(stem,g),p,n,(body,h) in refs:
                    good=max(map(sim,p),default=0.)
                    bad=max(map(sim,n),default=0.)
                    match=ratio(tokens,h)
                    exact=int(len(t)>1 and t in body)
                    special=ratio(unique,h)
                    overlap=ratio(context,h)
                    block.append([w,good,bad,sign*(good-bad),match,exact,special,ratio(tokens,g),
                        sign*special,sign*match,sign*exact,sign*(good-bad)*ratio(context,g),
                        sign*overlap*match,sign*ratio(tokens-context,h),sign*ratio(unique-context,h)])
                z=np.asarray(block or [[0.]*15])
                weighted=z*z[:,:1]
                vectors.append(np.concatenate([base,z[0],z.mean(0),weighted.max(0),weighted.min(0),weighted.sum(0)]))
            v=np.column_stack([vectors,support[len(result)],support[len(result)]*sign])
            result.append(np.column_stack([v,v-v.mean(0),v-v.max(0)]))
        return np.asarray(result,dtype='f')

def joint(x,y,keep,folder):
    """联合四选一损失。各选项共享网络参数，无选项位置特征。"""
    import torch
    from torch import nn
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def run(mask):
        a=torch.from_numpy(x).to(device)
        target=torch.from_numpy(y.argmax(1)).to(device)
        ix=torch.tensor(np.where(mask)[0],device=device)
        mu=a[ix].mean((0,1))
        std=a[ix].std((0,1)).clamp_min(.001)
        a=((a-mu)/std).clamp(-4,4)
        saved=[]
        scores=[]
        for seed in (31,73,151):
            torch.manual_seed(seed)
            net=joint_net(x.shape[-1]).to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03)
            for epoch in range(9):
                net.train()
                for k in ix[torch.randperm(len(ix),device=device)].split(256):
                    p=net(a[k]).squeeze(-1)
                    loss=nn.functional.cross_entropy(p,target[k],label_smoothing=.04)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                scores.append(net.eval()(a).squeeze(-1).cpu().numpy())
            saved.append(net.cpu().state_dict())
        return np.mean(scores,axis=0),dict(mu=mu.cpu(),std=std.cpu(),weights=saved)
    pred,_=run(keep)
    return pred,lambda:run(np.ones(len(keep),bool))[1]

def joint_net(width):
    from torch import nn
    return nn.Sequential(nn.Dropout(.15),nn.Linear(width,96),nn.SiLU(),nn.Dropout(.25),
                         nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))

def fit(rows,n,folder):
    index=Index([r for j,r in enumerate(rows) if j>=n or j%7])
    features=[]
    for j in range(0,n,32):
        features.append(index.features([r[:2] for r in rows[j:min(n,j+32)]]))
        if j%960==0:print('证据学习',j,flush=True)
    x=np.concatenate(features)
    y=np.array([r[2] for r in rows[:n]])
    params=dict(objective='binary',learning_rate=.045,num_leaves=15,min_data_in_leaf=80,
        feature_fraction=.65,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,seed=31,
        num_threads=4,verbosity=-1,force_col_wise=True)
    def train(a,b,epochs):
        return lgb.train(params,lgb.Dataset(a.reshape(-1,a.shape[2]),label=b.ravel()),num_boost_round=epochs)
    keep=np.arange(n)%7!=0
    net=train(x[keep],y[keep],240)
    test=x[~keep].reshape(-1,x.shape[-1])
    scores={}
    for it in range(40,241,40):
        z=net.predict(test,raw_score=True,num_iteration=it,num_threads=4).reshape(-1,4)
        scores[it]=int((z.argmax(1)==y[~keep].argmax(1)).sum())
    best=max(scores,key=scores.get)
    import torch
    from scipy.special import log_softmax
    scores_nn,refit=joint(x,y,keep,folder)
    a=net.predict(test,raw_score=True,num_iteration=best,num_threads=4).reshape(-1,4)
    b=scores_nn[~keep]
    mixing={}
    for w in [0,.25,.5,.75,1.]:
        mixed=(1-w)*a+w*b
        mixing[w]=float(-(log_softmax(mixed,axis=1)*y[~keep]).sum(1).mean())
    mix=min(mixing,key=mixing.get)
    print('内部联合训练',mix,mixing,flush=True)
    torch.save(dict(**refit(),mix=mix),folder/'joint.pt')
    final=train(x,y,best)
    (folder/'rank.txt').write_text(final.model_to_string(),'utf8')
    report=dict(weight=mix,loss=mixing,questions=n,references=len(rows),iterations=best,selection=scores,features=x.shape[-1])
    (folder/'rank.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report)
