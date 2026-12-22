"""从 FinQA 文本证据学习句子排序，推理时只返回原文。"""
import re,sqlite3,json,hashlib
from contextlib import closing
from pathlib import Path
import numpy as np
from filings import TOPICS

def features(query,s):
    stop=set('in the of to and an what was is were for as on a at from by did how much company'.split())
    def tokens(t):return [i for i in re.findall('[a-z0-9]+',t.lower()) if i not in stop]
    q=tokens(query)
    a=tokens(s)
    Q,A=set(q),set(a)
    both=Q&A
    years={i for i in Q if re.fullmatch('(19|20)[0-9]{2}',i)}
    pairs=set(zip(q,q[1:]))
    return [len(both)/max(1,len(Q)),len(both)/max(1,len(A)),len(both)/max(1,len(Q|A)),
            len(both),len(A),len(Q),len(years&A),len(years-A),
            len(pairs&set(zip(a,a[1:]))),len(re.findall(r'\d+[\d,.]*',s)),s.count('%'),s.count('$'),
            int(bool(re.search('increase|decrease|change',s.lower()))),
            int(bool(re.search('increase|decrease|change',query.lower()))),
            sum(t in Q for t in a),len({i for i in A if i.isnumeric() and i not in years})]

def train(source,folder):
    import lightgbm as lgb
    data=json.loads(source.read_text('utf8'))
    training=[];validation=[]
    for r in data:
        gold={int(k[5:]) for k in r['qa']['gold_inds'] if k.startswith('text_')}
        if not gold:continue
        rows=r['pre_text']+r['post_text']
        if max(gold)>=len(rows) or len(rows)<2:continue
        if any(rows[i].strip()!=r['qa']['gold_inds']['text_'+str(i)].strip() for i in gold):continue
        x=np.array([features(r['qa']['question'],s) for s in rows])
        y=np.array([int(i in gold) for i in range(len(rows))])
        if not (0<y.sum()<len(y)):continue
        key=r['id'].split('/page_')[0]
        (validation if int(hashlib.sha256(key.encode()).hexdigest(),16)%5==0 else training).append((x,y,key))
    if not training or not validation:raise ValueError('缺少有效的文本标注')
    assert not ({a[2] for a in training}&{a[2] for a in validation})
    X=np.vstack([a for a,b,k in training]);Y=np.concatenate([b for a,b,k in training])
    net=lgb.train(dict(objective='lambdarank',learning_rate=.045,num_leaves=10,min_data_in_leaf=50,
             verbosity=-1,num_threads=2,seed=34,force_col_wise=True),
             lgb.Dataset(X,label=Y,group=[len(a) for a,b,k in training]),num_boost_round=90)
    scores=net.predict(np.vstack([a for a,b,k in validation]),num_threads=2)
    j=0;old=new=top3=0
    for a,b,k in validation:
        order=np.argsort(-scores[j:j+len(a)])
        j+=len(a)
        old+=int(b[a[:,2].argmax()])
        new+=int(b[order[0]])
        top3+=int(b[order[:3]].any())
    result=dict(source=len(data),training=len(training),candidates=len(X),validation=len(validation),
                jaccard=old,ranker=new,top3=top3)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'passage.txt').write_text(net.model_to_string(),'utf8')
    (folder/'passage.json').write_text(json.dumps(result,indent=2),'utf8')
    return result

def answer(folder,db,text):
    import lightgbm as lgb
    m=re.fullmatch(r'财报问答\s+([A-Za-z0-9.-]{1,18})\s+([^|]{1,50})(?:\|(.{1,220}))?',text.strip())
    if not m:return '请按“财报问答 股票代码 主题 | 英文问题”输入。'
    ticker=m[1].upper()
    term=TOPICS.get(m[2].strip(),m[2].strip())
    if not re.fullmatch(r'[a-zA-Z0-9]+(?: +[a-zA-Z0-9]+)*',term):return '请使用英文或已支持的中文主题。'
    q=m[3] or term
    if not db.is_file() or not (folder/'passage.txt').is_file():return '尚未建立财报索引或证据排序器。'
    pattern='ticker:"'+ticker+'" AND body:"'+term+'"'
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
        rows=conn.execute('SELECT body,day,url,section FROM docs WHERE docs MATCH ? AND ticker=? ORDER BY bm25(docs,0,1),day DESC,rowid LIMIT 24',(pattern,ticker)).fetchall()
    candidates=[]
    for body,day,url,section in rows:
        for s in re.split(r'(?<=[.!?])\s+',body):
            if len(s)>25 and re.search(r'\b'+re.escape(term)+r'\b',s,re.I):
                candidates.append((s,day,url,section))
    if not candidates:return '未找到包含该主题的原文。'
    ranker=lgb.Booster(model_str=(folder/'passage.txt').read_text('utf8'))
    ranking=ranker.predict(np.array([features(q,s) for s,*_ in candidates]),num_threads=2)
    s,day,url,section=candidates[int(ranking.argmax())]
    return f'{ticker} · {day} · {section} · 相关原文，需核对报告期\n{s}\n{url}'

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    print(train(a.source,a.folder))
