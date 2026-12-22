"""给定英文表格和问题，选择证据行。列引用明确时展示对应原始单元格。"""
from passage import features
import hashlib,re,json
from pathlib import Path
import numpy as np
import lightgbm as lgb

def encode(question,table):
    body=table[1:]
    result=[]
    for row in body:
        cells=list(map(str,row))
        title=cells[0]
        full=' '.join(cells)
        result.append(features(question,title)+features(question,full)+[
            int('total' in title.lower()),len(cells),sum(bool(re.search('[0-9]',s)) for s in cells),
            int(len(title)>1 and title.lower() in question.lower())])
    return np.asarray(result)

def train(path,dest):
    tr=[];va=[]
    for r in json.loads(path.read_text('utf8')):
        table=r['table']
        gold={int(i[6:]) for i in r['qa']['gold_inds'] if i.startswith('table_')}
        if not gold or len(table)<3 or not all(table) or min(gold)<1 or max(gold)>=len(table):continue
        if len(gold)==len(table)-1:continue
        key=r['id'].split('/page_')[0]
        x=encode(r['qa']['question'],table)
        y=np.array([int(j in gold) for j in range(1,len(table))])
        (va if int(hashlib.sha256(key.encode()).hexdigest(),16)%5==0 else tr).append((x,y,key))
    assert {a[2] for a in tr}.isdisjoint({a[2] for a in va})
    x=np.vstack([a[0] for a in tr])
    y=np.concatenate([a[1] for a in tr])
    m=lgb.train(dict(objective='lambdarank',num_leaves=12,learning_rate=.04,min_data_in_leaf=40,
                     num_threads=2,verbosity=-1,seed=35,force_col_wise=True),
                lgb.Dataset(x,label=y,group=[len(r[1]) for r in tr]),num_boost_round=120)
    scores=m.predict(np.vstack([a[0] for a in va]),num_threads=2)
    start=hits=old=top3=0
    for a,b,_ in va:
        rank=np.argsort(-scores[start:start+len(b)])
        start+=len(b)
        hits+=int(b[rank[0]])
        top3+=int(b[rank[:3]].any())
        old+=int(b[a[:,2].argmax()])
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'table.txt').write_text(m.model_to_string(),'utf8')
    report=dict(train=len(tr),rows=len(x),validation=len(va),jaccard=old,first=hits,top3=top3)
    (dest/'table.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report)

def lookup(dest,text):
    try:
        q,raw=text.removeprefix('表格问答 ').split('|',1)
        table=json.loads(raw)
        if not (q.strip() and isinstance(table,list) and 2<=len(table)<=300 and
                all(isinstance(row,list) and 2<=len(row)==len(table[0])<=60 and
                    all(type(s) in (str,float,int) for s in row) for row in table)):raise ValueError
    except (ValueError,TypeError,RecursionError):
        return '请输入“表格问答 英文问题 | 二维 JSON 数组”。首行为表头，每行列数一致。'
    m=lgb.Booster(model_str=(dest/'table.txt').read_text('utf8'))
    idx=1+int(m.predict(encode(q,table),num_threads=2).argmax())
    row=table[idx]
    years=set(re.findall(r'(?<!\d)(?:19|20)\d{2}(?!\d)',q))
    cols=[j for j,s in enumerate(table[0]) if j and years&set(re.findall(r'(?<!\d)(?:19|20)\d{2}(?!\d)',str(s)))]
    focus=''
    if len(cols)==len(years)==1:
        j=cols[0]
        focus=f'所选行的 {table[0][j]} 列原值为 {row[j]}。\n'
    return f'候选证据行 {idx}（不含表头）· {row[0]}\n'+focus+' | '.join(f'{k} = {v}' for k,v in zip(table[0][1:],row[1:]))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    train(a.path,a.dest)
