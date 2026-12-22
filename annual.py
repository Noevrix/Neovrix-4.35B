"""中文年报原文检索。使用字段弱标签训练隐去关键词的主题分类器。"""
import re,sqlite3,json,hashlib
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

GROUPS={
    '营收':'营业收入|销售收入|主营业务收入|营收|收入确认',
    '成本':'营业成本|主营业务成本|生产成本|销售成本|采购成本|原材料',
    '利润':'净利润|利润总额|营业利润|毛利率|利润分配',
    '现金流':'现金流|现金及现金等价物|经营活动产生',
    '应收':'应收款|应收账款|应收票据|坏账',
    '存货':'存货|库存商品|在产品|库存量',
    '债务':'借款|负债|偿债|债券|融资租赁',
    '研发':'研发|研究开发|技术创新|专利',
    '风险':'财务风险|市场风险|信用风险|流动性风险|汇率风险|利率风险',
    '减值':'减值|预期信用损失|可收回金额'}
TOPICS=list(GROUPS)
PATTERN=re.compile('|'.join('(?P<t%d>%s)'%(i,p) for i,p in enumerate(GROUPS.values())))
def topic(s):
    found={int(m.lastgroup[1:]) for m in PATTERN.finditer(s)}
    return next(iter(found)) if len(found)==1 else -1
def tokenize(s):
    v=re.sub(r'[^\u4e00-\u9fff0-9a-z]','',s.lower())
    return ' '.join(v[j:j+2] for j in range(len(v)-1))
def build(paths,dest):
    if dest.exists():raise FileExistsError(dest)
    tmp=dest.with_suffix('.building')
    if tmp.exists():raise FileExistsError(tmp)
    docs=[];additional=[];seen=set();urls=set()
    for p in paths:
        r=json.loads(p.read_text('utf8'))
        if not isinstance(r,dict):continue
        url=r.get('url','')
        if url in urls or urlsplit(url).hostname!='vip.stock.finance.sina.com.cn':continue
        year=re.search(r'20[0-9]{2}',p.stem.split('_')[-1])
        code=str(r.get('code',''))
        if not year or not re.fullmatch(r'\d{6}',code):continue
        urls.add(url)
        fold=int(code)%5==0
        for j,s in enumerate(r.get('lines',[])):
            if not 36<=len(s)<=300:continue
            # 数字密集段落仅供检索，不改变训练或留出样本。
            label=topic(s) if len(re.findall('[一-鿿]',s))>=.55*len(s) else -1
            if label<0 and (not PATTERN.search(s) or not re.search(r'\d(?:亿元|万元|百万元|元)',s)):continue
            h=hashlib.sha256(s.encode()).digest()
            if h in seen:continue
            seen.add(h)
            (docs if label>=0 else additional).append((code,year[0],r['title'],j+1,s,url,label,fold))
    print('rows',len(docs),'reports',len(urls),flush=True)
    rng=np.random.default_rng(35)
    model=SGDClassifier(loss='log_loss',alpha=2e-5,random_state=35,average=True)
    vector=HashingVectorizer(analyzer='char',ngram_range=(2,3),n_features=2**17,dtype=np.float32)
    def encode(ids):
        return vector.transform(PATTERN.sub(' ',docs[i][4]) for i in ids)
    y=np.array([r[6] for r in docs])
    hold=np.array([r[7] for r in docs])
    train=np.where(~hold)[0]
    if not len(train) or not hold.any():raise ValueError('请提供至少两组不同股票代码的年报')
    for epoch in range(3):
        order=rng.permutation(train)
        for j in range(0,len(order),2048):
            ix=order[j:j+2048]
            model.partial_fit(encode(ix),y[ix],classes=np.arange(len(TOPICS)))
        print('epoch',epoch+1,flush=True)
    hits=0
    count=len(docs)
    docs.extend(additional)
    with closing(sqlite3.connect(tmp)) as db:
        db.execute('CREATE VIRTUAL TABLE docs USING fts5(code,yr,words,title UNINDEXED,line UNINDEXED,sentence UNINDEXED,url UNINDEXED,probs UNINDEXED)')
        for j in range(0,len(docs),2048):
            ix=np.arange(j,min(j+2048,len(docs)))
            probs=model.predict_proba(encode(ix))
            scored=ix[ix<count]
            hits+=int(((probs[:len(scored)].argmax(1)==y[scored])&hold[scored]).sum())
            db.executemany('INSERT INTO docs VALUES (?,?,?,?,?,?,?,?)',
                [(c,t,tokenize(s),title,k,s,u,z.astype('f').tobytes()) for (c,t,title,k,s,u,_,_),z in zip(docs[j:j+len(ix)],probs)])
            db.commit()
    np.savez_compressed(dest.with_suffix('.npz'),coef=model.coef_,bias=model.intercept_)
    report=dict(rows=len(docs),extra=len(additional),train=len(train),valid=int(hold.sum()),hits=hits,
        reports=len({r[5] for r in docs}),companies=len({r[0] for r in docs}),
        majority=int((y[hold]==np.bincount(y[~hold]).argmax()).sum()),classes=TOPICS)
    tmp.replace(dest)
    dest.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
    print(report)
def lookup(path,text):
    m=re.fullmatch(r'年报\s+(\d{6})\s+(20\d{2})\s+(.{2,40})',text.strip())
    if not m:return '请输入“年报 六位股票代码 年份 关键词”。'
    if not path.exists():return '尚未建立中文年报索引。'
    term=m[3].strip()
    label=TOPICS.index(term) if term in TOPICS else topic(term)
    words=tokenize(term).split()
    if not words:return '请补充中文关键词。'
    phrases=[tokenize(v) for v in GROUPS[term].split('|')] if term in GROUPS else [' '.join(words)]
    pattern='code:"'+m[1]+'" AND yr:"'+m[2]+'" AND words:('+' OR '.join('"'+s+'"' for s in phrases)+')'
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rows=db.execute('SELECT title,line,sentence,url,probs FROM docs WHERE docs MATCH ? ORDER BY bm25(docs),rowid LIMIT 100',(pattern,)).fetchall()
    if not rows:return '所选公司和年度的本地年报未检出该关键词。'
    def key(i):
        p=np.frombuffer(rows[i][4],dtype='f')[label] if label>=0 else 0.
        s=rows[i][2]
        amount=bool(re.search(re.escape(term)+r'(?:为|达到|约|共计|实现|人民币|[:：\s])*\d[\d,.]*\s*(?:百万元|亿元|万元|元)',s))
        group=amount and re.search(r'本(?:公司|集团|行)(?:实现|的)?'+re.escape(term),s)
        return .65/(1+i*.18)+.35*float(p)+.90*amount+.75*bool(group)
    title,line,s,url,_=rows[max(range(len(rows)),key=key)]
    return f'{title} · 本地原文第 {line} 行\n{s}\n{url}'
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('sources',type=Path,nargs='+')
    a=p.parse_args()
    build([f for src in a.sources for f in sorted(src.glob('*.json'))],a.dest)
