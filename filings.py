"""本地英文财报检索。显式指定股票代码，返回来源、日期和原文。"""
from pathlib import Path
import sqlite3,re,hashlib
from urllib.parse import urlsplit
from contextlib import closing

TOPICS={'流动性':'liquidity','现金流':'cash flows','营业收入':'revenue','营收':'revenue',
        '存货':'inventory','债务':'debt','利率':'interest rate','信贷风险':'credit risk',
        '汇率':'foreign exchange','毛利':'gross profit','净利润':'net income','资本开支':'capital expenditures'}

def chunks(text):
    text=re.sub(r'\s+',' ',text).strip()
    start=0
    while start<len(text):
        end=min(start+900,len(text))
        if end<len(text):
            cut=text.rfind('. ',start+380,end)
            if cut<0:cut=text.rfind(' ',start+380,end)
            if cut>0:end=cut+1
        part=text[start:end].strip()
        start=end
        if len(part)>=160 and len(re.findall('[a-zA-Z]',part))>=len(part)*.48:yield part

def build(paths,dest):
    import pyarrow.parquet as pq
    if dest.exists():raise FileExistsError(dest)
    temp=dest.with_suffix('.building')
    if temp.exists():raise FileExistsError(temp)
    with closing(sqlite3.connect(temp)) as db:
        db.execute('CREATE VIRTUAL TABLE docs USING fts5(ticker,body,company UNINDEXED,day UNINDEXED,section UNINDEXED,url UNINDEXED,accession UNINDEXED)')
        db.execute('CREATE TABLE seen (digest BLOB PRIMARY KEY)')
        for p in paths:
            with pq.ParquetFile(p) as pf:
                for batch in pf.iter_batches(batch_size=64):
                    for r in batch.to_pylist():
                        ticker=str(r.get('ticker') or '').strip().upper()
                        url=r.get('document_url') or r.get('filing_url') or ''
                        u=urlsplit(url)
                        if not (ticker and u.scheme=='https' and u.hostname in {'www.sec.gov','sec.gov'}):continue
                        for part in chunks(r.get('text') or ''):
                            key=hashlib.sha256((ticker+' '+part.lower()).encode()).digest()
                            if not db.execute('INSERT OR IGNORE INTO seen VALUES (?)',(key,)).rowcount:continue
                            db.execute('INSERT INTO docs VALUES (?,?,?,?,?,?,?)',(ticker,part,r['company_name'],
                                      str(r['filed_date']),r['section'],url,r['accession_number']))
                    db.commit()
            print(p.name,db.execute('SELECT count(*) FROM seen').fetchone()[0],flush=True)
        report=db.execute('SELECT count(*), count(distinct ticker),count(distinct accession) FROM docs').fetchone()
        if not report[0]:raise ValueError('未发现带有效来源的文段')
        db.execute('DROP TABLE seen')
        db.commit()
    temp.replace(dest)
    return dict(passages=report[0],tickers=report[1],filings=report[2])

def lookup(dest,text):
    m=re.fullmatch(r'财报\s+([A-Za-z0-9.\-]{1,18})\s+(.{1,80})',text.strip())
    if not m:return '请使用“财报 股票代码 英文关键词或中文主题”。'
    if not dest.is_file():return '尚未建立本地财报索引。'
    ticker=m[1].upper()
    topic=TOPICS.get(m[2],m[2])
    if not re.fullmatch(r'[A-Za-z0-9 ]+',topic):return '请改用英文关键词或已支持的中文主题。'
    pattern='ticker:"'+ticker+'" AND body:"'+topic+'"'
    with closing(sqlite3.connect(dest.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("""SELECT company,day,section,url,snippet(docs,1,'','',' … ',52)
            FROM docs WHERE docs MATCH ? AND ticker=? ORDER BY bm25(docs,0,1),day DESC,rowid LIMIT 1""",
            (pattern,ticker)).fetchone()
    if row is None:return '本地财报没有匹配的原文。'
    name,day,section,url,snippet=row
    return f'{ticker} · {name} · {day} · {section}（本地相关性排序）\n{snippet}\n{url}'

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    print(build(sorted(a.source.glob('sections-*.parquet')),a.dest))
