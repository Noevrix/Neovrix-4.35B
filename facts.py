"""金融问题中的显式事实记忆。原始金额保留文本区间，派生事实保留依赖。"""
from dataclasses import dataclass
from decimal import Decimal as D,InvalidOperation
import re

SCALE={'元':1,'万元':10000,'亿元':100000000,'千元':1000,'百万元':1000000}
UNITS='|'.join(sorted(SCALE,key=len,reverse=True))
N=r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百千]+)'
PERIOD=r'(?:19|20)\d{2}年(?:度)?|上年度?|本年度?|去年|今年|上期|本期'
ENTITY=r'(?:[甲乙丙丁某]|[A-Z])公司|[\u4e00-\u9fff]{2,14}股份有限公司'
FIELDS={'营业收入':'收入','销售收入':'收入','营收':'收入','收入':'收入','营业成本':'成本','销售成本':'成本',
        '成本':'成本','净利润':'净利润','资产总额':'资产','总资产':'资产','负债总额':'负债','总负债':'负债',
        '流动资产':'流动资产','流动负债':'流动负债','期初余额':'期初余额','收回欠款':'收回欠款','支付货款':'支付货款',
        '投资限额':'限额','授信限额':'限额','额度上限':'限额','拟投资':'申请额','申请金额':'申请额','申请贷款':'申请额'}
FIELD='|'.join(sorted(FIELDS,key=len,reverse=True))
MONEY=rf'(?P<number>{N})\s*(?P<unit>{UNITS})'
TOKEN=re.compile(rf'(?P<entity>{ENTITY})|(?P<time>{PERIOD})|(?<!非)(?P<field>{FIELD})\s*(?:为|是|达|共计|=|：|:)?\s*(?:人民币)?\s*{MONEY}')
INTENTS=[
    ('同比',r'(?:营业收入|销售收入|营收|收入)(?:的)?(?:同比(?:增长率|增幅|变化率|增速)?|增长率|增速)|同比增长率'),
    ('毛利率',r'毛利率'),('毛利',r'(?<!销售)毛利(?!率)'),('净利率',r'净利率|净利润率'),
    ('负债率',r'资产负债率'),('流动比率',r'流动比率'),('余额',r'期末余额|结余多少'),
    ('限额',r'是否超限|是否超过限额|有无超限|是否超出限额')]
def number(s):
    if re.search('[0-9]',s):return D(s.replace(',',''))
    d=dict(zip('零一二三四五六七八九',range(10)));d.update({'〇':0,'两':2})
    if all(i in d for i in s):return D(''.join(str(d[i]) for i in s))
    total=0;last=10000;digit=None
    for c in s:
        if c in d:
            if digit:raise ValueError('中文金额不明确')
            digit=d[c]
        else:
            power={'十':10,'百':100,'千':1000}[c]
            if power>=last:raise ValueError('中文金额不明确')
            total+=(1 if digit is None else digit)*power
            digit=None;last=power
    if digit and last>10 and '零' not in s:raise ValueError('请明确中文金额的位数')
    return D(total+(digit or 0))

def fmt(x):
    return format(x,'f').rstrip('0').rstrip('.') if x!=x.to_integral() else str(int(x))

def period(v):
    if v in ('上年度','上年','去年'):return '上年'
    if v in ('本年度','本年','今年'):return '本年'
    return v.removesuffix('度')

@dataclass(frozen=True)
class Fact:
    entity:str
    time:str
    field:str
    value:D
    unit:str
    span:tuple
    quote:str

@dataclass(frozen=True)
class Result:
    name:str
    value:D
    kind:str
    deps:tuple
    text:str

class Memory:
    def __init__(self,text):
        self.text=text
        self.source=[]
        self.facts={}
        self.computed={}
        self.errors=[]
        entity='未指定主体';time='当前'
        time_pending=False
        for m in TOKEN.finditer(text):
            if m['entity']:
                if m['entity']!=entity and not time_pending:time='当前'
                entity=m['entity']
            elif m['time']:
                time=period(m['time'])
                time_pending=True
            else:
                time_pending=False
                val=number(m['number'])*SCALE[m['unit']]
                field=FIELDS[m['field']]
                f=Fact(entity,time,field,val,m['unit'],m.span(),m[0])
                self.source.append(f)
                key=(entity,time,field)
                if key in self.facts and self.facts[key].value!=val:self.errors.append('同一主体和期间的'+field+'存在冲突')
                self.facts[key]=f

    def resolve(self,ops):
        if self.errors:raise ValueError(self.errors[0])
        if not self.source:raise ValueError('没有识别出带单位的金额')
        entities={f.entity for f in self.source}
        tail=self.text[self.source[-1].span[1]:]
        requested=set(re.findall(ENTITY,tail))
        if len(requested)==1:entity=next(iter(requested))
        elif len(entities)==1 and not requested:entity=next(iter(entities))
        else:raise ValueError('涉及多个主体，请指定一家公司的计算目标')
        known={f.time for f in self.source if f.entity==entity}
        times={period(t) for t in re.findall(PERIOD,tail)}
        if len(times)>1:raise ValueError('请明确目标期间')
        if times:now=next(iter(times))
        elif len(known)==1:now=next(iter(known))
        elif known=={'本年','上年'}:now='本年'
        elif known=={'本期','上期'}:now='本期'
        elif known and all(t[:4].isdigit() for t in known):now=max(known)
        else:raise ValueError('请统一各项金额的时间口径')
        prior={'本年':'上年','本期':'上期'}.get(now)
        if now[:4].isdigit():prior=str(int(now[:4])-1)+'年'
        def get(field,time=now):
            f=self.facts.get((entity,time,field))
            if not f:raise ValueError('缺少'+(time or '上年')+field+'，不能跨公司或跨期代用')
            return f
        def record(name,value,kind,deps,line):
            obj=Result(name,value,kind,deps,line)
            self.computed[name]=obj
            return obj
        def calc(op):
            if op in self.computed:return self.computed[op]
            if op=='同比':
                if prior is None:raise ValueError('计算同比需要明确的本年和上年收入')
                a,b=get('收入'),get('收入',prior)
                if b.value<=0:raise ValueError('上期收入须大于零，无法按常规口径计算同比')
                if now=='本期' and '上年同期' not in self.text:raise ValueError('请确认上期是否为上年同期')
                change=record('收入增量',a.value-b.value,'money',(a,b),'')
                v=change.value/b.value
                u=a.unit;scale=SCALE[u]
                return record(op,v,'percent',(change,b),f'收入同比增长率 = （{fmt(a.value/scale)} − {fmt(b.value/scale)}）÷ {fmt(b.value/scale)} = {v:.2%}。')
            if op=='毛利':
                a,b=get('收入'),get('成本')
                v=a.value-b.value
                return record(op,v,'money',(a,b),f'毛利 = {fmt(a.value/SCALE[a.unit])} − {fmt(b.value/SCALE[a.unit])} = {fmt(v/SCALE[a.unit])}{a.unit}。')
            if op=='余额':
                a,b,c=get('期初余额'),get('收回欠款'),get('支付货款')
                v=a.value+b.value-c.value
                return record(op,v,'money',(a,b,c),f'期末余额 = 期初余额 + 收回欠款 − 支付货款 = {fmt(v/SCALE[a.unit])}{a.unit}。')
            if op=='限额':
                a,b=get('申请额'),get('限额')
                if min(a.value,b.value)<0:raise ValueError('限额和申请金额不能为负数')
                v=a.value>b.value
                return record(op,D(v),'bool',(a,b),'按给定限额，申请金额'+('已超限。' if v else '未超限。'))
            top,bottom,title={'毛利率':('毛利','收入','毛利率'),'净利率':('净利润','收入','净利率'),
                '负债率':('负债','资产','资产负债率'),'流动比率':('流动资产','流动负债','流动比率')}[op]
            a=calc(top) if top=='毛利' else get(top)
            b=get(bottom)
            if b.value<=0:raise ValueError('分母为零或负数，无法按常规口径计算'+title)
            v=a.value/b.value
            kind='ratio' if op=='流动比率' else 'percent'
            value=f'{v:.2f}' if kind=='ratio' else f'{v:.2%}'
            return record(op,v,kind,(a,b),f'{title} = {top} ÷ {bottom} = {value}。')
        outputs=[calc(op) for op in ops]
        prefix=('' if entity=='未指定主体' else entity)+('' if now=='当前' else now)
        lines=[r.text for r in self.computed.values() if r.text]
        if '同比' in ops and '毛利率' in ops:
            lines.append(f"同比增长率比较两年的收入，衡量收入增速。毛利率衡量当期每 100 元收入对应的毛利，这里为 {self.computed['毛利率'].value*100:.2f} 元。")
        return outputs,([prefix] if prefix else [])+lines

def match(answer,option):
    s=option.strip(' 。\n')
    if answer.kind=='bool':return s in (('是','超限','已超限') if answer.value else ('否','未超限','未超过'))
    if answer.kind=='money':
        m=re.fullmatch(MONEY,s)
        return bool(m and number(m['number'])*SCALE[m['unit']]==answer.value)
    m=re.fullmatch(r'([+-]?\d+(?:\.\d+)?)([%％]?)',s)
    if not m or bool(m[2])!=(answer.kind=='percent'):return False
    value=answer.value*(100 if m[2] else 1)
    return value.quantize(D(m[1]),rounding='ROUND_HALF_UP')==D(m[1])

def solve(text,options=()):
    """超出覆盖范围时返回 None。选择题只有唯一可验证匹配时才接管。"""
    if len(text)>3500:return
    ops=[k for k,pat in INTENTS if re.search(pat,text)]
    if not ops or not re.search(MONEY,text):return
    if re.search(r'每(?:[零一二两三四五六七八九十百千万]+|[0-9]+)元',text):
        return None if options else '无法核验。请明确要计算总金额还是每百元的比例。'
    if re.search(r'美元|欧元|港元|日元|季度|半年|月度|[0-9一二三四五六七八九十]月|预计|预测|假设|若|分别为|含税|不含税|折扣|同比下降|同比上升|环比|非流动|总成本|费用率|调整后|减去|不含|以外',text):
        return None if options else '存在币种、期间或口径限制，请按同一口径列明实际金额。'
    try:
        m=Memory(text)
        if not m.source:return
        if len(re.findall(MONEY,text))!=len(m.source):raise ValueError('有金额未能绑定到指标，请逐项注明主体、时间和指标')
        result,lines=m.resolve(ops)
        if options:
            if len(result)!=1:return
            hits=[i for i,a in enumerate(options) if match(result[0],a)]
            if len(hits)!=1:return
            i=hits[0]
            lines.insert(0,'ABCD'[i]+'．'+options[i])
        refs=['〔'+str(i+1)+'〕'+('' if f.entity=='未指定主体' else f.entity)+('' if f.time=='当前' else f.time)+f.quote for i,f in enumerate(m.source)]
        return '\n'.join(lines+['原文依据',' '.join(refs)])
    except (InvalidOperation,ValueError) as err:
        if options:return
        return '无法核验。'+(str(err) if isinstance(err,ValueError) else '请检查金额格式')+'。'
