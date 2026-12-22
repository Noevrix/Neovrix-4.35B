"""执行神经控制器的短程序，仅开放有限的十进制数值原语。"""
from decimal import Decimal as D,DecimalException,localcontext,ROUND_HALF_UP
from dataclasses import dataclass
import re
from facts import N,UNITS,SCALE,number,fmt,ENTITY
from planner import Decoder

@dataclass(frozen=True)
class Cell:
    value:D
    kind:str
    raw:str=''

ALIASES={'去年营收':'上年收入','上年度营业收入':'上年收入','去年营业收入':'上年收入','上年营业收入':'上年收入','上年营收':'上年收入',
         '上年度收入':'上年收入','上年收入':'上年收入','去年收入':'上年收入','营收':'营业收入','销售收入':'营业收入',
         '收入':'营业收入','销售成本':'营业成本','成本':'营业成本','资产总额':'总资产','负债总额':'总负债',
         '经营活动现金流量净额':'经营现金流','经营现金流净额':'经营现金流','资本性支出':'资本开支','股价':'每股股价',
         '股票价格':'每股股价','每股价格':'每股股价','期末现金流':'未来现金流','到期现金流':'未来现金流',
         '未来金额':'未来现金流','期初投资':'初始投资','初始投入':'初始投资','现金流入额':'现金流入','现金流出额':'现金流出',
         '期初现金':'期初余额','回款':'现金流入','收回欠款':'现金流入','支付货款':'现金流出','年折现率':'折现率',
         '投资期限':'期限','存期':'期限','单价':'销售单价','单位可变成本':'单位变动成本','固定费用':'固定成本'}
from planner import KEYS
for field in KEYS[2:KEYS.index('R1')]:ALIASES[field]=field
LABEL='|'.join(sorted(ALIASES,key=len,reverse=True))
TOKEN=re.compile(rf'(?P<key>{LABEL})\s*(?:为|是|=|共计|：|:)?\s*(?:人民币)?\s*(?P<n>{N})\s*(?P<u>{UNITS}|%|％|年)')
EXCLUDE=r'按月|按季|半年|月复利|季复利|连续复利|每月|每季|每年支付|年金|每年末|年初付|预付|费用率|税后|含税|税前|名义利率|变动利率|美元|港元|欧元|日元|非流动|[0-9]{4}年|上期|分期|折旧|残值|扣税|手续费|错误的是|不正确|以下哪项|下列|不考虑以外'
KINDS={'每股净资产':'share','每股股价':'share','每股收益':'share','单位变动成本':'price','销售单价':'price','年利率':'rate','折现率':'rate','期限':'years'}
def extract(text):
    if len(text)>600 or re.search(EXCLUDE,text) or len(set(re.findall(ENTITY,text)))>1:return None
    matches=list(TOKEN.finditer(text))
    if len(matches)<2:return None
    # 任何孤立数值或未知时间口径都可能影响运算，交回原问答流程。
    residue=TOKEN.sub(' ',text)
    residue=re.sub(r'(多少|几)(?:万元|亿元)[？?。]?$',r'\1',residue)
    if re.search(r'\d|%|％|上年|去年|前年|下年|上月|本月|[一二三四五六七八九十]年|万元|亿元|每[一百千万]+元',residue):return None
    values={}
    for m in matches:
        key=ALIASES[m['key']]
        unit=m['u'];n=number(m['n'])
        kind=KINDS.get(key,'cash')
        if key in values or abs(n)>D('1e15'):return None
        if kind=='rate':
            if unit not in ('%','％') or not -100<n<=100:return None
            n/=100
        elif kind=='years':
            if unit!='年' or n!=n.to_integral_value() or not 1<=n<=100:return None
        elif unit not in SCALE:return None
        else:n*=SCALE[unit]
        if kind in ('share','price') and unit!='元':return None
        values[key]=Cell(n,kind,m[0])
    target=text[matches[-1].end():].strip(' ，。；？?！、,')
    if not target or len(target)>56 or re.search('以及|并且|同时|分别|与|并解释|及其|和(?!多少|为|是|$)|、|或者',target):return None
    if re.search('下一|次年|前年|去年|上年|季度|月末|假定|若|每月|复利和单利',residue):return None
    if '上年收入' in values and not re.search('同比|增速|增长',target):return None
    return target,values

def run(steps,values):
    if not 1<=len(steps)<=4:raise ValueError('步数越界')
    store={**values,'1':Cell(D(1),'rate')}
    trace=[];used=set()
    with localcontext() as ctx:
        ctx.prec=38
        for i,(op,a,b) in enumerate(steps,1):
            if a==b or a not in store or b not in store:raise ValueError('引用无效')
            if i>1 and 'R'+str(i-1) not in (a,b):raise ValueError('未使用上一结果')
            A,B=store[a],store[b]
            x,y=A.value,B.value
            u,v=A.kind,B.kind
            used.update((a,b))
            if op in ('ADD','SUB','GT') and u==v:
                val=x+y if op=='ADD' else x-y if op=='SUB' else D(x>y)
                kind='bool' if op=='GT' else u
            elif op in ('PCT','RATIO') and u==v and y>0:
                kind='percent' if op=='PCT' else 'ratio'
                val=x/y
            elif op=='MUL' and (u,v) in [('cash','rate'),('rate','years')]:
                kind=u;val=x*y
            elif op=='POWER' and u=='rate' and v=='years' and x>0 and 1<=y<=100 and y==int(y):
                val=x**int(y);kind='rate'
            elif op=='DIV' and u=='cash' and v in ('price','rate') and y>0:
                val=x/y;kind='count' if v=='price' else 'cash'
            else:raise ValueError('非法操作、量纲或分母')
            if not val.is_finite() or abs(val)>D('1e26'):raise ValueError('结果越界')
            key='R'+str(i)
            store[key]=Cell(val,kind)
            trace.append((key,op,a,b,store[key]))
    return store[key],trace,used-{'1'}-{f'R{k}' for k in range(1,5)}

def validate(query,values,cell,used):
    """核对问题要找的量，与执行器独立检查财务恒等式。"""
    v={k:c.value for k,c in values.items()}
    z=cell.value
    def close(a,b):return abs(a-b)<=max(D('1e-12'),abs(b)*D('1e-22'))
    if used!=set(values):return False
    if '期限' in v:
        t=int(v['期限'])
        if '本金' in v:
            if v['本金']<=0 or not re.search('单利|复利',query):return False
            if '单利' in query and '复利' in query:return False
            if not re.search('终值|本息|本利|利息|收益|到期|拿回',query):return False
            # 按期展开余额，独立核验控制器的乘方或单利程序。
            balance=base=v['本金']
            for _ in range(t):
                balance+=(base if '单利' in query else balance)*v['年利率']
            only=bool(re.search('利息|收益',query)) and not re.search('本息|本利|终值',query)
            return cell.kind=='cash' and close(z+base if only else z,balance)
        if not re.search('现值|折现|NPV',query,re.I):return False
        net=bool(re.search('净现值|NPV',query,re.I))
        if net!=('初始投资' in v):return False
        amount=z+v.get('初始投资',0)
        for _ in range(t):amount*=1+v['折现率']
        return cell.kind=='cash' and close(amount,v['未来现金流'])
    checks=[
        ('毛利率|毛利占','percent',lambda:close((1-z)*v['营业收入'],v['营业成本'])),
        ('毛利|收入减去销售成本','cash',lambda:close(z+v['营业成本'],v['营业收入'])),
        ('净利率|净利润率|净利润占','percent',lambda:close(z*v['营业收入'],v['净利润'])),
        ('同比|增速|增长率','percent',lambda:close((1+z)*v['上年收入'],v['营业收入'])),
        ('资产负债率|负债占','percent',lambda:close(z*v['总资产'],v['总负债'])),
        ('速动|扣除存货','ratio',lambda:close(z*v['流动负债']+v['存货'],v['流动资产'])),
        ('流动比率|流动负债的几倍|覆盖流动负债','ratio',lambda:close(z*v['流动负债'],v['流动资产'])),
        ('营运|流动资产超过','cash',lambda:close(z+v['流动负债'],v['流动资产'])),
        ('市盈率|PE|每股收益的几倍','ratio',lambda:close(z*v['每股收益'],v['每股股价'])),
        ('市净率|PB|每股净资产的几倍','ratio',lambda:close(z*v['每股净资产'],v['每股股价'])),
        ('自由现金流|扣[除完]资本开支','cash',lambda:close(z+v['资本开支'],v['经营现金流'])),
        ('权益|净资产|资产扣除负债','cash',lambda:close(z+v['总负债'],v['总资产'])),
        ('期末|结余|最后剩','cash',lambda:close(z+v['现金流出'],v['期初余额']+v['现金流入'])),
        ('超限|超过投资限额|高于上限','bool',lambda:min(v.values())>=0 and bool(z)==(v['拟投资']>v['投资限额'])),
        ('保本|盈亏平衡','count',lambda:z>=0 and close(z*v['销售单价'],v['固定成本']+z*v['单位变动成本']))]
    for pattern,kind,check in checks:
        if re.search(pattern,query,re.I):return cell.kind==kind and check()
    return False

def display(c):
    if c.kind=='bool':return '已超限' if c.value else '未超限'
    if c.kind=='percent':return f'{c.value:.2%}'
    suffix={'cash':'元','price':'元/件','count':'件','ratio':'倍'}.get(c.kind,'')
    return fmt(c.value.quantize(D('.01'),rounding=ROUND_HALF_UP) if c.kind!='rate' else c.value.normalize())+suffix

def final_value(c,target):
    unit=re.search(r'(?:多少|几)(万元|亿元)$',target)
    if unit and c.kind=='cash':
        adjusted=c.value/SCALE[unit[1]]
        return fmt(adjusted.quantize(D('.000001'),rounding=ROUND_HALF_UP))+unit[1]+'（'+display(c)+'）'
    return display(c)

def same(c,s):
    s=s.strip(' 。')
    if c.kind=='bool':return s in (['是','超限','已超限'] if c.value else ['否','未超限'])
    m=re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\s*(元|万元|亿元|倍|件|%|％)?',s)
    if not m:return False
    unit=m[2] or ''
    if unit not in {'cash':SCALE,'ratio':('','倍'),'count':('件',''),'percent':('%','％')}[c.kind]:return False
    v=c.value*(100 if c.kind=='percent' else 1)/SCALE.get(unit,1)
    return v.quantize(D(m[1]),rounding=ROUND_HALF_UP)==D(m[1])

class Calculator:
    def __init__(self,folder):self.decoder=Decoder(folder)
    def plan(self,target,values):
        steps,p=self.decoder.predict([(target,values)])[0]
        def verify(seq):
            try:
                cell,trace,used=run(seq,values)
                if validate(target,values,cell,used):return cell,trace
            except (ValueError,KeyError,DecimalException):return None
        def feasible(seq):
            try:run(seq,values)
            except (ValueError,KeyError,DecimalException):return False
            return True
        if steps and p>=.70:
            result=verify(steps)
            if result:return *result,False
        # 根据执行结果剪枝，只接受通过量纲和反算检查的完整备选。
        for other in self.decoder.alternatives((target,values),feasible):
            if other==steps and p>=.70:continue
            result=verify(other)
            if result:return *result,other!=steps
        return None
    def solve(self,q,options=()):
        try:
            parsed=extract(q)
            if not parsed:return
            target,values=parsed
            program=self.plan(target,values)
            if not program:return
            cell,trace,retry=program
            lines=[]
            if options:
                hits=[i for i,t in enumerate(options) if same(cell,t)]
                if len(hits)!=1:return
                i=hits[0];lines.append('ABCD'[i]+'．'+options[i])
            lines.append('计算结果为 '+final_value(cell,target)+'。')
            if retry:lines.append('已重新选择计算步骤并通过反算。')
            signs=dict(ADD='+',SUB='−',MUL='×',DIV='÷',PCT='÷',RATIO='÷',POWER='^',GT='>')
            lines.extend(f'{k} = {a} {signs[op]} {b} = {display(c)}' for k,op,a,b,c in trace)
            lines.append('原文依据：'+'，'.join(c.raw for c in values.values()))
            return '\n'.join(lines)
        except (ValueError,KeyError,DecimalException):return
