"""中文金融问答入口，支持选择题、概念解释与财务比率计算。"""
import re,json,argparse
from decimal import Decimal
from pathlib import Path
import numpy as np
import torch
from evidence import Index,fit,clean,gram,topic,lgb,joint_net
from language import load_writer,train_writer

def ratio_explanation(text):
    """严格限定两项同单位、单一期间的财务比率，其他问题交给检索。"""
    if re.search('上年|同比|环比|增长|下降|预计|去年|合并|分别|调整|变为|负数|减少|增加',text):return
    for target,a,b,subtract in [('毛利率','营业收入','营业成本',True),
                                  ('资产负债率','负债总额','资产总额',False),
                                  ('流动比率','流动资产','流动负债',False)]:
        if target not in text:continue
        def find(name):
            return re.findall(r'(?<!非)'+name+r'\s*(?:为|是|=|：)?\s*([0-9]+(?:\.[0-9]+)?)\s*(亿元|万元|元)?',text)
        u,v=find(a),find(b)
        if len(u)!=1 or len(v)!=1 or len(re.findall(r'[0-9]+(?:\.[0-9]+)?',text))!=2:continue
        if u[0][1]!=v[0][1]:return '两项金额的单位不一致，请统一单位后再计算。'
        x,y=Decimal(u[0][0]),Decimal(v[0][0])
        denominator=x if subtract else y
        if not denominator:return '分母为零，无法计算这个比率。'
        if subtract:
            return f'毛利为 {x} − {y} = {x-y}{u[0][1]}。用毛利除以营业收入，毛利率为 {(x-y)/x:.2%}。'
        if target=='流动比率':
            return f'流动比率为 {x} ÷ {y} ≈ {x/y:.2f}。每 1 元流动负债对应约 {x/y:.2f} 元流动资产。'
        return f'资产负债率为 {x} ÷ {y} ≈ {x/y:.2%}。每 100 元资产对应约 {100*x/y:.2f} 元负债。'

class Finance:
    def __init__(self,rows,folder,*,rollback=False,structured=False,programs=None):
        torch.set_num_threads(3)
        self.folder=folder
        self.structured=structured
        self.programs=programs
        if programs is not None:
            from execute import Calculator
            self.calculator=Calculator(programs)
        self.filings=folder/'sources.db'
        self.index=Index(rows)
        self.writer=load_writer(folder)
        self.engine=None
        if rollback and not (folder/'verifier.pt').is_file():
            raise FileNotFoundError('实验目录缺少撤回验证器')
        if (folder/'controller.pt').exists():
            from recurrent import Engine
            self.engine=Engine(folder)
            if not rollback:self.engine.cfg.pop('verifier',None)
        else:
            self.ranker=lgb.Booster(model_str=(folder/'rank.txt').read_text('utf8'))
            self.ensemble=torch.load(folder/'joint.pt',map_location='cpu',weights_only=True)
            self.nets=[]
            for weights in self.ensemble['weights']:
                net=joint_net(len(self.ensemble['mu']))
                net.load_state_dict(weights)
                self.nets.append(net.eval())
        self.sentences=[]
        for i,(_,_,_,a) in enumerate(rows):
            for t in re.split('[。！？；\n]',a):
                t=re.sub('^[A-D]项[，、：]', '',t.strip()).replace('【','').replace('】','')
                t=re.sub(r'(是指|包括|属于)\1',r'\1',t)
                if 10<=len(t)<=145 and not re.search('选项|本题|题干|[A-D]项|故选|题中|题意|上述|甲公司|乙公司|该公司|[0-9]{3,}万|[A-D]错误',t):
                    self.sentences.append((t,i))

    def predict(self,pairs):
        x=self.index.features(pairs)
        if self.engine is not None:
            z,self.trace,self.safe=self.engine.run(self.engine.prepare(x))
            return z.numpy()
        baseline=self.ranker.predict(x.reshape(-1,x.shape[-1]),raw_score=True,num_threads=3).reshape(-1,4)

        with torch.inference_mode():
            normalized=((torch.from_numpy(x)-self.ensemble['mu'])/self.ensemble['std']).clamp(-4,4)
            other=torch.stack([m(normalized) for m in self.nets]).mean(0).squeeze(-1).numpy()
        w=self.ensemble['mix']
        return (1-w)*baseline+w*other

    def explain(self,question):
        core=topic(re.sub('请|什么是|是什么|如何理解|解释一下|简单解释|通俗地|为什么|简述|有哪些|有什么关系|的定义','',question))
        words=gram(core)
        candidates={}
        if not words:return '请提供具体的金融概念或交易背景。'
        definition=bool(re.search('什么是|是什么|如何理解|定义|解释一下',question))
        context={i:w for i,w in self.index.nearest([(core,[])])[0]}
        for s,i in self.sentences:
            if i not in context and core not in s:continue
            if core in s and not core.startswith('非') and '非'+core in s:continue
            if re.search(r'\d+[-+*/÷×]\d+|[=＝]\d+[.0-9]*%',s) and not re.search(r'\d',question):continue
            overlap=len(words&gram(clean(s)))/len(words)
            if overlap<.30:continue
            if '为什么' in question and overlap<.55:continue
            direct=s.startswith(core)
            defines=direct and bool(re.match('是指|指的是|指|是|为|等于|[=＝]|的计算公式',s[len(core):]))
            precise=direct and bool(re.match('是指|指的是|是由于|指|是由',s[len(core):]))
            score=.45*precise+overlap+.4*(core in clean(s))+.24*context.get(i,0)+.4*direct+.9*defines
            if definition and not defines and not direct:score-=.4
            candidates[s]=(score,i)
        if not candidates:return '训练资料中缺少足够相关的依据，请补充具体条件。'
        best=sorted(candidates,key=lambda s:-candidates[s][0])[:12]
        if definition and candidates[best[0]][0]<1.5:
            return '没有查到直接定义，请补充所属业务场景。'
        lm=self.writer.score(question,best)
        choices=sorted(range(len(best)),key=lambda i:-(candidates[best[i]][0]+.045*float(lm[i])))
        selected=[]
        for j in choices:
            s=best[j]
            if selected and (definition or candidates[s][0]<.72 or '简述' in question):continue
            if any(len(gram(s)&gram(t))/max(1,min(len(gram(s)),len(gram(t))))>.5 for t in selected):continue
            selected.append(s)
            if len(selected)==2:break
        return '\n'.join(f'{s}。〔训练解析 {candidates[s][1]+1}〕' for s in selected)

    def reply(self,text):
        programs=getattr(self,'programs',None)
        if programs is not None and text.startswith('年报 '):
            from annual import lookup
            return lookup(programs/'annual.db',text)
        if programs is not None and text.startswith('表格问答 '):
            from table_rows import lookup
            if not (programs/'table.txt').is_file():return '尚未训练表格证据排序器。'
            return lookup(programs,text)
        if self.structured and text.startswith('财报问答 '):
            from passage import answer
            return answer(self.folder,self.filings,text)
        if text.startswith('财报 '):
            from filings import lookup
            return lookup(self.filings,text)
        if text.startswith('草稿 '):return '未核实的生成草稿，可能有误。\n'+self.writer.draft(text[3:])
        split=re.split(r'(?:^|\s)([A-D])[.、．]\s*',text.strip())
        parts=split[::2]
        labels=''.join(split[1::2])
        if programs is not None and labels in ('','AB','ABCD') and all(parts):
            calculation=self.calculator.solve(parts[0],parts[1:])
            if calculation:return calculation
        if self.structured:
            from facts import solve
            if labels in ('AB','ABCD') and all(parts):
                result=solve(parts[0],parts[1:])
            else:
                result=solve(text) if not labels else None
            if result:return result
        if programs is not None and not labels and re.search(r'[0-9一二三四五六七八九十]+(?:万|亿)?元',text) and re.search(
                '单利|复利|现值|贴现|终值|市盈率|市净率|速动比率|净营运|营运资本|自由现金流|保本|盈亏平衡|NPV',text,re.I):
            return '未能核验计算，请明确金额、期限和利率口径，或将多个问题分开输入。'
        if not (self.structured and labels):
            calc=ratio_explanation(text)
            if calc:return calc
        if labels in ('AB','ABCD') and all(parts):
            opts=parts[1:]*(4//len(labels))
            k=int(self.predict([(parts[0],opts)])[0,:len(labels)].argmax())
            detail=''
            if self.engine is not None:
                path=' → '.join(['','措辞复核','检索证据复核'][abs(j)]+('（已撤回）' if j<0 else '')
                                for j in self.trace[0].tolist() if j)
                detail='\n复核路径：'+(path or ('分差超过修正上界' if self.safe[0] else '预期收益不足'))
            definition=re.match(r'^(?:请问)?什么是([^？?。]{2,20})[？?]?$',parts[0])
            query=parts[0] if definition else parts[0]+' '+parts[k+1]
            evidence=self.explain(query)
            return 'ABCD'[k]+'．'+parts[k+1]+detail+'\n相关资料（供核对）\n'+evidence
        return self.explain(text)

def chat(rows,folder,*,rollback=False,structured=False,programs=None):
    m=Finance(rows,folder,rollback=rollback,structured=structured,programs=programs)
    print('金融问答。可输入概念问题或带两个、四个选项的单选题，例如“题目 A. 选项 B. 选项”。空行退出。')
    while True:
        try:q=input('提问 > ').strip()
        except (EOFError,KeyboardInterrupt):break
        if not q:break
        print(m.reply(q))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--train-count',type=int)
    p.add_argument('--recurrent',action='store_true',help='训练递归复核器和三层字符生成器')
    p.add_argument('--rollback',action='store_true',help='使用三折验证器和加宽的生成器')
    p.add_argument('--structured',action='store_true',help='开启单题事实记忆和财报证据问答')
    p.add_argument('--programs',type=Path,help='控制器及选配年报和表格模型目录')
    p.add_argument('--reports',type=Path,help='补充年报续写样本，UTF-8 JSON 二元数组列表')
    args=p.parse_args()
    if args.rollback and args.train_count and not args.recurrent:
        p.error('训练撤回机制时请同时指定 --recurrent')
    rows=json.loads(args.data.read_text('utf8'))
    if args.train_count:
        n=args.train_count
        if not 100<=n<=len(rows) or any(len(o)!=4 or len(y)!=4 or sum(y)!=1 for q,o,y,a in rows[:n]):
            raise ValueError('请先排列至少 100 道四选一训练题，每题使用四位答案掩码。')
        args.folder.mkdir(parents=True,exist_ok=False)
        reports=json.loads(args.reports.read_text('utf8')) if args.reports else None
        train_writer([(q,a) for q,o,y,a in rows if len(a)>=12],args.folder,large=args.recurrent,wide=args.rollback,report_pairs=reports)
        if args.recurrent:
            from recurrent import train
            index=Index([r for i,r in enumerate(rows) if i>=n or i%7])
            x=index.features([r[:2] for r in rows[:n]])
            train(x,np.array([r[2] for r in rows[:n]]),args.folder)
            if args.rollback:
                from verify_update import calibrate
                del index,x
                calibrate(rows,n,args.folder)
        else:
            fit(rows,n,args.folder)
    else:chat(rows,args.folder,rollback=args.rollback,structured=args.structured,programs=args.programs)
