"""检查专家退出条件、数据时间边界与参赛预测格式。"""
import datetime as dt
import unittest
import pandas as pd
import torch
from compete import verify,phase,q
from router import State,inputs,paths,settled,route

class Checks(unittest.TestCase):
    def test_program_executor(self):
        from execute import extract,run,validate,D,display,final_value
        q,v=extract('期限2年，折现率10%，未来现金流121万元，初始投资90万元，项目净现值？')
        steps=[('ADD','1','折现率'),('POWER','R1','期限'),('DIV','未来现金流','R2'),('SUB','R3','初始投资')]
        c,trace,refs=run(steps,v)
        self.assertTrue(validate(q,v,c,refs))
        self.assertEqual(c.value,D('100000'))
        self.assertEqual(display(c),'100000元')
        target,_=extract('期限2年，折现率10%，未来现金流121万元，初始投资90万元，项目净现值为多少万元？')
        self.assertEqual(final_value(c,target),'10万元（100000元）')
        self.assertEqual(len(trace),4)
        with self.assertRaises(ValueError):run([('DIV','未来现金流','R4')],v)
        with self.assertRaises(ValueError):run([('ADD','未来现金流','期限')],v)
        with self.assertRaises(ValueError):run(steps+[steps[-1]],v)
        self.assertIsNone(extract('本金1万元，期限3年，年利率5%，按月复利终值？'))

    def test_semantic_checks(self):
        from execute import extract,run,validate
        q,v=extract('营业收入60元，营业成本18元，毛利率？')
        c,_,u=run([('SUB','营业收入','营业成本')],v)
        self.assertFalse(validate(q,v,c,u))
        self.assertIsNone(extract('营业收入60元，营业成本18元，每百元营业收入的毛利是多少？'))

    def test_program_search(self):
        from execute import Calculator,extract
        class BadFirst:
            def predict(self,rows):return [([('RATIO','每股收益','每股股价')],.99)]
            def alternatives(self,row,feasible):
                p=[('RATIO','每股股价','每股收益')]
                return [p] if feasible(p) else []
        c=Calculator.__new__(Calculator)
        c.decoder=BadFirst()
        q='每股收益3元，每股股价45元，市盈率？'
        self.assertIn('重新选择',c.solve(q))
        self.assertTrue(c.solve(q,['3倍','15倍']).startswith('B'))
        self.assertIsNone(c.solve(q,['15倍','15.00倍']))

    def test_annual_mask(self):
        from annual import topic,PATTERN,TOPICS
        s='本年度按合同约定确认营业收入。'
        self.assertEqual(TOPICS[topic(s)],'营收')
        self.assertNotIn('营业收入',PATTERN.sub(' ',s))
        self.assertEqual(topic('营业收入和净利润'),-1)

    def test_report_scope(self):
        import sqlite3,tempfile
        from contextlib import closing
        from pathlib import Path
        from annual import lookup,tokenize,TOPICS
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'annual.db'
            with closing(sqlite3.connect(path)) as db:
                db.execute('CREATE VIRTUAL TABLE docs USING fts5(code,yr,words,title UNINDEXED,line UNINDEXED,sentence UNINDEXED,url UNINDEXED,probs UNINDEXED)')
                for k,s in enumerate(['子公司实现营业收入3亿元','本集团实现营业收入 12.4亿元，同比增长10%。']):
                    db.execute('INSERT INTO docs VALUES (?,?,?,?,?,?,?,?)',('000002','2023',tokenize(s),'年报',k+1,s,'来源',bytes(4*len(TOPICS))))
                db.commit()
            self.assertIn('本集团',lookup(path,'年报 000002 2023 营业收入'))
            self.assertIn('未检出',lookup(path,'年报 000002 2022 营业收入'))

    def test_passage_features(self):
        from passage import features
        question='What was revenue in 2009?'
        hit=features(question,'Revenue in 2009 was $4 million.')
        miss=features(question,'Revenue in 2010 was $5 million.')
        self.assertGreater(hit[0],miss[0])
        self.assertEqual(hit[6:8],[1,0])
        self.assertEqual(miss[6:8],[0,1])

    def test_structured_entry(self):
        from reason import Finance
        m=Finance.__new__(Finance)
        m.structured=True
        self.assertIn('20.00%',m.reply('上年营收5亿元，本年营收6亿元，收入同比增长率？'))
        self.assertTrue(m.reply('营业收入100万元，营业成本65万元，毛利率？ A. 30% B. 35%').startswith('B'))

    def test_verified_financial_memory(self):
        from facts import solve,Memory
        q='某公司上年度营业收入10亿元，本年度营业收入120000万元，本年度营业成本9亿元。请计算收入同比增长率和本年度毛利率，并解释两者之间的区别。'
        memory=Memory(q)
        values,lines=memory.resolve(['同比','毛利率'])
        self.assertEqual([float(a.value) for a in values],[.20,.25])
        self.assertIs(values[1].deps[0],memory.computed['毛利'])
        self.assertTrue(all(q[f.span[0]:f.span[1]]==f.quote for f in memory.source))
        self.assertIn('25.00%',solve(q))
        self.assertIn('20.00%',solve('2023年甲公司收入100万元，2024年甲公司收入120万元。收入同比？'))
        self.assertIn('30.00%',solve('甲公司收入10万元，成本7万元，乙公司收入8万元，成本1万元。甲公司毛利率？'))

    def test_conflicting_financial_memory(self):
        from facts import solve
        for q in ['甲公司收入10万元，乙公司成本5万元，毛利率？','收入10元，收入12元，成本6元，毛利率？',
                  '2020年收入8万元，2023年收入15万元，收入同比增长率？',
                  '上年收入0元，本年收入12元，收入同比增长率？','流动资产8元，流动负债0元，流动比率？']:
            self.assertIn('无法核验',solve(q))
        self.assertIsNone(solve('什么是流动比率？'))
        self.assertIsNone(solve('收入5万元，成本3万元，毛利率？',['40%','40.0%']))
        self.assertTrue(solve('投资限额十万元，拟投资十万元。是否超限？',['是','否']).startswith('B'))
        self.assertTrue(solve('净利润12万元，收入1亿元，净利率？',['12%','0.12%']).startswith('B'))

    def test_rejected_update_preserves_state(self):
        from recurrent import Reasoner,route as review
        torch.manual_seed(123)
        net=Reasoner().eval()
        x=torch.randn(48,4,435)
        prior=torch.randn(48,4)
        gate=dict(mu=torch.zeros(14),std=torch.ones(14),coef=torch.zeros(14),bias=-1.)
        opts=dict(mode='both',early=False)
        z,trace,_=review([net],x,prior,verifier=gate,**opts)
        self.assertTrue((trace==torch.tensor([-1,-2])).all())
        torch.testing.assert_close(z,review([net],x,prior,mode='base')[0])
        gate['coef'][-1]=2.
        z,trace,_=review([net],x,prior,verifier=gate,**opts)
        self.assertTrue((trace==torch.tensor([-1,2])).all())
        h,y=net.begin(x)
        _,delta=net.review(x,h,1)
        torch.testing.assert_close(z,.75*y+.25*prior+delta)
        gate['bias']=1.
        accepted=review([net],x,prior,verifier=gate,**opts)[0]
        torch.testing.assert_close(accepted,review([net],x,prior,**opts)[0])

    def test_allocation_lag(self):
        from quant.allocation import allocation
        days=pd.date_range("2019-01-01",periods=90,freq="7D")
        series=[(str(d.date()),0.,.01) for d in days]
        day=days[-1]+pd.Timedelta(days=112)
        r=allocation(day,series)
        self.assertEqual(r,allocation(day,series[:-1]))
        self.assertEqual(r[1],series[-2][0])

    def test_filings(self):
        from filings import build,lookup
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root:
            f=Path(root)/'sections.parquet'
            row=dict(ticker='XYZ',text='Our revenue changed in the following way. '*15,
                document_url='https://www.sec.gov/Archives/example',company_name='Example',
                filed_date='2024-01-01',accession_number='test',section='business')
            pd.DataFrame([row,row,dict(row,ticker='ABC',document_url='https://example.com')]).to_parquet(f)
            p=Path(root)/'sources.db'
            self.assertEqual(build([f],p)['passages'],1)
            self.assertIn('revenue',lookup(p,'财报 XYZ 营收'))
            self.assertNotIn('Archives',lookup(p,'财报 ABC revenue'))

    def test_shared_memory(self):
        from recurrent import Reasoner,route as review,RADIUS
        torch.manual_seed(125)
        model=Reasoner().eval()
        x=torch.randn(128,4,435)
        prior=torch.randn(128,4)*2
        init=review([model],x,prior,weight=.25,mode='base')[0]
        z,path,safe=review([model],x,prior,weight=.25,cost=-100)
        full,steps,_=review([model],x,prior,weight=.25,cost=-100,early=False)
        self.assertTrue(safe.any() and (~safe).any())
        self.assertTrue(torch.equal(z.argmax(1),full.argmax(1)))
        self.assertTrue(torch.all((full-init).abs()<=RADIUS+1e-6))
        self.assertEqual(int(path[safe].sum()),0)
        self.assertTrue(torch.all(steps.sort(1).values==torch.tensor([1,2])))
        perm=[2,0,3,1]
        swapped=review([model],x[:,perm],prior[:,perm],weight=.25,cost=-100)[0]
        torch.testing.assert_close(swapped,z[:,perm])
        self.assertFalse(review([model],x,prior,cost=100)[1].any())

    def test_recurrent_training(self):
        from recurrent import Reasoner
        model=Reasoner()
        loss=model.objective(torch.randn(24,4,435),torch.arange(24)%4)
        loss.backward()
        for param in model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_limit(self):
        o=torch.tensor([[1.2,0.,-1.,-2.],[1.21,0.,0.,0.],[0.,0.,0.,0.]])
        self.assertEqual(settled(o).tolist(),[False,True,False])

    @torch.no_grad()
    def test_all_orders(self):
        torch.manual_seed(30)
        m=State().eval()
        o=torch.randn(512,4)*2
        v=torch.rand(512,4,4)
        n=torch.ones(512)
        s=torch.randn_like(o)
        x=torch.randn(512,4,9)
        safe=settled(o)
        self.assertTrue(safe.any() and (~safe).any())
        for h,z,g in paths(m,o,[inputs(o,v,n),inputs(o,v,n,s=s),inputs(o,v,n,x=x)]):
            self.assertTrue(torch.equal(z[safe].argmax(1),o[safe].argmax(1)))
        m.gain[-1].weight.zero_()
        m.gain[-1].bias.fill_(1)
        a,b=route(m,o,v,n,lambda i:s[i],lambda i:x[i],False)
        c,d=route(m,o,v,n,lambda i:s[i],lambda i:x[i])
        self.assertTrue(torch.equal(a,c))
        self.assertEqual(int(b.sum()-d.sum()),2*int(safe.sum()))

    def test_csv(self):
        ref=pd.DataFrame(dict(numerai_ticker=list('ABCD')))
        ok=ref.assign(prediction=[0,.2,.3,1])
        verify(ok,ref)
        for bad in [ok.iloc[::-1].reset_index(drop=True),ok.assign(prediction=float('nan')),
                    ok.assign(prediction=1.1),ok.assign(numerai_ticker=list('AAAB')),ok.assign(extra=1)]:
            with self.assertRaises(ValueError):verify(bad,ref)

    def test_cutoff(self):
        now=dt.datetime.now(dt.timezone.utc)
        d=dt.timedelta(seconds=1)
        m=dict(target=q.TARGET,openTime=now-d,closeStakingTime=now+d)
        self.assertEqual(phase(m,now,True),'REGULAR')
        self.assertEqual(phase(m,now+d,True),'LATE_CHECK_WEBSITE')
        with self.assertRaises(ValueError):phase(m,now,False)
        with self.assertRaises(ValueError):phase(dict(m,target='changed'),now,True)

    def test_delay(self):
        date=pd.Timestamp('2026-01-01')
        history=[[(date-pd.Timedelta(days=i)).date().isoformat(),100,0,0,0] for i in range(138,109,-1)]
        _,cut,n=q.weights(date,history)
        self.assertEqual(n,26)
        self.assertEqual((date-pd.Timestamp(cut)).days,113)

    def test_expanded(self):
        import numpy as np
        from quant.expanded import extra,blend
        rng=np.random.default_rng(31)
        x=rng.normal(size=(60,12))
        a,b=rng.normal(size=(2,60,2))
        z=extra(x,a,b)
        perm=rng.permutation(len(z))
        np.testing.assert_allclose(extra(x[perm],a[perm],b[perm]),z[perm])
        np.testing.assert_allclose(blend(z,z,0),q.normal(z))

    def test_evidence(self):
        from evidence import Index,negative
        import numpy as np
        self.assertTrue(negative("下列说法不正确的是"))
        options=["存货","商誉","无形资产","固定资产"]
        rows=[[f"流动资产题目{i}",options,[1,0,0,0],"流动资产包括原材料和存货。"] for i in range(48)]
        model=Index(rows)
        pair=rows[0][:2]
        self.assertNotIn(0,[i for i,w in model.nearest([pair])[0]])
        v=model.features([pair])[0]
        np.testing.assert_allclose(v[::-1],model.features([(pair[0],options[::-1])])[0],atol=1e-5)

    def test_explanation(self):
        from reason import ratio_explanation
        self.assertIn('35.00%',ratio_explanation('营业收入100万元，营业成本65万元，毛利率多少？'))
        self.assertIn('不一致',ratio_explanation('流动资产50万元，流动负债30元，流动比率？'))
        self.assertIn('分母为零',ratio_explanation('负债总额8，资产总额0，求资产负债率'))
        self.assertIsNone(ratio_explanation('营业收入100，营业成本60，同比增长5%，毛利率？'))

    def test_writer(self):
        from language import Writer
        m=Writer('现金流动资产')
        x,y=m.pair('现金','资产')
        self.assertEqual(len(x),len(y))
        self.assertEqual(y[:3],[0,0,0])
        self.assertEqual(y[-1],2)
        self.assertEqual(m.tokens("陌"),[1])

if __name__=='__main__':unittest.main()
