import datetime as dt
import unittest
import pandas as pd
import torch
from compete import verify,phase,q
from router import State,inputs,paths,settled,route

class Checks(unittest.TestCase):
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

if __name__=='__main__':unittest.main()
