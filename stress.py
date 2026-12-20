"""Exploratory follow-up. Run after experiment.py prepare."""
import csv,torch
from model import Fusion
from sklearn.metrics import f1_score
features,y,meta=torch.load('features.pt',weights_only=True)
x,b=features.cuda()
z,s=meta.cuda().T
tr,te=torch.where(s>0)[0],torch.where(s==0)[0]
y=y.cuda()
y=(y-y[tr].mean())/y[tr].std()
assert len(te)==1080 and len(tr)==1080
with open('stress.csv','w',newline='') as out,open('trajectory.csv','w',newline='') as history:
 w=csv.writer(out); h=csv.writer(history)
 w.writerow('seed model aug condition accuracy f1 weight flip'.split())
 h.writerow('seed model aug epoch weight'.split())
 for seed in (17,42,73):
    torch.manual_seed(seed)
    eps=torch.randn_like(y[te])
    orders=[tr[torch.randperm(len(tr))] for _ in range(30)]
    wrong=te.view(108,10).roll(1,0).flatten()
    assert (z[wrong]!=z[te]).all()
    for kind in ['mean','gate','bounded','fixed75','vision']:
      for aug in [0,1]:
        torch.manual_seed(seed)
        m=Fusion('average' if kind in ('mean','vision','fixed75') else 'gate').cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        def forward(v,t):
            v,t=m.visual(v),m.touch(t)
            a=m.gate(torch.cat([v,t],1)) if kind in ('gate','bounded') else v.new_full((len(v),1),dict(mean=.5,fixed75=.75,vision=1.)[kind])
            if kind=='bounded':a=.25+.5*a
            return m.out(a*v+(1-a)*t),a
        torch.manual_seed(seed+200)
        for epoch,order in enumerate(orders,1):
            m.train()
            for ids in order.split(64):
                v,t=x[ids],y[ids]
                if aug:
                    u=torch.rand(len(ids),1,device='cuda')
                    v=torch.where(u<.25,b[ids],v)
                    t=t+.5*torch.randn_like(t)*(u>=.75).unsqueeze(2)
                opt.zero_grad()
                loss=torch.nn.functional.cross_entropy(forward(v,t)[0],z[ids])
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                h.writerow([seed,kind,aug,epoch,forward(x[tr],y[tr])[1].mean().item()])
        with torch.no_grad():
            cases=[('clean',x[te],y[te]),('blur',b[te],y[te]),('wrongT',x[te],y[wrong]),('wrongV',x[wrong],y[te]),('both',b[te],y[te]+.5*eps)]
            cases += [(str(q),x[te],y[te]+q*eps) for q in [.05,.1,.25,.5,1.]]
            for c,v,t in cases:
                logits,a=forward(v,t)
                assert torch.isfinite(logits).all()
                pred=logits.argmax(1)
                if c=='clean':ref=pred
                w.writerow([seed,kind,aug,c,(pred==z[te]).float().mean().item(),f1_score(z[te].cpu(),pred.cpu(),average='macro'),a.mean().item(),(pred!=ref).float().mean().item()])
        out.flush()
