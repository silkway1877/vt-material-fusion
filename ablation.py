import torch,csv
from model import Fusion
from sklearn.metrics import f1_score
features,y,meta=torch.load('features.pt',weights_only=True)
labels,split=meta.cuda().T
tr,ev=torch.where(split>0)[0],torch.where(split==0)[0]
x,blur=features.cuda()
y=y.cuda()
y=(y-y[tr].mean())/y[tr].std()
assert all((labels[ev].reshape(-1,10)==torch.arange(108,device='cuda')[:,None]).flatten())
with open('ablation.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['seed','mode','drop','condition','accuracy','macro_f1','visual_weight'])
 for seed in [17,42,73]:
    torch.manual_seed(seed)
    noisy=y[ev]+.5*torch.randn_like(y[ev])
    orders=[tr[torch.randperm(len(tr))] for _ in range(30)]
    for mode in ['average','gate']:
      for drop in [0,.2]:
        torch.manual_seed(seed)
        model=Fusion(mode).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        torch.manual_seed(seed+100)
        for order in orders:
            for ids in order.split(64):
                u=torch.rand(len(ids),1,device='cuda')
                v=x[ids]*(u>=drop/2)
                t=y[ids]*((u<drop/2)|(u>=drop)).unsqueeze(-1)
                opt.zero_grad()
                loss=torch.nn.functional.cross_entropy(model(v,t),labels[ids])
                loss.backward()
                opt.step()
        model.eval()
        rolled=ev.view(-1,10).roll(1,1).flatten()
        with torch.no_grad():
            for c,v,t in [('clean',x[ev],y[ev]),('blur',blur[ev],y[ev]),('noise',x[ev],noisy),('shift',x[ev],y[rolled])]:
                p=model(v,t).argmax(1).cpu().numpy()
                a=model.gate(torch.cat([model.visual(v),model.touch(t)],1)).mean().item() if mode=='gate' else .5
                z=labels[ev].cpu().numpy()
                w.writerow([seed,mode,drop,c,(z==p).mean(),f1_score(z,p,average='macro'),a])
