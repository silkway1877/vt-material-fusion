import torch, numpy as np, csv,io,zipfile
from pathlib import Path
from records import read_record
from manifest import pairs
from model import Fusion,backbone
from experiment import transform
from PIL import Image
from torch import nn
from sklearn.metrics import f1_score

def load():
 if Path('LMT.zip').stat().st_size==3345334381:
    z=zipfile.ZipFile('LMT.zip');rows=pairs(z.namelist());get=z.read
 else:
    data={}
    for p in ['trainv','testv','traint','testt']:
        with open(p+'.bin','rb') as f:
            while (r:=read_record(f)):
                if not r[0].endswith('/'):data[r[0]]=r[1]
    rows=pairs(data); get=data.__getitem__
 net=backbone().cuda()
 masks=[];spec=[];batch=[]
 for split,label,num,v,t in rows:
    a=transform(Image.open(io.BytesIO(get(v))).convert('RGB'))
    a[:,56:168,56:168]=0
    batch.append(a)
    if len(batch)==24:
        masks.append(net(torch.stack(batch).cuda()).cpu());batch=[]
    u=np.fromstring(get(t),sep=' ')
    desc=[]
    for lag in (0,1,4,16,64,256,1024,4096):
        a=u if lag==0 else abs(u[lag:]-u[:-lag])
        desc.extend([a.mean(),a.std(),*np.quantile(a,[.01,.05,.1,.25,.5,.75,.9,.99])])
    spec.append(desc)
 torch.save((torch.cat(masks),torch.tensor(spec,dtype=torch.float32)),'stats.pt')

if not Path('stats.pt').exists():load()
mask,spec=torch.load('stats.pt',weights_only=True)
features,y,meta=torch.load('features.pt',weights_only=True)
x,b=features.cuda()
z,s=meta.cuda().T
tr,te=torch.where(s>0)[0],torch.where(s==0)[0]
mask=mask.cuda()
def norm(q,dim):
 q=q.cuda()
 return (q-q[tr].mean(dim))/q[tr].std(dim).clamp_min(1e-6)
spec=norm(spec,0);y=norm(y,None)
assert (z[te].reshape(108,10)==torch.arange(108,device='cuda')[:,None]).all()
rng=np.random.default_rng(2026)
perms=[]
while len(perms)<20:
 p=rng.permutation(108)
 if (p!=np.arange(108)).all():perms.append(te.reshape(108,10)[p].flatten())
with open('stats.csv','w',newline='') as out,open('stats_conflict.csv','w',newline='') as swap:
 w=csv.writer(out); h=csv.writer(swap)
 w.writerow('seed encoder mode condition acc f1 alpha'.split())
 h.writerow('seed encoder mode trial flip tv'.split())
 for seed in (17,42,73,101,227):
    torch.manual_seed(seed)
    orders=[tr[torch.randperm(len(tr))] for _ in range(30)]
    for enc in ['stats']:
     for mode in ['vision','touch','average','gate','bounded']:
        if mode=='vision' and enc=='stats': continue
        torch.manual_seed(seed)
        m=Fusion('gate' if mode=='bounded' else mode)
        t=y
        if enc=='stats':
            t=spec
            m.touch=nn.Sequential(nn.Linear(80,128),nn.ReLU(),nn.Linear(128,128),nn.LayerNorm(128))
        m.cuda()
        def forward(v,r):
            if mode in ['vision','touch']:return m(v,r),None
            a,c=m.visual(v),m.touch(r)
            g=.5 if mode=='average' else torch.sigmoid(m.gate[0](torch.cat([a,c],1)))
            if mode=='bounded':g=.25+.5*g
            return m.out(g*a+(1-g)*c),g
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for order in orders:
            for ids in order.split(64):
                opt.zero_grad()
                loss=nn.functional.cross_entropy(forward(x[ids],t[ids])[0],z[ids])
                loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for name,v in [('clean',x),('blur',b),('mask',mask)]:
                logits,g=forward(v[te],t[te])
                assert torch.isfinite(logits).all()
                if name=='clean':ref=logits.softmax(1)
                pred=logits.argmax(1)
                w.writerow([seed,enc,mode,name,(pred==z[te]).float().mean().item(),f1_score(z[te].cpu(),pred.cpu(),average='macro'),float(g.mean()) if torch.is_tensor(g) else g])
            if mode not in ['vision','touch']:
                for j,perm in enumerate(perms):
                    q=forward(x[te],t[perm])[0].softmax(1)
                    h.writerow([seed,enc,mode,j,(q.argmax(1)!=ref.argmax(1)).float().mean().item(),.5*(q-ref).abs().sum(1).mean().item()])
        out.flush();swap.flush()
