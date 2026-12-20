import csv,io,hashlib,zipfile,sys
from pathlib import Path
from records import read_record
import numpy as np
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights
from torchvision.transforms.functional import gaussian_blur
from model import torch,backbone,Fusion
from manifest import pairs
from sklearn.metrics import f1_score

transform=MobileNet_V3_Small_Weights.DEFAULT.transforms()
def decode(v,t):
    x=transform(Image.open(io.BytesIO(v)).convert('RGB'))
    y=np.fromstring(t,sep=' ',dtype=np.float32)
    assert len(y)>=2048 and np.isfinite(y).all()
    return x,torch.nn.functional.adaptive_avg_pool1d(torch.from_numpy(y)[None],2048)

def prepare(dev=False):
    archive=Path('LMT.zip')
    if archive.exists() and archive.stat().st_size==3345334381:
        z=zipfile.ZipFile(archive)
        rows=pairs(z.namelist())
        read=z.read
    else:
        data={}
        for p in (['trainv','traint'] if dev else ['trainv','traint','testv','testt']):
            with open(p+'.bin','rb') as f:
                while (item:=read_record(f)):
                    if not item[0].endswith('/'): data[item[0]]=item[1]
        rows=pairs(Path("files.txt").read_text().splitlines()) if dev else pairs(data)
        read=data.__getitem__
    names=sorted(set(r[1] for r in rows))
    seen={}
    xs=[];ys=[];features=[];meta=[]
    net=backbone().cuda()
    for split,label,index,v,t in rows:
        if dev and split=="Testing":continue
        a,b=read(v),read(t)
        for raw in (a,b):
            key=hashlib.sha256(raw).digest()
            if seen.setdefault(key,split)!=split:raise ValueError('duplicate across splits '+v)
        x,y=decode(a,b)
        xs.append(x);ys.append(y)
        meta.append([names.index(label),0 if split=='Testing' else 1 if index<=8 else 2])
        if len(xs)==24:
            batch=torch.stack(xs).cuda()
            features.append(torch.stack([net(batch),net(gaussian_blur(batch,15,3.))]).cpu())
            xs.clear()
    assert not xs
    torch.save((torch.cat(features,1),torch.stack(ys),torch.tensor(meta)),'dev.pt' if dev else 'features.pt')

def run(smoke=False,test=False):
    if smoke:
        with open('image.bin','rb') as v,open('sample.bin','rb') as t:
            x,y=decode(read_record(v)[1],read_record(t)[1])
        net=backbone().cuda()
        f=net(torch.stack([x,gaussian_blur(x,15,3.)]).cuda())
        print('Real input format check',x.shape,y.shape,f.shape)
        features=f[:,None].expand(-1,8,-1)
        signals=y.repeat(8,1,1)
        meta=torch.tensor([[i%4,1+i//4] for i in range(8)])
    else:features,signals,meta=torch.load('features.pt' if test else 'dev.pt',weights_only=True)
    labels,split=meta.cuda().T
    tr=torch.where(split>0 if test else split==1)[0]
    ev=torch.where(split==0 if test else split==2)[0]
    x,blur=features.cuda()
    y=signals.cuda()
    y=(y-y[tr].mean())/y[tr].std().clamp_min(1e-6)
    results=[]
    for seed in ([17] if smoke else [17,42,73]):
        torch.manual_seed(seed)
        noisy=y[ev]+.5*torch.randn_like(y[ev])
        orders=[tr[torch.randperm(len(tr))] for _ in range(1 if smoke else 30)]
        for mode in ['vision','touch','concat','average','gate']:
            torch.manual_seed(seed)
            model=Fusion(mode).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            for order in orders:
                for ids in order.split(64):
                    opt.zero_grad()
                    loss=torch.nn.functional.cross_entropy(model(x[ids],y[ids]),labels[ids])
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                for condition,v,t in [('clean',x[ev],y[ev]),('blur',blur[ev],y[ev]),('noise',x[ev],noisy)]:
                    logits=model(v,t)
                    assert torch.isfinite(logits).all()
                    pred=logits.argmax(1).cpu().numpy()
                    truth=labels[ev].cpu().numpy()
                    results.append([seed,mode,condition,(pred==truth).mean(),f1_score(truth,pred,average='macro')])
            print(mode,'OK')
    if not smoke:
        with open('test.csv' if test else 'validation.csv','w',newline='') as f:
            w=csv.writer(f);w.writerow(['seed','mode','condition','accuracy','macro_f1']);w.writerows(results)
if __name__=='__main__':
    task=sys.argv[1]
    if task in ('prepare','dev'):prepare(task=='dev')
    elif task in ('smoke','validate','test'):run(task=='smoke',task=='test')
    else:raise ValueError(task)
