import numpy as np, torch,csv
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import f1_score
_,y,m=torch.load('features.pt',weights_only=True)
z,s=m.numpy().T
u=y[:,0].numpy()
def summary(u):
 a=[]
 for k in (0,1,4,16,64,256):
    d=u if k==0 else abs(u[:,k:]-u[:,:-k])
    a.extend([d.mean(1),d.std(1),*np.quantile(d,[.01,.05,.1,.25,.5,.75,.9,.99],axis=1)])
 return np.stack(a,axis=1)
a=torch.load('stats.pt',weights_only=True)[1].numpy()
np.savez('lag.npz',a=a[:,::10],s=s)
with open('transfer.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['features','eval','accuracy','macro'])
 for name,x in [('raw',a),('long',np.c_[a[:,:10],a[:,50:]]),('pool',summary(u)),('spectrum',torch.load('probe.pt',weights_only=True)[1].numpy())]:
    for label,fit,ev in [('dev',s==1,s==2),('matched',s==1,s==0),('full',s>0,s==0)]:
        model=make_pipeline(StandardScaler(),SVC(C=10,gamma='scale'))
        model.fit(x[fit],z[fit])
        pred=model.predict(x[ev])
        w.writerow([name,label,(pred==z[ev]).mean(),f1_score(z[ev],pred,average='macro')])
