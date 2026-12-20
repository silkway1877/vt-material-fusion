import torch,numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import csv
f,t,m=torch.load('features.pt',weights_only=True)
z,s=m.numpy().T
s=(s==0).astype(int)
with open('domain.csv','w',newline='') as out:
 w=csv.writer(out);w.writerow(['feature','fold','auc','accuracy'])
 for name,x in [('vision',f[0]),('pooled',t[:,0]),('moments',torch.load('stats.pt',weights_only=True)[1][:,:2]),('stats',torch.load('stats.pt',weights_only=True)[1]),('spectrum',torch.load('probe.pt',weights_only=True)[1])]:
    for i,(a,b) in enumerate(GroupKFold(6).split(z,s,z)):
        assert not set(z[a])&set(z[b])
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
        model.fit(x.numpy()[a],s[a])
        q=model.predict_proba(x.numpy()[b])[:,1]
        w.writerow([name,i,roc_auc_score(s[b],q),((q>=.5)==s[b]).mean()])

