import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
out=Path('paper_v4') if Path('paper_v4').exists() else Path('.')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
d=pd.concat([pd.read_csv(f+'.csv') for f in ['probe','stats','pooled','fixed']])
c=pd.concat([pd.read_csv(f+'.csv') for f in ['conflict','stats_conflict','pooled_conflict','fixed_conflict']])
assert len(d)==270 and len(c)==1300
assert not d.duplicated(['encoder','mode','condition','seed']).any()
assert not c.duplicated(['encoder','mode','trial','seed']).any()
r=d.groupby(['encoder','mode','condition'])[['acc','f1','alpha']].agg(['mean','std'])
r.to_csv('encoder_summary.csv')
g=c.groupby(['encoder','mode','seed'])[['flip','tv']].mean().reset_index()
g.groupby(['encoder','mode'])[['flip','tv']].agg(['mean','std']).to_csv('conflict_summary.csv')
teal,red,navy='#00796e','#b44d24','#20466b'
fig,axes=plt.subplots(1,2,figsize=(7,2.55))
lag=np.load('lag.npz')
for take,label,color in [(lag['s']>0,'Training',navy),(lag['s']==0,'Testing',red)]:
 v=lag['a'][take,1:]
 q=np.percentile(v,[5,50,95],axis=0)
 axes[0].plot(range(7),q[1],color=color,label=label,marker='.',lw=1.4)
 axes[0].fill_between(range(7),q[0],q[2],color=color,alpha=.13)
axes[0].set(yscale='log',xticks=range(7),xticklabels=[1,4,16,64,256,1024,4096],xlabel='Lag (samples)',ylabel='Mean absolute difference',title='(a) Structure across time scales')
axes[0].legend(frameon=False,fontsize=8)
a=pd.read_csv('transfer.csv').pivot(index='features',columns='eval',values='accuracy').loc[['spectrum','raw','long','pool']]
for i,(key,label,color) in enumerate([('dev','Internal',navy),('matched','Official',red)]):
 axes[1].bar(np.arange(4)+.18*(2*i-1),100*a[key],.36,label=label,color=color)
axes[1].set(xticks=range(4),xticklabels=['Spectral','Raw','Long lag','Pooled'],ylabel='Accuracy (%)',ylim=(0,84),title='(b) Same fit, different evaluation sets')
axes[1].legend(frameon=False,fontsize=8)
fig.tight_layout(pad=.5)
fig.savefig(out/'shift.pdf',bbox_inches='tight')
fig,ax=plt.subplots(1,2,figsize=(7,2.7))
for i,m in enumerate(['average','gate','bounded','fixed75']):
 a=d[(d.encoder=='pooled')&(d['mode']==m)].pivot(index='seed',columns='condition',values='acc')
 for j,(cond,col) in enumerate([('clean',navy),('blur',red),('mask',teal)]):
    ax[0].errorbar(i+(j-1)*.2,100*a[cond].mean(),yerr=100*a[cond].std(),fmt='o',capsize=3,color=col,label=['Clean','Blur','Mask'][j] if i==0 else None)
 v=g[(g.encoder=='pooled')&(g['mode']==m)]
 ax[1].scatter(v.flip*100,v.tv*100,s=23,color=[navy,red,teal,'#825290'][i],label=['Mean','Gate','Bounded','Fixed'][i],marker=['o','x','s','^'][i])
ax[0].set(xticks=range(4),xticklabels=['Mean','Gate','Bounded','Fixed'],ylabel='Accuracy (%)',ylim=(22,100),title='(a) Recognition with pooled statistics')
ax[1].set(xlabel='Top-1 decisions changed (%)',ylabel='Total variation (%)',title='(b) Cross-identity substitutions')
for a in ax:a.legend(frameon=False,fontsize=7,ncol=3 if a==ax[0] else 2,loc='upper left' if a==ax[1] else 'lower left');a.grid(axis='y',alpha=.18)
fig.tight_layout(pad=.5)
fig.savefig(out/'responses.pdf',bbox_inches='tight')
print(r.loc['pooled'])

