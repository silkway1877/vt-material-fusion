import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
out=Path('paper_v3') if Path('paper_v3').is_dir() else Path('.')
d=pd.read_csv('stress.csv')
h=pd.read_csv('trajectory.csv')
for df,key,n in [(d,'condition',300),(h,'epoch',900)]:
 assert len(df)==n and not df.duplicated(['model','aug','seed',key]).any() and not df.isna().any().any()
d.groupby(['model','aug','condition'])[['accuracy','f1','flip','weight']].agg(['mean','std']).to_csv('stress_summary.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors=['#007a79','#b74c21','#264478','#79518b']
models=['mean','gate','bounded','fixed75']
names=['Mean','Gate','Bounded','Fixed 75%']
fig,ax=plt.subplots(1,2,figsize=(7,2.65))
for i,m in enumerate(models):
 a=h[(h.model==m)&(h.aug==0)].groupby('epoch').weight.mean()
 r=d[(d.model==m)&(d.aug==0)].groupby('condition').accuracy.mean()
 style=dict(color=colors[i],ls=['-','-','-','--'][i],lw=1.6)
 ax[0].plot(a.index,a.values,label=names[i],**style)
 ax[1].plot([0,.05,.1,.25,.5,1],100*r[['clean','0.05','0.1','0.25','0.5','1.0']],marker=['o','s','^','x'][i],ms=4,**style)
ax[0].set(xlabel='Training epoch',ylabel='Mean visual weight',ylim=(.46,1.03),title='(a) Gate saturation')
ax[1].set(xlabel='Noise standard deviation',ylabel='Test accuracy (%)',title='(b) Tactile noise')
for a in ax:a.grid(axis='y',alpha=.22)
fig.legend(loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=(0,.1,1,1))
fig.savefig(out/'curves.pdf',bbox_inches='tight')
fig,ax=plt.subplots(figsize=(3.45,2.35))
for aug in [0,1]:
 v=d[(d.condition=='wrongT')&(d.aug==aug)].groupby('model').flip.mean()[models]*100
 bars=ax.barh(np.arange(4)+(.18 if aug else -.18),v,.34,color=['#264478','#007a79'][aug],label=['Clean training','Augmented'][aug])
 ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
ax.set(yticks=np.arange(4),yticklabels=names,xlim=(0,28),xlabel='Predictions changed (%)')
ax.legend(loc='lower center',bbox_to_anchor=(.4,1),ncol=2,frameon=False,fontsize=8)
fig.tight_layout(pad=.2)
fig.savefig(out/'swap.pdf',bbox_inches='tight')
# Plot the raw observations before pooling. Use either full archive or local ranges.
import zipfile,io
from PIL import Image
from records import read_record
from manifest import pairs
if Path('LMT.zip').stat().st_size==3345334381:
 z=zipfile.ZipFile('LMT.zip')
 rows=pairs(z.namelist())
 get=z.read
else:
 rows=pairs(Path('files.txt').read_text().splitlines())
 wanted={n for s,m,i,v,t in rows if s=='Training' and i==1 for n in (v,t)}
 cache={}
 for f in ['trainv.bin','traint.bin']:
  with open(f,'rb') as stream:
   while (item:=read_record(stream)):
    if item[0] in wanted:cache[item[0]]=item[1]
 get=cache.__getitem__
examples=[r for r in rows if r[0]=='Training' and r[2]==1]
print([r[1] for r in examples][::10])
fig,axes=plt.subplots(2,3,figsize=(6.8,2.65),gridspec_kw={'height_ratios':[1.2,1]})
for j,(idx,label) in enumerate([(10,'Rubber mesh'),(30,'Stainless steel'),(70,'Foam plate')]):
 _,m,_,v,t=examples[idx]
 axes[0,j].imshow(Image.open(io.BytesIO(get(v))))
 axes[0,j].set_title(label,fontsize=10)
 axes[0,j].axis('off')
 y=np.fromstring(get(t),sep=' ')
 axes[1,j].plot(np.linspace(0,1,len(y)),y,color=colors[j],lw=.45,rasterized=True)
 axes[1,j].set_xlabel('Record fraction')
 axes[1,j].tick_params(labelsize=7)
axes[1,0].set_ylabel('FSR2')
fig.tight_layout(pad=.35)
fig.savefig(out/'samples.pdf',dpi=240,bbox_inches='tight')
