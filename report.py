import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
name=sys.argv[1]
d=pd.read_csv(name+'.csv')
assert len(d)==45 and not d.duplicated(['mode','condition','seed']).any()
s=d.groupby(['mode','condition'])[['accuracy','macro_f1']].agg(['mean','std'])
s.to_csv(name+'_summary.csv')
a=s.accuracy['mean'].unstack()[['clean','blur','noise']].loc[['vision','touch','concat','average','gate']]
print(a.round(4))
ax=(a*100).plot.bar(figsize=(9,4.6),color=['#164560','#138579','#DF914B'],width=.78,rot=0)
ax.set(ylim=(0,105),ylabel='Accuracy (%)',xlabel='',title='LMT-108  /  '+name.title()+' accuracy over three seeds')
ax.set_xticklabels(['Vision','Touch','Concatenation','Mean','Gate'])
ax.legend(['Clean','Visual blur','Tactile noise'],loc='upper center',bbox_to_anchor=(.5,-.09),ncol=3,frameon=False)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(name+'.png',dpi=180)
