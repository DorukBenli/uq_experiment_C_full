"""Rebuild the paired interval plot from the validated replay tables."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
out=Path(__file__).resolve().parents[1]/'experiments/results'
read=lambda m,t:json.loads((out/f'{m}-turn{t}.json').read_text())
data=[read(m,t) for t in [2,3] for m in ['qwen','llama']]
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#162a40','axes.labelcolor':'#344c63'})
fig=plt.figure(figsize=(12.5,5.35),dpi=150,facecolor='white')
a=fig.add_axes([.174,.19,.25,.57])
b=fig.add_axes([.525,.19,.44,.57])
fig.text(.035,.914,"Most follow-ups received zero estimated decision value",fontsize=19,weight='bold')
fig.text(.035,.852,"ClariQ  /  51 topics  /  half of conversations selected per topic in expectation",fontsize=11,color='#516379')
for ax in (a,b):
    ax.set_ylim(-.5,3.5)
    ax.axhline(1.5,ls='-',color='#cfdae3',lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=7,labelsize=10,colors='#455b6c')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e4e9ed',lw=1)
a.set_title("Fraction tied at zero",fontsize=12,loc='left',weight='bold',pad=10)
a.set_xlim(0,1)
a.set_xticks([0,.5,1],['0%','50%','100%'])
a.set_yticks([3,2,1,0],['Turn 2   ·   Qwen','Llama','Turn 3   ·   Qwen','Llama'])
b.set_ylim(-.5,3.5)
b.set_yticks([])
b.set_xlim(-4.9,2.1)
b.set_xticks([-4,-3,-2,-1,0,1,2])
b.xaxis.set_major_formatter(FuncFormatter(lambda x,i:f'{x:+.0f}' if x else '0'))
b.axvline(0,lw=1.25,color='#43566b')
b.set_title('Accuracy difference from entropy, percentage points',fontsize=12,loc='left',weight='bold',pad=10)
for i,d in enumerate(data):
    y=3-i
    a.barh(y,1,height=.43,color='#e8eff4')
    a.barh(y,d['zero_B']/d['n'],height=.43,color='#284865')
    a.text(.04,y,f"{d['zero_B']} of {d['n']}",va='center',color='white',weight='bold',size=10)
    for k,offset,col,label,marker in [('B',.14,'#b44a26','Decision value','o'),('S2',-.14,'#027970','Spherical gain','D')]:
        x=d['policies'][k]['vs_entropy']
        v=x['mean']*100
        l,h=np.array(x['ci95'])*100
        b.errorbar(v,y+offset,xerr=[[v-l],[h-v]],color=col,fmt=marker,lw=1.8,capsize=3,markersize=6,label=label if i==0 else None)
b.legend(loc='lower left',bbox_to_anchor=(.00,-.305),ncol=2,frameon=False,fontsize=10,handlelength=1.5)
fig.text(.035,.046,'Intervals use 10,000 paired topic resamples.',fontsize=10,color='#516379')
fig.savefig(out/'comparison.png')
