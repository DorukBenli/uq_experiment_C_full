"""Descriptive paired differences with the number of topics that change value."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
root=Path(__file__).resolve().parents[1]/'experiments/results'
read=lambda n:json.loads((root/(n+'.json')).read_text(encoding='utf8'))
r=read('consensus')
d=read('evidence')['arms']
b=read('blend')['arms']
ink='#193445'
slate='#486174'
teal='#00756d'
clay='#a54f2d'
fig,ax=plt.subplots(figsize=(12,7.65),dpi=146)
fig.subplots_adjust(left=.368,right=.796,bottom=.148,top=.806)
ax.set(xlim=(-2.38,2.38),ylim=(-.75,18.8),yticks=[],xticks=range(-2,3))
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=9,labelsize=11,colors=slate)
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:'0' if x==0 else f'{x:+.0f}'))
ax.set_axisbelow(True)
ax.grid(axis='x',color='#dce4e8',lw=.7)
ax.axvline(0,lw=1.5,color=ink)
fig.text(.035,.928,'Which scores improved on entropy?',fontsize=22,fontweight='bold',color=ink)
fig.text(.035,.88,'Half of each topic’s exchanges selected in expectation. Each row compares the same reader on the same histories.',fontsize=11,color=slate)
def col(x,y,s,**kwargs):
    ax.text(x,y,s,transform=ax.get_yaxis_transform(),va='center',clip_on=False,**kwargs)
for x,label,align in [(-.775,'Exchange','left'),(-.481,'Score','left'),(.5,'Accuracy difference, percentage points','center'),(1.08,'Change','center'),(1.29,'Topics + / −','center')]:
    col(x,19.44,label,ha=align,fontsize=10.5,fontweight='bold',color=slate)
for group,(m,t) in enumerate([('qwen','2'),('llama','2'),('qwen','3'),('llama','3')]):
    k=m+'_turn'+t
    z=b[k.replace('_','-')]
    entries=[('Two readers',r[t][m]['policies']['consensus']['vs_H']),
             ('Direct check',d[k]['vs_H']),('Equal blend',z['half_vs_H']),('Fitted blend',z['crossfit_vs_H'])]
    y=18-group*5
    col(-.775,y-.55,m.capitalize(),fontsize=13,color=ink,fontweight='bold')
    col(-.775,y-1.70,'Turn '+t,fontsize=11,color=slate)
    if group>0:
        ax.plot([-.775,1.43],[y+1,y+1],transform=ax.get_yaxis_transform(),color='#d4dfe2',lw=.85,clip_on=False)
    for j,(label,rec) in enumerate(entries):
        a=100*rec['mean']
        low,high=[v*100 for v in rec['ci95']]
        pos,neg=rec['topics_pos_neg']
        color=teal if a>0 else clay
        ax.errorbar(a,y-j,xerr=[[a-low],[high-a]],fmt='o',color=color,lw=1.6,ms=6,capsize=3)
        col(-.481,y-j,label,fontsize=10.6,color=ink)
        col(1.08,y-j,f'{a:+.2f}'.replace('-','−'),fontsize=11,color=color,ha='center',fontweight='bold')
        col(1.29,y-j,f'{pos} / {neg}',fontsize=10.5,color=ink,ha='center')
fig.text(.035,.057,'Bars show unadjusted 95% paired topic bootstrap intervals, conditional on the fitted weights. Topic counts show improvements',fontsize=10,color=slate)
fig.text(.035,.03,'and declines among 51 topics. The remaining topics had no change. The fitted blend uses weights chosen on the other 50 topics.',fontsize=10,color=slate)
fig.savefig(root/'effects.png')
