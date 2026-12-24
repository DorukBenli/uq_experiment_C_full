"""Compact tables and an accuracy plot for the Colab and local analyses."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
names={'q3_06':'Qwen3 0.6B','q3_17':'Qwen3 1.7B','q3_4':'Qwen3 4B','q3_8':'Qwen3 8B','q25_7':'Qwen2.5 7B','llama_8':'Llama 3.1 8B'}

def read(folder,file):return json.loads((Path(folder)/file).read_text(encoding='utf8'))
def ci(x):return f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'

def tables(dest):
    peers=read(dest,'peer-results.json')
    base={};primary={};risk={};control={};ceiling={};mixture={}
    for m,label in names.items():
        r=read(dest,m+'.json');p=r['policies']['UU'];s=p['accuracy']
        base[label]=[p['direct'],s['random'],s['H'],s['B'],s['MI'],s['scalar'],s['hidden'],s['joint'],s['history'],s['oracle']]
        a=r['primary']
        primary[label]=[ci(a['MU']),ci(a['MR']),ci(a['L']),a['reversal']]
        pr=peers['readers'][m];z=pr['accuracy']
        risk[label]=[s['error'],s['ensemble_H'],s['joint_risk'],s['lexical'],z['helper_error'],z['helper_ridge'],z['peer_error'],z['peer_joint'],ci(pr['delta_H']['peer_error'])]
        control[label]=[a['zeros_B'],a['switched_pp']]+[r['arms'][arm][0] for arm in ('D_U','D_R','D_C','T_U','T_R','T_C')]
        repl=r['policies']['EU']['accuracy'];ee=r['policies']['EE']['accuracy']
        ceiling[label]=[s['oracle'],repl['oracle'],ee['oracle'],ci(r['vs_UU']['EU']['oracle']),ci(r['vs_UU']['EE']['oracle']),ci(p['delta_H']['joint']),p['regret']['joint'][0]]
    for code,desc in [('base','4B only'),('U','Six readers'),('URC','Six readers × three cues')]:
        a=peers['mixtures'][code];s=a['accuracy']
        mixture[desc]=[a['direct'],a['ask'],s['random'],s['H'],s['history'],s['oracle'],ci(a['vs_base']['oracle']) if code!='base' else 'Reference']
    def tab(a,cols):return pd.DataFrame.from_dict(a,orient='index',columns=cols).round(2)
    return {
        'Accuracy at a half budget (%)':tab(base,['Direct','Random','Entropy','Bayes','MI','Scalar','Hidden','Joint','History oracle','Episode oracle']),
        'Primary test · Bayes minus entropy (pp) with simultaneous intervals':tab(primary,['Original direct','Repeated request','Change','Reversal']),
        'Pre-reply checks · accuracy (%) and change from entropy (pp)':tab(risk,['1 − max','Cue entropy','Risk probe','Text','Helper error','Helper ridge','Peer error','Peer joint','Peer error Δ [95%]']),
        'Wording checks · 450 cases, accuracy by action (%)':tab(control,['Zero B count','Mass moved (pp)','Direct U','Direct R','Direct C','Reply U','Reply R','Reply C']),
        'Changing the available answers · ceilings (%) and differences (pp)':tab(ceiling,['Original','Direct mixed','Both mixed','Direct mix Δ [95%]','Both mixed Δ [95%]','Joint − H [95%]','Joint regret']),
        'Different compute budgets · individual vs pooled answers (%)':tab(mixture,['Direct','Reply','Random','Entropy','History oracle','Episode oracle','Ceiling Δ [95%]'])
    }

def draw(dest):
    keys=list(names)
    results=[read(dest,m+'.json')['policies']['UU'] for m in keys]
    yy=np.arange(len(keys))[::-1]
    colors={'random':'#8291A3','H':'#AD511D','joint':'#006C70','oracle':'#162B45'}
    labels={'random':'Random half','H':'Entropy','joint':'Joint predictor','oracle':'Hindsight oracle'}
    fig,(left,right)=plt.subplots(1,2,figsize=(12.2,5.55),gridspec_kw={'width_ratios':[1.65,1]})
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.137,right=.966,top=.68,bottom=.19,wspace=.18)
    fig.text(.03,.91,'How much of the possible gain can we predict?',fontsize=18,weight='bold',color='#132C43')
    fig.text(.03,.848,'450 recorded exchanges · 51 topics · equal topic weights · half of each topic selected in expectation',color='#3E5266',fontsize=10.5)
    for ax in [left,right]:
        ax.spines[:].set_visible(False)
        ax.set_ylim(-.65,5.65);ax.set_yticks(yy)
        ax.tick_params(axis='both',length=0,pad=7,labelcolor='#263B50',labelsize=10)
        ax.grid(axis='x',color='#E5E9EE',lw=.85);ax.set_axisbelow(True)
        ax.axhspan(2.55,3.45,color='#EDF6F5',zorder=-3)
        ax.axhline(1.5,color='#C0CAD4',lw=.8,ls='--',zorder=-1)
    left.set_yticklabels(list(names.values()));right.set_yticklabels([])
    left.set_title('Assigned intent accuracy (%)',loc='left',pad=11,fontsize=11,weight='bold',color='#163650')
    right.set_title('Joint minus entropy (pp)',loc='left',pad=11,fontsize=11,weight='bold',color='#163650')
    markers=['o','^','s','D'];pos=[-.14,0,.14,0]
    handles=[]
    for y,result in zip(yy,results):
        a=result['accuracy']
        left.plot([a['random'],a['oracle']],[y,y],lw=2.5,color='#CED7DD',zorder=1)
    for k,mark,offset in zip(labels,markers,pos):
        left.scatter([v['accuracy'][k] for v in results],yy+offset,c=colors[k],s=53,marker=mark,zorder=3,ec='white',lw=.7)
        handles.append(Line2D([],[],ls='',marker=mark,ms=7,color=colors[k],label=labels[k]))
    left.margins(x=.08)
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.021,.785),ncol=4,frameon=False,fontsize=10,handletextpad=.35,columnspacing=2)
    ci_values=np.array([v['delta_H']['joint'] for v in results])
    right.axvline(0,color='#7E909D',lw=1.3)
    right.hlines(yy,ci_values[:,1],ci_values[:,2],color=colors['joint'],lw=2.2)
    right.scatter(ci_values[:,0],yy,s=46,marker='o',color=colors['joint'],ec='white',lw=.7,zorder=3)
    right.margins(x=.12)
    fig.text(.03,.057,'Lines on the right show paired 95% topic intervals conditional on the fitted predictions. The shaded row is the primary reader.',fontsize=9.5,color='#455B6D')
    return fig

def export(dest,folder):
    folder=Path(folder);folder.mkdir(exist_ok=False,parents=True)
    for i,(title,df) in enumerate(tables(dest).items()):
        df.to_csv(folder/f'table-{i+1}.csv',encoding='utf8')
    fig=draw(dest);fig.savefig(folder/'headroom.png',dpi=160);plt.close(fig)
