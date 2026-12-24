"""Display paired topic estimates at the common half-turn cap."""
from pathlib import Path
import json, numpy as np
import matplotlib.pyplot as plt

def draw(folder):
    results=json.loads((Path(folder)/'turns.json').read_text(encoding='utf8'))
    titles={'q3_06':'Qwen3 0.6B','q3_17':'Qwen3 1.7B','q3_4':'Qwen3 4B','q3_8':'Qwen3 8B','q25_7':'Qwen2.5 7B','llama_8':'Llama 3.1 8B'}
    fg='#183449';muted='#506677';paper='#FCFCF9'
    fig,axes=plt.subplots(1,2,figsize=(11.2,5.2),facecolor=paper)
    fig.subplots_adjust(left=.175,right=.974,top=.73,bottom=.215,wspace=.13)
    fig.text(.034,.901,'The second follow-up helps the oracle more than the predictor',color=fg,fontsize=16,weight='bold')
    fig.text(.035,.835,'Change in assigned-intent accuracy (percentage points)   /   Same cap of 0.5 extra turns per case in each topic',color=muted,fontsize=10.4)
    for ax,(k,title,c) in zip(axes,[('oracle_episode','Hindsight oracle','#246591'),('forecast','Before seeing either reply','#A74128')]):
        ax.set_facecolor(paper)
        ax.set_xlim(-1,7.8);ax.set_ylim(5.48,-.52);ax.set_xticks(range(0,7,1))
        ax.set_yticks(np.arange(6),list(titles.values()) if ax is axes[0] else ['']*6)
        ax.tick_params(axis='both',length=0,pad=7,labelsize=10,colors=muted)
        if ax is axes[0]:ax.get_yticklabels()[2].set_weight('bold')
        for sp in ax.spines.values():sp.set_visible(False)
        ax.axhspan(1.56,2.44,color='#EBF0F2',zorder=0)
        ax.axvline(0,color='#81949D',lw=1.25)
        ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=10,color=c)
        for i,m in enumerate(titles):
            s=results[m]['contrasts'][k+'_two_minus_'+k+'_one']['accuracy']
            point,lo,hi=100*np.array([s['estimate'],*s['ci95']])
            ax.plot([lo,hi],[i,i],lw=2.3,solid_capstyle='round',color=c)
            ax.scatter(point,i,s=67,zorder=3,facecolor=c,edgecolor='white',lw=1)
            ax.text(7.69,i,f'{point:+.2f}',color=fg,ha='right',va='center',weight='bold' if i==2 else 'normal',fontsize=10)
    fig.text(.035,.078,'449 logged cases across 51 topics. Lines show paired 95% topic intervals conditional on the fitted predictions.',fontsize=9.5,color=muted)
    fig.text(.035,.038,'Exploratory comparisons without adjustment for multiple tests. The shaded row identifies the primary reader.',fontsize=9.5,color=muted)
    return fig

if __name__=='__main__':
    import sys
    fig=draw(sys.argv[1])
    with Path(sys.argv[2]).open('xb') as f:fig.savefig(f,format='png',dpi=150)
    plt.close(fig)
