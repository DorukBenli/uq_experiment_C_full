"""Compute all notebook tables directly from the generated strings and the frozen scores."""
from pathlib import Path
import json
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import entr
from scipy.stats import rankdata


def clean(value):
    return ' '.join(unicodedata.normalize('NFKC',str(value)).casefold().split())


def matches(value,reference):
    t=clean(value)
    return int(bool(t) and '?' not in t and t==clean(reference))


def scored(folder):
    path,=list(Path(folder).glob('*.jsonl'))
    rows=[]
    for line in path.read_text(encoding='utf8').splitlines():
        r=json.loads(line)
        a,b=r['answers']
        def both(k): return (matches(r[k],a)+matches(r[k],b))/2
        d,p=both('direct'),both('placebo')
        t=(matches(r['reply1'],a)+matches(r['reply2'],b))/2
        independent=(both('reply1')+both('reply2'))/2
        x,y,z=r['p1'],r['p2'],r['p0']
        m=(x+y)/2
        h=lambda s: entr(s)+entr(1-s)
        v=min(abs(x-.5),abs(y-.5)) if (x-.5)*(y-.5)<0 else 0.
        regret=abs(m-.5) if z==.5 else 2*abs(m-.5) if (m-.5)*(z-.5)<0 else 0.
        rows.append(dict(ID=r['source_id'],archive=r['dataset'],same=not r['different'],
                         pair=tuple(r['candidate_years']),direct=d,unresolved=p,truth=t,
                         gain=t-p,practical=t-d,alignment=t-independent,
                         echo=int(clean(r['placebo']) in set(map(clean,r['candidate_years']))),
                         generic=both('generic_reminder') if 'generic_reminder' in r else np.nan,
                         S=v+regret,V=v,JS=h(m)-(h(x)+h(y))/2,entropy=h(z),ask=r['ask']))
    df=pd.DataFrame(rows)
    assert not df.duplicated(['ID','archive','pair']).any()
    assert (df.loc[df.same,'alignment']==0).all()
    return df


def allocation(frame,score):
    s=-frame[score].to_numpy()
    lower=rankdata(s,method='min')-1
    upper=rankdata(s,method='max')
    w=np.clip((len(s)*.5-lower)/(upper-lower),0,1)
    assert np.isclose(w.sum(),len(s)/2)
    return (frame.unresolved+w*frame.gain).mean()


def score_table(arms):
    results=[]
    for name,df in arms.items():
        row={'Reader and records':name,'States':len(df)}
        row.update({k:100*allocation(df,k) for k in ['S','JS','V','entropy','ask']})
        row['Random']=100*(df.unresolved+.5*df.gain).mean()
        row['Oracle']=100*allocation(df,'gain')
        row['S − JS (pp)']=row['S']-row['JS']
        results.append(row)
    return pd.DataFrame(results).set_index('Reader and records').round(2)


def same_answers(pair,source_only=True):
    u,r=pair
    keys=['ID','archive','pair','same']
    assert u[keys].equals(r[keys])
    subset=u.same & (u.archive.eq('situated') if source_only else True)
    return u.loc[subset],r.loc[subset]


def paired_table(studies):
    result=[]
    for name,(a,b) in studies.items():
        row={'Study':name,'Same-answer states':len(a)}
        for k,field in [('Echo','echo'),('Unresolved','unresolved'),('Truthful','truth'),('Gain','gain')]:
            row[k+' (%)' if field!='gain' else k+' (pp)']=f'{100*a[field].mean():.1f} → {100*b[field].mean():.1f}'
        row['Gain reduction (pp)']=round(100*(a.gain-b.gain).mean(),2)
        result.append(row)
    return pd.DataFrame(result).set_index('Study')


def confirmation(pairs):
    rows=[]
    for name,(a,b) in pairs.items():
        assert len(a)==a.ID.nunique()==402
        estimates={'Gain reduction':a.gain-b.gain,'Unresolved change':b.unresolved-a.unresolved,
                   'Truthful change':b.truth-a.truth,'Over generic cue':b.unresolved-a.generic,
                   'Echo reduction':a.echo-b.echo,'Direct change':b.direct-a.direct}
        import random
        rng=random.Random(20261224)
        idx=np.array([[rng.randrange(len(a)) for _ in range(len(a))] for _ in range(5000)])
        for label,y in estimates.items():
            x=100*y.to_numpy()[np.argsort(a.ID.to_numpy())]
            low,high=np.quantile(x[idx].mean(1),[.025,.975])
            rows.append([name,label,x.mean(),low,high])
    return pd.DataFrame(rows,columns=['Reader','Contrast','Change (pp)','Lower 95%','Upper 95%']).set_index(['Reader','Contrast']).round(2)


def plot_confirmation(pairs):
    fig,axes=plt.subplots(1,2,figsize=(11,4.9),sharey=True)
    colors=['#17675d','#a54a29']
    for ax,(model,(a,b)) in zip(axes,pairs.items()):
        ax.set_title(model,loc='left',weight='bold',fontsize=13,pad=12)
        for j,(label,v) in enumerate([('Unresolved',[a.unresolved.mean(),b.unresolved.mean()]),
                                       ('Truthful',[a.truth.mean(),b.truth.mean()])]):
            bars=ax.bar(np.arange(2)+.18*(2*j-1),100*np.asarray(v),.34,
                        color=colors[j],label=label,zorder=3)
            ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=10)
        ax.set_xticks([0,1],['Original prompt','Question repeated'])
        ax.set_ylim(0,106)
        ax.grid(axis='y',color='#e3e6ea',zorder=0)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0,pad=6)
    axes[0].set_ylabel('Exact-match accuracy (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.99,.99),frameon=False,ncol=2)
    fig.text(.04,.94,'Does a truthful reply still help?',fontsize=17,weight='bold',color='#162d40')
    fig.text(.04,.875,'402 new source questions where both candidate years have the same answer.',fontsize=11)
    fig.text(.04,.045,'The unresolved reply keeps both years possible. The truthful reply names the intended year.',color='#485764',fontsize=10)
    fig.subplots_adjust(left=.085,right=.975,top=.735,bottom=.16,wspace=.16)
    return fig
