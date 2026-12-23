import csv,sys,json
from pathlib import Path
from fractions import Fraction
import numpy as np
HERE=Path(__file__).resolve().parents[1]; OUT=HERE/'experiments'/'results'
sys.path.insert(0,str(HERE.parent/'reply-value'/'code'))
from analyze import Replay
from scores import allocation
from cohort import dump
from blend import ranks,weights

def matched_difference(diff,replay):
    z=np.zeros_like(diff)
    for ix in replay.strata: z[ix]=diff[ix].mean()
    return z

def concordance(score,pre,delta,topics):
    pos=np.flatnonzero((pre==0)&(delta>0)); neg=np.flatnonzero((pre==0)&(delta==0))
    out={}
    for name,same in [('within',True),('across',False),('pooled',None)]:
        wins=ties=total=0
        for i in pos:
            for j in neg:
                if same is not None and (topics[i]==topics[j])!=same: continue
                total+=1; wins+=int(score[i]>score[j]); ties+=int(score[i]==score[j])
        contributing=sum(any(topics[i]==topic for i in pos) and any(topics[j]==topic for j in neg) for topic in set(topics)) if name=='within' else None
        out[name]=dict(contributing_topics=contributing,pairs=total,wins=wins,ties=ties,losses=total-wins-ties,auc=(wins+ties/2)/total if total else None)
    assert out['within']['pairs']+out['across']['pairs']==out['pooled']['pairs']
    return out

def test():
    p=concordance(np.array([1,1,0,2]),np.zeros(4),np.array([1,0,1,0]),np.array([0,0,1,1]))
    assert p['within']['pairs']==2 and p['within']['auc']==.25 and p['pooled']['pairs']==4
    from blend import weights as w
    assert w([0,2,4],[4,2,0],Fraction(1,2))==[Fraction(1,2)]*3
    print('pilot AUC and tie checks passed',flush=True)

def run(model,turn=2):
    with (OUT/f'{model}-turn{turn}-D.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    num=lambda k:np.array([float(r[k]) for r in rows]); t=num('topic').astype(int); pre=num('pre'); post=num('post'); d=post-pre
    replay=Replay(t,pre,post); H=num('H'); D=num('D'); R=num('R')
    ww={k:allocation(s,replay.groups) for k,s in [('H',H),('D',D),('R',R)]}
    for k in ww: assert np.allclose(ww[k],num('w_'+k),atol=1e-12)
    blend=np.zeros(len(t))
    for ix in replay.groups:
        blend[ix]=[float(v) for v in weights(ranks(H[ix]),ranks(D[ix]),Fraction(1,2))]
    ww['blend']=blend
    old=json.loads((OUT/'blend.json').read_text(encoding='utf8'))['arms'][model+f'-turn{turn}']
    assert abs(replay.summary((blend-ww['H'])*d)['mean']-old['half_vs_H']['mean'])<1e-12
    old=json.loads((OUT/'consensus.json').read_text(encoding='utf8'))[str(turn)][model]
    assert abs(replay.summary((ww['R']-ww['H'])*d)['mean']-old['policies']['consensus']['vs_H']['mean'])<1e-12
    result=dict(auc=concordance(D,pre,d,t),auc_H=concordance(H,pre,d,t),initial_errors=int((pre==0).sum()),repairs=int((d>0).sum()),harms=int((d<0).sum()),policies={})
    for name,w in ww.items():
        diff=w-ww['H']; m=matched_difference(diff,replay); residual=diff-m
        repair=(d>0); harm=(d<0); signed=diff*d
        assert np.allclose(replay.M@diff,0) and np.allclose(m*d+residual*d,signed)
        same_mass=0.; moved=0.
        for ix in replay.groups:
            moved+=np.maximum(diff[ix],0).sum()
            for y in (-1,0,1):
                q=diff[ix][d[ix]==y]; same_mass+=min(np.maximum(q,0).sum(),np.maximum(-q,0).sum())
        topics=[]
        for ix in replay.groups:
            change=float(signed[ix].mean())
            if abs(change)>1e-12:
                topics.append(dict(topic=int(t[ix[0]]),size=len(ix),effect=change,repair=float((diff[ix]*repair[ix]).mean()),harm=float((-diff[ix]*harm[ix]).mean()),changed=int((np.abs(diff[ix])>1e-12).sum()),transition_rows=int(((np.abs(diff[ix])>1e-12)&(d[ix]!=0)).sum())))
        result['policies'][name]=dict(effect=replay.summary(signed),repair=replay.summary(diff*repair),harm=replay.summary(-diff*harm),selection_component=replay.summary(m*d),selection_repair=replay.summary(m*repair),selection_harm=replay.summary(-m*harm),within_cell_component=replay.summary(residual*d),within_cell_repair=replay.summary(residual*repair),within_cell_harm=replay.summary(-residual*harm),changed_rows=int((abs(diff)>1e-12).sum()),changed_transition_rows=int(((abs(diff)>1e-12)&(d!=0)).sum()),changed_no_transition_rows=int(((abs(diff)>1e-12)&(d==0)).sum()),moved_expected_cases=float(moved),same_transition_max_moved=float(same_mass),expected_repair_change=float((diff*repair).sum()),expected_harm_change=float((diff*harm).sum()),active_topics=topics,changed_topics=int(sum(np.any(abs(diff[ix])>1e-12) for ix in replay.groups)),selection_nonzero_topics=int(np.sum(abs(replay.M@(m*d))>1e-12)),within_cell_nonzero_topics=int(np.sum(abs(replay.M@(residual*d))>1e-12)))
    return result
if __name__=='__main__':
    test()
    if '--test' in sys.argv: sys.exit()
    out={model:run(model) for model in ('qwen','llama')}; out.update({model+'_turn3':run(model,3) for model in ('qwen','llama')}); dump(OUT/'leverage.json',out)
    for model,v in out.items():
        print(model,'auc',v['auc'])
        for name,p in v['policies'].items(): print(name, 'effect',p['effect'],'repair',p['repair']['mean'],'harm',p['harm']['mean'],'selection',p['selection_component']['mean'],'within',p['within_cell_component']['mean'],'rows',p['changed_rows'],p['changed_transition_rows'],'mass',p['moved_expected_cases'],p['same_transition_max_moved'],'active',len(p['active_topics']))
