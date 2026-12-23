import sys, json, csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent/'reply-value'/'code'))
from extension import second, third
from cohort import top, dump, load, ORIGINAL
from scores import unit, H, js, allocation
from analyze import Replay, DRAWS, SEED

def score(p,q,ids,candidate=None):
    p,q=unit(p),unit(q)
    k=ids.index(candidate if candidate is not None else top(dict(zip(ids,p))))
    mask=np.arange(len(p))!=k
    a=float(p[mask].sum()); b=float(q[mask].sum()); m=(p+q)/2
    return dict(H=float(H(p)),own_risk=a,peer_risk=b,consensus=(a+b)/2,
                pooled_H=float(H(m)),pooled_risk=float(1-m.max()),JS=js(p,q),
                disagreement=float(top(dict(zip(ids,p)))!=top(dict(zip(ids,q)))))

def run(turn):
    get=second if turn==2 else third
    data={m:list(get(m)) for m in ('qwen','llama')}
    original={m:{x['id']:x for x in load(ORIGINAL/f'{m}.jsonl')} for m in ('qwen','llama')}
    assert len(data['qwen'])==len(data['llama'])
    for a,b in zip(*data.values()): assert a[0]['id']==b[0]['id'] and a[0]['options']==b[0]['options']
    keys=('request','q1','a1') if turn==2 else ('request','q1','a1','q2','a2')
    groups={}
    for i,(x,*_) in enumerate(data['qwen']):
        key=json.dumps([[x[k] for k in keys],x['options']],ensure_ascii=False,sort_keys=True)
        groups.setdefault(key,[]).append(i)
    history_ix=[None]*len(data['qwen'])
    for group,ix in enumerate(groups.values()):
        for i in ix: history_ix[i]=(group,ix)
    out={}
    for model,peer in [('qwen','llama'),('llama','qwen')]:
        inp=data[model]; other=data[peer]; rows=[]
        for i,((x,p,post,_),(_,q,_,_)) in enumerate(zip(inp,other)):
            ids=[o['id'] for o in x['options']]
            assert set(ids)==set(p)==set(q)==set(post)
            pv=unit([p[j] for j in ids]); qv=unit([q[j] for j in ids])
            z=score(pv,qv,ids)
            group,ix=history_ix[i]
            # Average priors from all records with identical visible history and menu; preserve each record's outcome.
            pp=np.mean([unit([inp[j][1][k] for k in ids]) for j in ix],axis=0)
            qq=np.mean([unit([other[j][1][k] for k in ids]) for j in ix],axis=0)
            z.update({'history_'+k:v for k,v in score(pp,qq,ids,top(p)).items()})
            stage=original[model][x['id']]['stages']['pre' if turn==2 else 'post']
            z['full_vocab_entropy']=np.mean([stage[o]['full_vocab_entropy_nats'] for o in ('forward','reverse')])
            pooled=(pv+qv)/2
            assert abs((z['consensus']-z['pooled_risk'])-(pooled.max()-pooled[ids.index(top(p))]))<1e-12
            assert 0<=z['consensus']<=1+1e-12
            rows.append(dict(id=x['id'],topic=x['topic_id'],pre=int(top(p)==x['facet_id']),post=int(top(post)==x['facet_id']),candidate=top(p),history_group=group,history_size=len(ix),**z))
        t=np.array([r['topic'] for r in rows]); pre=np.array([r['pre'] for r in rows]); post=np.array([r['post'] for r in rows]); replay=Replay(t,pre,post); d=post-pre
        names=list(z); scores={k:np.array([r[k] for r in rows]) for k in names}; weights={k:allocation(v,replay.groups) for k,v in scores.items()}
        oracle=allocation(d,replay.groups); base=weights['H']
        prior_path=HERE.parent/'reply-value'/'experiments'/'results'/f'{model}-turn{turn}.csv'
        with prior_path.open(encoding='utf8',newline='') as f: prior=list(csv.DictReader(f))
        assert [r['id'] for r in prior]==[r['id'] for r in rows]
        assert np.allclose(base,[float(r['w_entropy']) for r in prior])
        assert np.allclose(replay.M@weights['H'],.5)
        policies={}
        for name,s in scores.items():
            w=weights[name]; diff=w-base
            ties=[]
            for ix in replay.groups:
                cutoff=np.sort(s[ix])[-int(np.ceil(len(ix)/2))]
                ties.append(int((s[ix]==cutoff).sum()))
            matched=replay.matched(w)
            policies[name]=dict(error_auc=replay.auc(s,pre>=0,pre==0)[0],repair_auc=replay.auc(s,pre==0,d>0)[0],selected_errors=float(w[pre==0].mean()),residual=replay.summary((w-matched)*d),agreement=replay.summary(diff*d*(scores['disagreement']==0)),disagreement=replay.summary(diff*d*(scores['disagreement']!=0)),topics_changed=int(sum(np.any(abs(diff[ix])>1e-10) for ix in replay.groups)),budgets={str(rate):replay.summary((allocation(s,replay.groups,rate)-allocation(scores['H'],replay.groups,rate))*d) for rate in (.25,.75)},value=replay.summary(pre+w*d),vs_H=replay.summary(diff*d),vs_random=replay.summary((w-.5)*d),repair=replay.summary(diff*(d>0)),harm=replay.summary(-diff*(d<0)),changed=int(np.sum(abs(diff)>1e-10)),changed_outcomes=int(np.sum((abs(diff)>1e-10)&(d!=0))),fractional=int(np.sum((w>0)&(w<1))),cutoff_tie_cases=sum(ties),cutoff_tied_topics=sum(v>1 for v in ties))
            for r,weight in zip(rows,w): r['w_'+name]=weight
        history_contrast=replay.summary((weights['history_consensus']-weights['history_H'])*d)
        out[model]=dict(history_consensus_vs_history_H=history_contrast,n=len(rows),topics=replay.n,seed=SEED,bootstrap=DRAWS,random=replay.summary(pre+.5*d),oracle=replay.summary(pre+oracle*d),oracle_vs_H=replay.summary((oracle-base)*d),repairs=int((d>0).sum()),harms=int((d<0).sum()),never=replay.summary(pre),always=replay.summary(post),disagreements=int(scores['disagreement'].sum()),history_max_prior_range=max((max(np.ptp([inp[i][1][k] for i in ix]) for k in inp[ix[0]][1]) for ix in groups.values()),default=0),history_choice_discordant=sum(len({top(inp[i][1]) for i in ix})>1 for ix in groups.values()),history_groups=len(groups),repeated_history_cases=sum(len(v) for v in groups.values() if len(v)>1),policies=policies)
        path=HERE/'experiments'/'results'/f'{model}-turn{turn}-cases.csv'
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(model,turn,'repeats',out[model]['repeated_history_cases'],'oracle-v-H',out[model]['oracle_vs_H']['mean'],flush=True)
        for name in ('H','consensus','history_consensus','own_risk','peer_risk','pooled_H','pooled_risk','JS','disagreement'):
            print(name,policies[name]['value']['mean'],policies[name]['vs_H']['mean'],policies[name]['vs_H']['ci95'],flush=True)
    return out
if __name__=='__main__':
    result={str(turn):run(turn) for turn in (2,3)}
    dump(HERE/'experiments'/'results'/'consensus.json',result)
