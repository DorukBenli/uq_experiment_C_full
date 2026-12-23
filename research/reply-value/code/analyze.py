"""Topic-clustered replay, matched controls and per-case diagnostics."""
import sys, json, csv, re
from pathlib import Path
import numpy as np
from cohort import OUT, load_data, features, top, dump
from scores import allocation

DRAWS = 10000
SEED = 9421


class Replay:
    def __init__(self,t,pre,post):
        self.t = t
        self.groups = [np.flatnonzero(t==k) for k in sorted(set(t))]
        self.pre, self.d = pre, post-pre
        self.strata = [g[pre[g]==v] for g in self.groups for v in (0,1) if (pre[g]==v).any()]
        self.n = n = len(self.groups)
        self.members = np.stack([t==k for k in sorted(set(t))]).astype(float)
        self.M = self.members / self.members.sum(axis=1,keepdims=True)
        self.draws = np.random.default_rng(SEED).integers(0,n,(DRAWS,n))
        self.counts = np.array([np.bincount(b,minlength=n) for b in self.draws],float)

    def summary(self,x):
        m = self.M @ x
        boot = m[self.draws].mean(axis=1)
        return dict(mean=m.mean(),ci95=np.quantile(boot,[.025,.975]).tolist(),
                    topics_pos_neg=[int((m>1e-12).sum()),int((m< -1e-12).sum())])

    def auc(self,s,mask,pos):
        # Aggregate all positive × negative concordances by topic pair once.
        a,b = mask & pos, mask & ~pos
        z = s[a,None] - s[None,b]
        c = (z>0)+.5*(z==0)
        matrix = self.members[:,a]@c@self.members[:,b].T
        counts = self.counts
        den = (counts@self.members[:,a].sum(1))*(counts@self.members[:,b].sum(1))
        num = ((counts@matrix)*counts).sum(1)
        draws = np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
        return self.auc_summary(c.mean(),draws),draws

    def auc_summary(self,value,boot):
        return dict(mean=value,ci95=np.nanquantile(boot,[.025,.975]).tolist(),
                    undefined_draws=int(np.isnan(boot).sum()))

    def matched(self,w):
        out = np.zeros_like(w)
        for ix in self.strata:
            out[ix] = w[ix].mean()
        return out

    def ceiling(self,w):
        best = np.zeros_like(w)
        for ix in self.strata:
            order = ix[np.argsort(-self.d[ix])]
            best[order] = np.clip(w[ix].sum()-np.arange(len(order)),0,1)
        return best


def shuffled(pairs,replay,rep=1000):
    """Within-record random reassignment of the complete reply laws to intent IDs."""
    rng=np.random.default_rng(1337)
    scores=[]
    for p,c in pairs:
        perm = rng.random((rep,len(p))).argsort(axis=1)
        s = (c[perm]*p[None,:,None]).max(axis=1).sum(axis=1)-p.max()
        scores.append(np.where(s<1.e-12,0,s))
    s=np.array(scores).T
    w=np.zeros_like(s)
    for ix in replay.groups:
        z=s[:,ix]
        k=len(ix)/2
        cutoff=np.sort(z,axis=1)[:,[-int(np.ceil(k))]]
        a,e=z>cutoff,z==cutoff
        w[:,ix]=a+e*((k-a.sum(1))/e.sum(1))[:,None]
    assert np.allclose(w@replay.members.T,.5*replay.members.sum(1))
    values=(replay.pre+w*replay.d)@replay.M.mean(axis=0)
    return w.mean(axis=0), dict(n=rep,seed=1337,mean=values.mean(),
                                permutation_range95=np.quantile(values,[.025,.975]).tolist())


def run(model):
    data, raw, old = load_data(model)
    scored=[features(x) for x in data]
    scores={k:np.array([s[0][k] for s in scored],float) for k in scored[0][0]}
    wh=np.array([s[3] for s in scored])
    t=np.array([x['topic_id'] for x in raw])
    gold=np.array([x['facet_id'] for x in raw])
    pred=lambda k: np.array([top(x['stages'][k]['mean_probs']) for x in old])
    pre,qonly,post=[(pred(k)==gold).astype(float) for k in ('pre','question_only','post')]
    d=post-pre
    assert (pre==0).sum()==81
    sim=Replay(t,pre,post)
    summary=sim.summary
    weights={k:allocation(s,sim.groups) for k,s in scores.items()}
    assert np.allclose(weights['null'],.5)
    weights['oracle']=allocation(d,sim.groups)
    weights['shuffled'],perms=shuffled([(x[1],x[2]) for x in scored],sim)
    out=dict(model=model,rows=len(pre),topics=sim.n,seed=SEED,bootstrap=DRAWS,
             never=summary(pre),always=summary(post),question_only=summary(qonly),
             random=summary(pre+.5*d),repairs=int((d>0).sum()),harms=int((d<0).sum()),
             initial_errors=int((pre==0).sum()),permutation=perms,policies={},
             wh=int(wh.sum()),informative_strata=len([ix for ix in sim.strata if np.ptp(d[ix])>0]),
             informative_topics=len([ix for ix in sim.groups if any(np.ptp(d[g])>0 for g in
                        [ix[pre[ix]==j] for j in (0.,1.)] if len(g))]))
    compare=['entropy','B','MI','G','U','refine_half','refine_all_other','reveal_half','tempered',
             'next_token','words','ask','q_entropy','q_shift']
    auc_draws={}
    residual={}
    for name,w in weights.items():
        m=sim.matched(w)
        residual[name]=(w-m)*d
        assert np.allclose(sim.M@w,.5)
        result=dict(value=summary(pre+w*d),vs_random=summary((w-.5)*d),
                    vs_entropy=summary((w-weights['entropy'])*d),
                    vs_B=summary((w-weights['B'])*d),
                    errors_selected=w[pre==0].mean(),selected_repairs=w[d>0].sum(),
                    selected_harms=w[d<0].sum(),matched_value=summary(pre+m*d),
                    residual=summary(residual[name]),repair_part=summary((w-m)*(d>0)),
                    harm_part=summary(-(w-m)*(d<0)),oracle_residual=summary((sim.ceiling(w)-m)*d),
                    question_effect=summary(w*(qonly-pre)),reply_effect=summary(w*(post-qonly)))
        if name in scores:
            s=scores[name]
            result.update(zero=int((s==0).sum()),neg=int((s<0).sum()),avg_score=s.mean(),
                          fractional=int(((w>0)&(w<1)).sum()),
                          budgets={str(rate):summary(pre+allocation(s,sim.groups,rate)*d)
                                   for rate in (.25,.75)})
            if name in compare:
                for key,mask,pos in [('error',pre>=0,pre==0),('repair',pre==0,d>0),('harm',pre==1,d<0)]:
                    result[key+'_auc'],auc_draws[name,key]=sim.auc(s,mask,pos)
        out['policies'][name]=result
    for name in compare:
        item=out['policies'][name]
        item['residual_vs_entropy']=summary(residual[name]-residual['entropy'])
        for task in ('repair','error'):
            delta=item[task+'_auc']['mean']-out['policies']['entropy'][task+'_auc']['mean']
            item[task+'_auc_vs_entropy']=sim.auc_summary(delta,auc_draws[name,task]-auc_draws['entropy',task])
    out['contrasts']={}
    for a,b in [('B','entropy'),('G','B'),('B','shuffled'),('MI','B'),('B','next_token'),
                ('G','entropy'),('refine_half','entropy'),('refine_half','B'),('reveal_half','entropy')]:
        diff=weights[a]-weights[b]
        out['contrasts'][a+'-'+b]=dict(total=summary(diff*d),wh=summary(wh*diff*d),
            other_questions=summary((~wh)*diff*d),question=summary(diff*(qonly-pre)),
            reply=summary(diff*(post-qonly)),repair=summary(diff*(d>0)),harm=summary(-diff*(d<0)),
            changed=int((np.abs(diff)>1e-10).sum()),changed_with_effect=int(((np.abs(diff)>1e-10)&(d!=0)).sum()))
    out['online']={}
    for cost in (0,.05,.1):
        ask=(scores['B']>cost).astype(float)
        out['online'][str(cost)]=dict(rate=summary(ask),utility=summary(pre+ask*(d-cost)))
    out['zero_diagnostic']={}
    for key,mask in [('zero',scores['B']==0),('positive',scores['B']>0),
                     ('wh',wh),('other',~wh)]:
        out['zero_diagnostic'][key]=dict(n=int(mask.sum()),initial_errors=int((mask&(pre==0)).sum()),
             repair=int((mask&(d>0)).sum()),harm=int((mask&(d<0)).sum()),
             B_zero=int((mask&(scores['B']==0)).sum()),mean_risk=float(scores['U'][mask].mean()),
             avg_B=float(scores['B'][mask].mean()),avg_G=float(scores['G'][mask].mean()),
             selected=weights['B'][mask].sum(),entropy_selected=weights['entropy'][mask].sum())
    # Did a one-word stand-in reproduce the full reader decision?
    matches=[]
    for row,x,y in zip(raw,data,pred('post')):
        m=re.match(r'^\s*["\'“‘(\[]*\s*(yes|no)\b',row['a2'],re.I)
        if m and len(set(re.findall(r'\b(?:yes|no)\b',row['a2'].lower())))==1:
            matches.append(int(top(x['reader'][m[1].lower()])==y))
    out['literal_reply_agreement']={'matches':sum(matches),'n':len(matches)}
    out['risk_diagnostics']={'mean_U':scores['U'].mean(),'empirical_error':1-pre.mean(),
            'mean_B':scores['B'].mean(),'mean_G':scores['G'].mean(),'empirical_delta':d.mean(),
            'mean_regret':(scores['B']-scores['G']).mean()}
    dump(OUT/f'{model}.json',out)
    cases=[]
    for i,row in enumerate(raw):
        case=dict(id=row['id'],topic=t[i],pre=int(pre[i]),qonly=int(qonly[i]),post=int(post[i]),wh=int(wh[i]))
        case.update({k:v[i] for k,v in scores.items()})
        case.update({'w_'+k:v[i] for k,v in weights.items()})
        cases.append(case)
    with (OUT/f'{model}-cases.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=cases[0]); w.writeheader(); w.writerows(cases)
    print(model, out['risk_diagnostics'], out['zero_diagnostic'],out['literal_reply_agreement'])
    for name,r in out['policies'].items():
        print('%18s'%name,*[round(100*r[k]['mean'],3) for k in ['value','vs_entropy','vs_random','residual','repair_part','harm_part']],
              round(r['errors_selected'],3),round(r.get('repair_auc',{}).get('mean',0),3))
    print('B-entropy',out['contrasts']['B-entropy'])
    return out


if __name__=='__main__':
    for model in sys.argv[1:] or ['qwen','llama']:
        run(model)
