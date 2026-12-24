"""Retrospective fixed-ranking allocation audit; no fitting or model execution."""
import collections
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'experiments/results'
PRED=ROOT/'holdout/predictions'
DEST=ROOT/'reviews/allocation-audit.json'
NBOOT=5000
SEED=20261224


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path): return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line]
def key(row): return (str(row['source_id']),row['dataset'],tuple(row['candidate_years']))
def scorekey(s): return (str(s['key'][0]),s['key'][1],tuple(s['key'][2]))
def norm(s): return ' '.join(unicodedata.normalize('NFKC',str(s)).casefold().split())
def correct(text,answer):
    t=norm(text)
    return bool(t) and '?' not in t and t==norm(answer)
def outcomes(r):
    ans=r['answers']
    ap=sum(correct(r['placebo'],a) for a in ans)/2
    ad=sum(correct(r['direct'],a) for a in ans)/2
    at=(correct(r['reply1'],ans[0])+correct(r['reply2'],ans[1]))/2
    mix=sum(correct(r[f],a) for f in ('reply1','reply2') for a in ans)/4
    return (ap,at-ap,at-mix,ad,at-ad)


def pointci(x):
    v=np.asarray(x,dtype=float); finite=np.isfinite(v[1:]); clean=v[1:][finite]
    return {'point':float(v[0]) if np.isfinite(v[0]) else None,
            'ci95':[float(x) for x in np.quantile(clean,[.025,.975])] if len(clean) else None,
            'undefined_bootstrap_draws':int((~finite).sum())}


def calc_alloc(score,y,different,ix,counts):
    """Rerank with multiplicities and fractionally split cutoff ties every draw."""
    score=np.asarray(score); order=np.argsort(-score,kind='stable'); sorted_s=score[order]
    starts=np.flatnonzero(np.r_[True,np.diff(sorted_s)!=0]); block=np.cumsum(np.r_[True,np.diff(sorted_s)!=0])-1
    n=len(counts); result=np.zeros((n,7)); fractional=np.zeros(n)
    for offset in range(0,n,128):
        c=counts[offset:offset+128,ix[order]]
        blockmass=np.add.reduceat(c,starts,axis=1)
        before=np.cumsum(blockmass,axis=1)-blockmass
        total=c.sum(axis=1);budget=total*.5
        frac=np.clip((budget[:,None]-before)/np.maximum(1,blockmass),0,1)
        chosen=c*frac[:,block]; mass=chosen.sum(axis=1)
        if not np.allclose(mass,budget,atol=1e-10,rtol=0):raise AssertionError('budget mismatch')
        obs=y[order]; diff=different[order]; eligible=chosen@diff; algn=chosen@obs[:,2]
        # [total, selected, eligible selected, realized gain, alignment, direct gain, conditional alignment numerator]
        result[offset:offset+len(c)]=np.column_stack((total,mass,eligible,chosen@obs[:,1],algn,chosen@obs[:,4],algn))
        fractional[offset:offset+len(c)]=(c*((frac[:,block]>0)&(frac[:,block]<1))).sum(axis=1)
    return result,fractional


def summarize(name,scores,y,diff,ix,counts):
    a,cut=calc_alloc(scores,y,diff,ix,counts); total,mass,eligible,gain,align,direct,_=a.T
    # Outcome values are averaged over all states in each sampled population.
    group=np.zeros((counts.shape[1],2));np.add.at(group,ix,y[:,[0,3]])
    bases=(counts@group)/total[:,None]
    share=np.divide(eligible,mass,out=np.full(len(mass),np.nan),where=mass>0)
    conditional=np.divide(align,eligible,out=np.full(len(mass),np.nan),where=eligible>0)
    align_level=align/total
    eligible_budget=eligible/total
    if not np.allclose(align_level[np.isfinite(conditional)],(mass/total*share*conditional)[np.isfinite(conditional)],atol=1e-12):
        raise AssertionError('alignment decomposition')
    return {'gain':bases[:,0]+gain/total,'alignment':align_level,'direct':bases[:,1]+direct/total,
            'selected_mass':mass,'population_mass':total,'budget_fraction':mass/total,
            'eligible_selected_mass':eligible,'eligible_share_of_selection':share,
            'eligible_share_of_population':eligible_budget,'conditional_alignment':conditional,
            'fractional_cutoff_occurrences':cut}


def table(rowsets,rankings,draws,seed):
    n=len(rowsets['U']); ids,ix=np.unique([r['source_id'] for r in rowsets['U']],return_inverse=True)
    counts=np.vstack([np.ones(len(ids),dtype=int),np.random.default_rng(seed).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=draws)])
    results={}
    for subgroup in ('pooled','different','same'):
        take=np.array([True if subgroup=='pooled' else bool(r['different'])==(subgroup=='different') for r in rowsets['U']])
        subix=ix[take];diff=np.array([float(r['different']) for r in rowsets['U']])[take]
        out={}
        for wording in ('U','R'):
            y=np.array([outcomes(r) for r in rowsets[wording]])[take]
            if np.any(y[diff==0,2]!=0):raise AssertionError('same-answer alignment is not zero')
            rank={name:np.asarray(v)[take] for name,v in rankings.items()}
            rank.update(random=np.zeros(len(y)),oracle_gain=y[:,1],oracle_alignment=y[:,2],oracle_direct=y[:,4])
            allocations={name:summarize(name,s,y,diff,subix,counts) for name,s in rank.items()}
            comparisons={}
            for name in ('joint_U','joint_R'):
                p=allocations[name]
                comparisons[name]={}
                for metric in ('gain','alignment','direct','eligible_share_of_selection','conditional_alignment'):
                    v=p[metric]; comparison={'level':pointci(v)}
                    for ref in ('JS','random'):
                        comparison['minus_'+ref]=pointci(v-allocations[ref][metric])
                    if metric in ('gain','alignment','direct'):
                        comparison['oracle_headroom']=pointci(allocations['oracle_'+metric][metric]-v)
                    comparisons[name][metric]=comparison
            out[wording]={'state_count':int(take.sum()), 'cluster_count':len(ids),
                'rankings':{name:{k:pointci(v) for k,v in a.items()} for name,a in allocations.items()},
                'comparisons':comparisons}
        results[subgroup]=out
    return results


def named_neutral_spot(rows,rankings):
    # Point-only U outcome sensitivity: same truthful outputs, named-neutral baseline.
    if any('neutral_named' not in r for r in rows): return None
    y=np.array([outcomes(r) for r in rows]); new=y.copy()
    for i,r in enumerate(rows):
        baseline=sum(correct(r['neutral_named'],answer) for answer in r['answers'])/2
        at=y[i,0]+y[i,1];new[i,0]=baseline;new[i,1]=at-baseline
    diff=np.array([float(r['different']) for r in rows]);_,ix=np.unique([r['source_id'] for r in rows],return_inverse=True)
    counts=np.ones((1,ix.max()+1),dtype=int)
    levels={}
    scores={'joint_U':rankings['joint_U'],'JS':rankings['JS'],'random':np.zeros(len(rows)),'oracle_gain':new[:,1]}
    for name,s in scores.items():levels[name]=float(summarize(name,s,new,diff,ix,counts)['gain'][0])
    return {'description':'point-only 50% allocation on U outcomes: explicitly named unresolved reply N substitutes P; same frozen U rankings; oracle ranked by AT minus AN',
            'levels':levels,'joint_U_minus_JS':levels['joint_U']-levels['JS']}


def main():
    if DEST.exists():raise FileExistsError(DEST)
    bundle={'protocol':'retrospective fixed predictions; 50% allocation, paired source-question multinomial bootstrap with reranking; quantities are proportions',
            'draws':NBOOT,'seed':SEED,'budget':.5,'inputs_sha256':{},'models':{}}
    for model in ('llama','qwen'):
        dirs=list(RAW.glob('holdout-'+model+'-study-*'))
        if len(dirs)!=1:raise ValueError('ambiguous holdout '+str(dirs))
        d=dirs[0]; rows={}; score={}
        for w in ('U','R'):
            p=d/w/'results.jsonl';sp=PRED/('scores-'+model+'-'+w+'.jsonl')
            rows[w]=load(p);score[w]=load(sp)
            for f in (p,sp):bundle['inputs_sha256'][str(f.relative_to(ROOT))]=sha(f)
        ref={key(r):r for r in rows['U']}; rev={key(r):r for r in rows['R']}
        if len(ref)!=len(rows['U']) or len(rev)!=len(rows['R']) or ref.keys()!=rev.keys():raise ValueError('outcome keys mismatch')
        for k in ref:
            if any(ref[k][f]!=rev[k][f] for f in ('answers','vocabulary','different','model','evidence')):raise ValueError('metadata mismatch '+str(k))
        keys=sorted(ref);rowsets={'U':[ref[k] for k in keys],'R':[rev[k] for k in keys]}; ranked={}
        for w in ('U','R'):
            sd={scorekey(s):s['scores'] for s in score[w]}
            if len(sd)!=len(score[w]) or sd.keys()!=ref.keys():raise ValueError('score keys mismatch')
            ranked['joint_'+w]=np.array([sd[k]['joint_gain'] for k in keys])
            ranked['JS_'+w]=np.array([sd[k]['JS'] for k in keys])
        if not np.array_equal(ranked['JS_U'],ranked['JS_R']):raise ValueError('JS differs between wordings')
        ranked['JS']=ranked.pop('JS_U');ranked.pop('JS_R')
        counts=collections.Counter(r['source_id'] for r in rowsets['U'])
        if len(keys)!=1608 or len(counts)!=402 or set(counts.values())!={4}:raise ValueError('incomplete state grid')
        if not all(np.isfinite(s).all() for s in ranked.values()):raise ValueError('nonfinite score')
        bundle['models'][model]=table(rowsets,ranked,NBOOT,SEED)
        bundle['models'][model]['named_neutral_U_spot_check']=named_neutral_spot(rowsets['U'],ranked)
    with DEST.open('x',encoding='utf8') as f: json.dump(bundle,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print('Wrote',DEST)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
