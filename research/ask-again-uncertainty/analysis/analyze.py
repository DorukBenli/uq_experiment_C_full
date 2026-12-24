"""Prespecified, dependency-free analysis; import analyze(rows) or use CLI."""
import argparse
import collections
import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path


def normalize(s, tolerant=False):
    s = ' '.join(unicodedata.normalize('NFKC', str(s)).casefold().split())
    if tolerant:
        s = s.strip(' \t\r\n.,;:!?' + chr(34) + chr(39))
    return s


def correct(text, answer, tolerant=False):
    t = normalize(text, tolerant)
    return bool(t) and '?' not in t and t == normalize(answer, tolerant)


def entropy(p):
    return -sum(x * math.log(x) for x in (p, 1-p) if x > 0)


def metrics(row, tolerant=False):
    p, x, y = (float(row[k]) for k in ('p0', 'p1', 'p2'))
    if not all(math.isfinite(z) and 0 <= z <= 1 for z in (p,x,y,float(row['ask']))):
        raise ValueError('invalid probability')
    m = (x+y)/2
    # Binary, uniform-branch closed form preserves mathematical zero ties.
    v = min(abs(x-.5), abs(y-.5)) if (x-.5)*(y-.5) < 0 else 0.0
    if p == .5:
        r = abs(m-.5)
    elif (p-.5)*(m-.5) < 0:
        r = 2*abs(m-.5)
    else:
        r = 0.0
    ans = row['answers']
    d = [int(correct(row['direct'], a, tolerant)) for a in ans]
    placebo = [int(correct(row['placebo'], a, tolerant)) for a in ans]
    t = [int(correct(row['reply1'], ans[0], tolerant)), int(correct(row['reply2'], ans[1], tolerant))]
    cross = sum(correct(row[k], a, tolerant) for k in ('reply1','reply2') for a in ans)/4
    ad, ap, at = sum(d)/2, sum(placebo)/2, sum(t)/2
    return dict(S=v+r,V=v,R=r,JS=entropy(m)-(entropy(x)+entropy(y))/2,
        entropy=entropy(p), TV=abs(x-y), disagreement=float((x>.5 and y<.5) or (x<.5 and y>.5)),
        ask=float(row['ask']), parser=float(bool(row['different'])), oracle=at-ap,
        AD=ad,AP=ap,AT=at,G=at-ap,G_direct=at-ad,G_turn=ap-ad,G_align=at-cross,
        wrong_to_correct=sum(not a and b for a,b in zip(placebo,t))/2,
        correct_to_wrong=sum(a and not b for a,b in zip(placebo,t))/2)


def weights(scores, budget):
    if not scores: raise ValueError('empty scores')
    if not 0 <= budget <= 1: raise ValueError('invalid budget')
    n=len(scores); cutoff=budget*n
    result=[0.0]*n
    groups=collections.defaultdict(list)
    for i, s in enumerate(scores): groups[s].append(i)
    remaining=cutoff
    for s in sorted(groups, reverse=True):
        ix=groups[s]; w=max(0,min(1,remaining/len(ix)))
        for i in ix: result[i]=w
        remaining -= w*len(ix)
    return result


def auc(scores, labels):
    pos=[s for s,l in zip(scores,labels) if l]; neg=[s for s,l in zip(scores,labels) if not l]
    if not pos or not neg: return None
    return sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))


def mean(xs): return sum(xs)/len(xs)


def allocation(ms, score, budget=.5, outcome='G'):
    w=weights([m[score] for m in ms],budget)
    base='AD' if outcome == 'G_direct' else 'AP'
    return mean([m[base]+a*m[outcome] for a,m in zip(w,ms)])


def percentile(xs, q):
    s=sorted(xs); x=(len(s)-1)*q; i=int(x); j=min(i+1,len(s)-1)
    return s[i]+(x-i)*(s[j]-s[i])


def analyze(rows, bootstrap=5000, seed=20261224, tolerant=False):
    if not rows: raise ValueError('no rows')
    conditions={(r['model'],r['evidence']) for r in rows}
    if len(conditions)!=1: raise ValueError('analyze one model/evidence condition at a time')
    seen=set()
    for row in rows:
        key=(str(row['source_id']),row['dataset'],tuple(row['candidate_years']))
        if key in seen: raise ValueError('duplicate state '+str(key))
        seen.add(key)
        if len(row['answers'])!=2 or len(row['vocabulary'])!=2: raise ValueError('expected two answers and two menu entries')
        if len(set(row['vocabulary']))!=2 or not set(row['answers'])<=set(row['vocabulary']): raise ValueError('invalid answer vocabulary')
        if bool(row['different']) != (row['answers'][0]!=row['answers'][1]): raise ValueError('different disagrees with answers')
    ms=[metrics(r,tolerant) for r in rows]
    scores=['S','V','R','JS','entropy','TV','disagreement','ask','parser','oracle']
    sw=weights([m['S'] for m in ms],.5); jw=weights([m['JS'] for m in ms],.5)
    groups=collections.defaultdict(list)
    for r,m in zip(rows,ms): groups[str(r['source_id'])].append(m)
    rng=random.Random(seed); ids=sorted(groups); diffs=[]
    for _ in range(bootstrap):
        sample=[m for _ in ids for m in groups[rng.choice(ids)]]
        diffs.append(allocation(sample,'S')-allocation(sample,'JS'))
    estimate=allocation(ms,'S')-allocation(ms,'JS')
    summary={k:mean([m[k] for m in ms]) for k in ('AD','AP','AT','G','G_direct','G_turn','G_align','wrong_to_correct','correct_to_wrong','S','V','R')}
    summary.update(n_states=len(ms), n_clusters=len(groups), primary_difference=estimate,
        primary_interval=[percentile(diffs,.025),percentile(diffs,.975)] if diffs else None,
        bootstrap=bootstrap, seed=seed, selection_overlap=sum(min(a,b) for a,b in zip(sw,jw))/sum(sw),
        exact_selection_tie=sw==jw,
        cutoff_fractional_states={s:sum(0<w<1 for w in weights([m[s] for m in ms],.5)) for s in scores},
        v_zero_r_positive_count=sum(abs(m['V'])<1e-12 and m['R']>1e-12 for m in ms),
        gain_sign_counts={sign:sum((m['G']>0 if sign=='positive' else m['G']<0 if sign=='negative' else m['G']==0) for m in ms) for sign in ('positive','negative','zero')},
        cluster_sizes=dict(collections.Counter(str(len(v)) for v in groups.values())))
    subset=[m for m in ms if abs(m['V'])<1e-12 and m['R']>1e-12]
    summary['v_zero_r_positive_mean_G']=mean([m['G'] for m in subset]) if subset else None
    tables={}
    for score in scores:
        tables[score]={'auc_positive_G':auc([m[score] for m in ms],[m['G']>0 for m in ms]),
                       'budgets':{str(b):{'truthful_vs_placebo':allocation(ms,score,b), 'policy_vs_direct':allocation(ms,score,b,'G_direct'), 'allocated_alignment_gain':mean([w*m['G_align'] for w,m in zip(weights([z[score] for z in ms],b),ms)])} for b in (.25,.5,.75)}}
    tables['random']={'budgets':{str(b):{'truthful_vs_placebo':mean([m['AP']+b*m['G'] for m in ms]),'policy_vs_direct':mean([m['AD']+b*m['G_direct'] for m in ms])} for b in (.25,.5,.75)}}
    subgroups={}
    for name, pred in [('source',lambda r:r['dataset']=='situated'),('swapped',lambda r:r['dataset']=='situated_counterfactual'),('same',lambda r:not r['different']),('different',lambda r:bool(r['different']))]:
        sub=[m for r,m in zip(rows,ms) if pred(r)]
        if sub: subgroups[name]={'n':len(sub), **{k:mean([m[k] for m in sub]) for k in ('G','G_direct','G_align','wrong_to_correct','correct_to_wrong')},'S_minus_JS':allocation(sub,'S')-allocation(sub,'JS')}
    return {'condition':list(next(iter(conditions))),'normalization':'formatting_tolerant' if tolerant else 'strict', 'summary':summary,'rankings':tables,'subgroups':subgroups}


def check_data(directory):
    directory=Path(directory); allrows={}; hashes={}
    for name in ('situated','situated_counterfactual'):
        path=directory/(name+'.json'); hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        rows=json.loads(path.read_text(encoding='utf-8')); keyed={}
        for r in rows:
            key=(str(r['source_id']),tuple(r['candidate_years']))
            if key in keyed: raise ValueError('duplicate '+str(key))
            lines=r['messages'][1]['content'].splitlines(); archive={}
            for line in lines:
                if ' | ' in line:
                    year, answer=line.split(' | ',1)
                    if year in archive: raise ValueError('duplicate year')
                    archive[year]=answer
            meta=r.get('counterfactual_records',r['source_records'])
            if archive != {str(x['year']):x['answer'] for x in meta}: raise ValueError('archive mismatch '+str(key))
            if [archive[str(y)] for y in r['candidate_years']] != r['answers']: raise ValueError('answers mismatch '+str(key))
            if set(archive.values())!=set(r['vocabulary']) or len(r['vocabulary'])!=2: raise ValueError('vocabulary mismatch '+str(key))
            if bool(r['different']) != (r['answers'][0]!=r['answers'][1]): raise ValueError('different mismatch '+str(key))
            keyed[key]=r
        allrows[name]=keyed
    a,b=allrows.values()
    if set(a)!=set(b): raise ValueError('unmatched source/year states')
    for key in a:
        x,y=a[key],b[key]
        if x['source_records']!=y['source_records']: raise ValueError('source record mismatch '+str(key))
        original={str(z['year']):z['answer'] for z in x['source_records']}
        swapped={str(z['year']):z['answer'] for z in y['counterfactual_records']}
        changed={int(k) for k in original if original[k]!=swapped[k]}
        if changed!=set(y['changed_years']) or len(changed)!=2: raise ValueError('bad changed years '+str(key))
        ys=list(changed)
        if original[str(ys[0])]!=swapped[str(ys[1])] or original[str(ys[1])]!=swapped[str(ys[0])]: raise ValueError('not a swap '+str(key))
    return {'sha256':hashes,'states_per_version':len(a),'source_count':len({k[0] for k in a}),'counts':dict(collections.Counter(f"{r['dataset']}:{r['different']}" for rs in allrows.values() for r in rs.values()))}


def validate_results(rows, directory):
    reference={}
    for name in ('situated','situated_counterfactual'):
        for row in json.loads((Path(directory)/(name+'.json')).read_text(encoding='utf-8')):
            reference[(str(row['source_id']),name,tuple(row['candidate_years']))]=row
    grouped=collections.defaultdict(set)
    for r in rows:
        key=(str(r['source_id']),r['dataset'],tuple(r['candidate_years']))
        if key not in reference: raise ValueError('result not in reference: '+str(key))
        expected=reference[key]
        for field in ('answers','vocabulary','different'):
            if r[field]!=expected[field]: raise ValueError('result '+field+' mismatch: '+str(key))
        condition=(r['model'],r['evidence'])
        if key in grouped[condition]: raise ValueError('duplicate result: '+str(key))
        grouped[condition].add(key)
    return {str(k):{'present':len(v),'expected':len(reference),'missing':len(set(reference)-v)} for k,v in grouped.items()}


def main():
    p=argparse.ArgumentParser(); p.add_argument('inputs',nargs='*',type=Path); p.add_argument('--check-data',type=Path); p.add_argument('--bootstrap',type=int,default=5000); p.add_argument('--seed',type=int,default=20261224); p.add_argument('--output',type=Path)
    a=p.parse_args(); result={}
    if a.check_data: result['integrity']=check_data(a.check_data)
    rows=[]
    for path in a.inputs:
        with path.open(encoding='utf-8') as f: rows.extend(json.loads(line) for line in f if line.strip())
    if rows:
        if a.check_data: result['result_integrity']=validate_results(rows,a.check_data)
        result['analyses']=[]
        for condition in sorted({(r['model'],r['evidence']) for r in rows}):
            rs=[r for r in rows if (r['model'],r['evidence'])==condition]
            for tolerant in (False,True): result['analyses'].append(analyze(rs,a.bootstrap,a.seed,tolerant))
    if not result: p.error('provide inputs and/or --check-data')
    out=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
    if a.output:
        with a.output.open('x',encoding='utf-8') as f: f.write(out+'\n')
    else: print(out)

if __name__=='__main__': main()
