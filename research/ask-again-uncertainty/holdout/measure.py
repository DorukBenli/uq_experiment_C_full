"""Prespecified H2 paired measurement. No holdout data are bundled here.

CLI requires complete reference metadata and never overwrites output. Import
measure(U, R, sensitivity=None, draws=5000) for synthetic verification.
"""
import argparse
import collections
import hashlib
import json
import random
import sys
import numpy as np
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'analysis'))
from analyze import correct, metrics, normalize, percentile, check_data, validate_results
from restatement import pair_rows


def mean(xs): return sum(xs)/len(xs) if xs else None


def exact_echo(row,field):
    s=normalize(row[field]); return bool(s) and s in {normalize(y) for y in row['candidate_years']}


def make_record(u,r,tolerant=False):
    a=metrics(u,tolerant); b=metrics(r,tolerant)
    v={}
    for k in ('AD','AP','AT','G','G_direct','G_align','wrong_to_correct','correct_to_wrong'):
        v[k+'_U']=a[k];v[k+'_R']=b[k];v[k+'_change']=b[k]-a[k]
    v['B']=a['G']-b['G'];v['direct_contrast']=a['G_direct']-b['G_direct']
    v['C_AP']=mean([correct(u['generic_reminder'],z,tolerant) for z in u['answers']])
    v['R_minus_C_AP']=b['AP']-v['C_AP'];v['C_minus_U_AP']=v['C_AP']-a['AP']
    for tag,row in [('U',u),('R',r)]:
        for field in ('direct','placebo','reply1','reply2'):
            v['off_menu_'+tag+'_'+field]=float(normalize(row[field]) not in {normalize(x) for x in row['vocabulary']})
    for tag,row in [('U',u),('R',r)]:
        if 'neutral_named' in row:
            v['N_AP_'+tag]=mean([correct(row['neutral_named'],z,tolerant) for z in row['answers']])
            v['N_G_'+tag]=v['AT_'+tag]-v['N_AP_'+tag]
    if 'N_G_U' in v and 'N_G_R' in v: v['N_G_reduction']=v['N_G_U']-v['N_G_R']
    eligible=not ({normalize(y) for y in u['candidate_years']} & {normalize(x) for x in u['vocabulary']})
    v['echo_eligible']=eligible
    if eligible:
        v['C_echo']=float(exact_echo(u,'generic_reminder'))
        for tag,row in [('U',u),('R',r)]:
            if 'neutral_named' in row: v['N_echo_'+tag]=float(exact_echo(row,'neutral_named'))
        v['echo_U']=float(exact_echo(u,'placebo'));v['echo_R']=float(exact_echo(r,'placebo'))
        v['echo_reduction']=v['echo_U']-v['echo_R']
        v['R_minus_C_echo']=v['echo_R']-v['C_echo'];v['C_minus_U_echo']=v['C_echo']-v['echo_U']
        if not u['different'] and not tolerant:
            # Correct and year echo are disjoint by eligibility.
            cu=bool(correct(u['placebo'],u['answers'][0],tolerant));cr=bool(correct(r['placebo'],u['answers'][0],tolerant))
            eu=bool(v['echo_U']);er=bool(v['echo_R']);ou=not (cu or eu);orr=not (cr or er)
            for key,val in {'echo_to_correct':eu and cr,'correct_to_echo':cu and er,'other_to_correct':ou and cr,'correct_to_other':cu and orr}.items():v[key]=int(val)
            v['echo_component']=v['echo_to_correct']-v['correct_to_echo']
            v['other_component']=v['other_to_correct']-v['correct_to_other']
            if abs((v['echo_component']+v['other_component'])-v['AP_change'])>1e-12: raise AssertionError('transition decomposition mismatch')
    return v


def aggregate(recs):
    keys=set().union(*(r.keys() for r in recs));out={}
    for k in sorted(keys-{'echo_eligible'}):
        values=[r[k] for r in recs if k in r]
        out[k]=mean(values)
    out['echo_eligible_count']=sum(r['echo_eligible'] for r in recs)
    out['echo_excluded_count']=len(recs)-out['echo_eligible_count']
    out['transition_counts']={k:sum(r.get(k,0) for r in recs) for k in ('echo_to_correct','correct_to_echo','other_to_correct','correct_to_other')}
    return out


def describe_lengths(pairs):
    out={}
    for label,side,field in [('U_P',0,'placebo_prompt_tokens'),('R_P',1,'placebo_prompt_tokens'),('C_P',0,'generic_reminder_prompt_tokens')]:
        values=[r[side].get(field) for r in pairs]
        if any(v is None for v in values): out[label]=None;continue
        out[label]={'n':len(values),'min':min(values),'p25':percentile(values,.25),'median':percentile(values,.5),'p75':percentile(values,.75),'max':max(values),'mean':mean(values)}
    return out


def measure(U,R,sensitivity=None,draws=5000,seed=20261224,tolerant=False):
    pairs=pair_rows(U,R)
    if any('generic_reminder' not in u for u,r in pairs): raise ValueError('generic reminder missing')
    fields=('p0','p1','p2','ask','p0_raw_ab','p1_raw_ab','p2_raw_ab','ask_raw_ab')
    if any(k not in u or k not in r for u,r in pairs for k in fields): raise ValueError('missing forecast or raw A/B scores')
    differences={k:sum(u[k]!=r[k] for u,r in pairs) for k in fields}
    if any(differences.values()): raise ValueError('forecast mismatch '+str(differences))
    if any(('neutral_named' in u)!=('neutral_named' in r) for u,r in pairs): raise ValueError('N only available for one wording')
    if len({('neutral_named' in u) for u,r in pairs})!=1: raise ValueError('incomplete N')
    rows=[(u,r,make_record(u,r,tolerant)) for u,r in pairs]
    if sensitivity:
        excluded=set(map(str,sensitivity['excluded_ids']));mapping=sensitivity['cluster_by_source_id']
        rows=[z for z in rows if str(z[0]['source_id']) not in excluded]
        if any(str(u['source_id']) not in mapping for u,r,v in rows): raise ValueError('missing sensitivity cluster id')
        cluster=lambda u: str(mapping[str(u['source_id'])])
    else: cluster=lambda u:str(u['source_id'])
    groups=collections.defaultdict(list)
    for u,r,v in rows: groups[cluster(u)].append((u,r,v))
    if not groups: raise ValueError('no rows')
    selectors={'primary_same_natural':lambda u:u['dataset']=='situated' and not u['different'],
               'same_swapped':lambda u:u['dataset']=='situated_counterfactual' and not u['different'],
               'different':lambda u:bool(u['different']),'pooled':lambda u:True}
    ids=sorted(groups);rng=random.Random(seed)
    # Exactly the same cluster draws as random.choice(ids), stored as multiplicities.
    index={key:i for i,key in enumerate(ids)}
    counts=np.zeros((draws,len(ids)),dtype=np.int32)
    for d in range(draws):
        for _ in ids: counts[d,index[rng.choice(ids)]]+=1
    result={'cluster_unit':'lexical connected components; prior-near-duplicates excluded' if sensitivity else 'source_id',
            'normalization':'formatting_tolerant' if tolerant else 'strict', 'n_states':len(rows),'n_sources':len({str(u['source_id']) for u,r,v in rows}),'n_clusters':len(ids),'draws':draws,'seed':seed,
            'forecast_differences':differences,'prompt_lengths':describe_lengths([(u,r) for u,r,_ in rows]),'subgroups':{},
            'interpretation':'paired full-suffix comparison; transition components are descriptive, not causal mediation'}
    for name,pred in selectors.items():
        chosen=[v for u,r,v in rows if pred(u)]
        if not chosen: result['subgroups'][name]=None;continue
        point=aggregate(chosen)
        keys=[k for k,v in point.items() if isinstance(v,(float,int)) and v is not None and k not in ('echo_eligible_count','echo_excluded_count')]
        sums=np.zeros((len(ids),len(keys)),dtype=np.float64)
        denoms=np.zeros_like(sums)
        subgroup_counts=np.zeros(len(ids),dtype=np.float64)
        for i,cid in enumerate(ids):
            for u,r,v in groups[cid]:
                if pred(u):
                    subgroup_counts[i]+=1
                    for j,k in enumerate(keys):
                        if k in v: sums[i,j]+=v[k]; denoms[i,j]+=1
        numerator=counts @ sums; denominator=counts @ denoms
        empty=int(np.count_nonzero(counts @ subgroup_counts == 0))
        ci={}
        for j,k in enumerate(keys):
            present=denominator[:,j]>0
            if np.any(present):
                values=numerator[present,j]/denominator[present,j]
                ci[k]=[float(q) for q in np.percentile(values,[2.5,97.5])]
        result['subgroups'][name]={'n_states':len(chosen),'estimates':point,'ci95':ci,'empty_bootstrap_draws':empty}
    return result


def read(path):
    with path.open(encoding='utf8') as f:return [json.loads(line) for line in f if line.strip()]


def main():
    p=argparse.ArgumentParser();p.add_argument('--U',required=True,type=Path);p.add_argument('--R',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--sensitivity',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--draws',type=int,default=5000);p.add_argument('--seed',type=int,default=20261224);a=p.parse_args()
    u,r=read(a.U),read(a.R); integrity=check_data(a.reference)
    checks={'U':validate_results(u,a.reference),'R':validate_results(r,a.reference)}
    for c in checks.values():
        if any(v['missing'] for v in c.values()):raise ValueError('incomplete reference state coverage')
    sensitivity=json.loads(a.sensitivity.read_text(encoding='utf8'))
    out={'reference_integrity':integrity,'result_integrity':checks,'inputs_sha256':{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (a.U,a.R,a.sensitivity)},
        'primary_strict':measure(u,r,None,a.draws,a.seed),'sensitivity_strict':measure(u,r,sensitivity,a.draws,a.seed),
        'primary_formatting_tolerant':measure(u,r,None,a.draws,a.seed,True)}
    with a.output.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
