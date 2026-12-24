"""Paired restatement analysis, clustered by source or normalized transcript.

analyze_pairs(original, revised, cluster_of=None, draws=5000, seed=20261224)
accepts SituatedQA and catalogue rows. Catalogue callers must supply a complete
mapping from dialogue_id to normalized-transcript cluster ID. All comparisons
are revised minus original unless explicitly named otherwise.
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from analyze import correct, metrics, normalize, percentile, weights

OUTPUTS=('direct','placebo','reply1','reply2')
SCORES=('p0','p1','p2','ask')
MEASURES=('AD','AP','AT','G','G_direct','G_turn','G_align','wrong_to_correct','correct_to_wrong')


def rowkey(row):
    return (str(row['source_id']),row['dataset'],tuple(row['candidate_years']))


def pair_rows(original, revised):
    def index(rows):
        d={}
        for r in rows:
            k=rowkey(r)
            if k in d: raise ValueError('duplicate state: '+str(k))
            d[k]=r
        return d
    a,b=index(original),index(revised)
    if set(a)!=set(b): raise ValueError('different state sets: missing=%d extra=%d' % (len(a.keys()-b.keys()),len(b.keys()-a.keys())))
    if not a: raise ValueError('empty input')
    fields=('answers','vocabulary','different','model','evidence','dialogue_id','candidate_names','target','domain')
    pairs=[]
    for k in sorted(a):
        x,y=a[k],b[k]
        for f in fields:
            if x.get(f)!=y.get(f): raise ValueError('metadata mismatch: '+str((k,f)))
        if len(x['answers'])!=2 or len(x['vocabulary'])!=2 or bool(x['different'])!=(x['answers'][0]!=x['answers'][1]): raise ValueError('bad metadata '+str(k))
        pairs.append((x,y))
    if len({(x['model'],x['evidence']) for x,_ in pairs})!=1: raise ValueError('one model and evidence condition required')
    return pairs


def transcript_clusters(reference,cases):
    """Map dialogue IDs to identical normalized raw-turn transcript groups."""
    orig={r['id']:r for r in cases}; trans={}
    for row in reference:
        d=row['dialogue_id']; turns=tuple(normalize(x) for x in orig[row['source_id']]['raw_turns'])
        if d in trans and trans[d]!=turns: raise ValueError('conflicting transcript for '+d)
        trans[d]=turns
    grouped=collections.defaultdict(set)
    for d,t in trans.items(): grouped[t].add(d)
    return {d:min(ids) for ids in grouped.values() for d in ids}


def echo(row, field):
    choices=row.get('candidate_names',row['candidate_years'])
    out=normalize(row[field]); return bool(out) and out in {normalize(c) for c in choices}


def score_record(old,new):
    a,b=metrics(old),metrics(new)
    for field in OUTPUTS:
        a['echo_'+field]=float(echo(old,field)); b['echo_'+field]=float(echo(new,field))
    if 'neutral_named' in new:
        b['A_named']=sum(correct(new['neutral_named'],answer) for answer in new['answers'])/2
        b['G_named']=b['AT']-b['A_named']
        b['A_named_minus_AP']=b['A_named']-b['AP']
        b['G_named_minus_G']=b['G_named']-b['G']
        b['echo_neutral_named']=float(echo(new,'neutral_named'))
    return a,b


def avg(values): return sum(values)/len(values) if values else None


def summaries(records):
    a=[x[0] for x in records]; b=[x[1] for x in records]
    names=list(MEASURES)+['echo_'+x for x in OUTPUTS]
    out={}
    for k in names:
        pre=avg([m[k] for m in a]); post=avg([m[k] for m in b]); out[k]={'original':pre,'revised':post,'change':post-pre}
    for k in ('A_named','G_named','A_named_minus_AP','G_named_minus_G','echo_neutral_named'):
        if all(k in m for m in b): out[k]={'revised':avg([m[k] for m in b])}
    for score in ('S','JS'):
        w=weights([m[score] for m in a],.5)
        for gain,base in [('G','AP'),('G_direct','AD')]:
            pre=avg([m[base]+z*m[gain] for m,z in zip(a,w)])
            post=avg([m[base]+z*m[gain] for m,z in zip(b,w)])
            out[score+'_allocation_'+gain]={'original':pre,'revised':post,'change':post-pre}
    return out


def analyze_pairs(original,revised,cluster_of=None,draws=5000,seed=20261224):
    pairs=pair_rows(original,revised)
    is_catalogue='dialogue_id' in pairs[0][0]
    if is_catalogue and cluster_of is None: raise ValueError('catalogue requires transcript cluster mapping')
    groups=collections.defaultdict(list); records=[]
    for x,y in pairs:
        cluster=cluster_of[x['dialogue_id']] if is_catalogue else str(x['source_id'])
        rec=(x,y,*score_record(x,y)); groups[cluster].append(rec); records.append(rec)
    for _,y,_,_ in records:
        if ('neutral_named' in y)!=('neutral_named' in records[0][1]): raise ValueError('partially present neutral_named')
    out={'model':pairs[0][0]['model'],'evidence':pairs[0][0]['evidence'],
         'cluster_unit':'normalized identical transcript' if is_catalogue else 'source_id',
         'n_states':len(records),'n_clusters':len(groups),'draws':draws,'seed':seed,'subgroups':{},
         'echo_definition':'normalized exact equality with either candidate',
         'forecast_differences':{},'echo_coalitions':{},'echo_outside_menu':{},
         'note':'exploratory paired changes, not a mediation or causal decomposition; allocation uses original forecasts, reranked within bootstrap draws'}
    for k in SCORES:
        delta=[abs(float(x[k])-float(y[k])) for x,y in pairs]
        out['forecast_differences'][k]={'changed_count':sum(z!=0 for z in delta),'max_abs':max(delta),'mean_abs':avg(delta)}
        raw=k+'_raw_ab'
        if all(raw in x and raw in y for x,y in pairs):
            vals=[abs(float(z)-float(w)) for x,y in pairs for aa,bb in zip(x[raw],y[raw]) for z,w in zip(aa,bb)]
            out['forecast_differences'][k]['raw_ab_changed_values']=sum(d!=0 for d in vals)
            out['forecast_differences'][k]['raw_ab_max_abs']=max(vals)
    for field in OUTPUTS:
        c=collections.Counter(('old_echo' if echo(x,field) else 'old_no_echo')+'__'+('new_echo' if echo(y,field) else 'new_no_echo') for x,y in pairs)
        out['echo_coalitions'][field]={k:c[k] for k in ('old_echo__new_echo','old_echo__new_no_echo','old_no_echo__new_echo','old_no_echo__new_no_echo')}
    for x,y in pairs:
        menu={normalize(z) for z in x['vocabulary']}; candidates={normalize(z) for z in x.get('candidate_names',x['candidate_years'])}
        intersects=bool(menu & candidates)
        out['echo_outside_menu'].setdefault('candidate_menu_overlap_states',0); out['echo_outside_menu']['candidate_menu_overlap_states']+=int(intersects)
        for name,r in [('original',x),('revised',y)]:
            for field in OUTPUTS:
                e=echo(r,field); out['echo_outside_menu'].setdefault(name+'_'+field+'_echo_outside_menu_count',0)
                out['echo_outside_menu'][name+'_'+field+'_echo_outside_menu_count']+=int(e and normalize(r[field]) not in menu)
    rng=random.Random(seed); ids=sorted(groups); bootstrap=[]
    for _ in range(draws): bootstrap.append([r for _ in ids for r in groups[rng.choice(ids)]])
    for name,predicate in [('all',lambda x:True),('same',lambda x:not x['different']),('different',lambda x:bool(x['different'])),('same_natural',lambda x:not x['different'] and x['dataset']=='situated')]:
        chosen=[(a,b) for x,y,a,b in records if predicate(x)]
        if not chosen: out['subgroups'][name]=None; continue
        result=summaries(chosen); distributions=collections.defaultdict(list); empty=0
        for sample in bootstrap:
            sub=[(a,b) for x,y,a,b in sample if predicate(x)]
            if not sub: empty+=1; continue
            for k,v in summaries(sub).items():
                if 'change' in v: distributions[k].append(v['change'])
                elif 'revised' in v: distributions[k].append(v['revised'])
        for k,v in result.items():
            ds=distributions[k]; v['ci95']=[percentile(ds,.025),percentile(ds,.975)] if ds else None
            v['ci_target']='change' if 'change' in v else 'revised'
        original_g=result['G']['original']; revised_g=result['G']['revised']
        out['subgroups'][name]={'n_states':len(chosen),'empty_bootstrap_draws':empty,'metrics':result,
            'AT_fell':result['AT']['change'] < 0,
            'G_reduction_original_minus_revised':original_g-revised_g,
            'G_reduction_ci95':[-result['G']['ci95'][1],-result['G']['ci95'][0]] if result['G']['ci95'] else None,
            'G_reduction_fraction_of_original':(original_g-revised_g)/original_g if original_g!=0 else None}
    return out


def read_jsonl(path):
    with path.open(encoding='utf-8') as f: return [json.loads(s) for s in f if s.strip()]


def main():
    p=argparse.ArgumentParser();p.add_argument('--original',required=True,type=Path);p.add_argument('--revised',required=True,type=Path)
    p.add_argument('--cluster-map',type=Path,help='JSON dialogue_id to transcript-cluster ID mapping for catalogue')
    p.add_argument('--draws',type=int,default=5000);p.add_argument('--seed',type=int,default=20261224);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args(); cluster=json.loads(a.cluster_map.read_text(encoding='utf8')) if a.cluster_map else None
    result=analyze_pairs(read_jsonl(a.original),read_jsonl(a.revised),cluster,a.draws,a.seed)
    result['inputs']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (a.original,a.revised)}
    if a.cluster_map: result['cluster_map_sha256']=hashlib.sha256(a.cluster_map.read_bytes()).hexdigest()
    with a.output.open('x',encoding='utf8') as f: json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
if __name__=='__main__': main()
