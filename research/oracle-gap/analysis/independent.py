"""Independent arithmetic audit of raw runner output; no analysis-core imports.

Usage: python research/oracle-gap/analysis/independent.py path/to/outputs
Prints JSON to stdout. Requires numpy. Reads original frozen records as labels.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / 'reply-value/local-data/records.jsonl'
EXPECTED = '7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'

def unit(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or (x < 0).any() or x.sum() <= 0: raise ValueError('invalid probability')
    return x / x.sum()

def mean_orders(d, n):
    f, r = np.asarray(d['f'], float), np.asarray(d['r'], float)
    if f.shape != (n,) or r.shape != (n,) or abs(f.sum()-1)>1e-5 or abs(r.sum()-1)>1e-5: raise ValueError('bad orientation shape or normalization')
    return unit((unit(f)+unit(r))/2)

def weights(scores, groups):
    scores=np.asarray(scores); w=np.zeros(len(scores))
    for ix in groups:
        z=scores[ix]; k=len(ix)/2; cut=np.sort(z)[-int(np.ceil(k))]
        above=z>cut; tied=z==cut
        w[ix]=above+tied*((k-above.sum())/tied.sum())
        assert abs(w[ix].sum()-k)<1e-9
    return w

def history_oracle(gains, groups, histories):
    w=np.zeros(len(gains))
    for ix in groups:
        buckets=collections.defaultdict(list)
        for i in ix: buckets[histories[i]].append(i)
        ordered=sorted(buckets.values(),key=lambda b: -float(np.mean(gains[b])))
        left=len(ix)/2
        for b in ordered:
            alloc=min(1.,left/len(b)); w[b]=alloc; left-=alloc*len(b)
        assert abs(left)<1e-9
    return w

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('outputs',type=Path); a=ap.parse_args()
    raw=RECORDS.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED: raise ValueError('cohort hash mismatch')
    rows=[json.loads(x) for x in raw.splitlines() if x.strip()]
    out=[json.loads(x) for x in (a.outputs/'results.jsonl').read_bytes().splitlines() if x.strip()]
    by_id={r['id']:r for r in out}
    if len(by_id)!=len(rows) or set(by_id)!={r['id'] for r in rows}: raise ValueError('missing, extra or duplicate result IDs')
    with np.load(a.outputs/'hidden.npz',allow_pickle=False) as h:
        ids=list(h['ids']);
        if ids != [r['id'] for r in rows] or h['hidden'].shape[0]!=len(rows) or h['hidden_q'].shape[0]!=len(rows): raise ValueError('hidden alignment mismatch')
        if not np.isfinite(h['hidden']).all() or not np.isfinite(h['hidden_q']).all(): raise ValueError('nonfinite hidden')
    topics=sorted({r['topic_id'] for r in rows}); groups=[np.array([i for i,r in enumerate(rows) if r['topic_id']==t],dtype=int) for t in topics]
    history=[(r['request'],r['q1'],r['a1'],r['q2'],tuple((o['id'],o['text']) for o in r['options'])) for r in rows]
    H=[]; B=[]; correct={k:[] for k in ('D_U','D_R','D_C','T_U','T_R','T_C')}
    for r in rows:
        o=by_id[r['id']]; option_ids=[x['id'] for x in r['options']]; n=len(option_ids)
        if o['option_ids']!=option_ids or len(o['channel'])!=n: raise ValueError('option alignment mismatch')
        p=mean_orders(o['arms']['D_U'],n); c=np.stack([mean_orders(x,3) for x in o['channel']])
        H.append(float(-(p*np.log(np.maximum(1e-300,p))).sum()))
        b=float((p[:,None]*c).max(axis=0).sum()-p.max())
        if b < -1e-10: raise ValueError('negative decision information')
        B.append(0. if b < 1e-12 else b)
        for arm in correct:
            q=mean_orders(o['arms'][arm],n); maxval=q.max(); chosen=min(option_ids[i] for i in np.flatnonzero(q==maxval))
            correct[arm].append(float(chosen==r['facet_id']))
    correct={k:np.array(v) for k,v in correct.items()}
    wh,wb=weights(H,groups),weights(B,groups)
    def topicmeans(v): return np.array([np.mean(v[ix]) for ix in groups])
    def avg(v): return float(topicmeans(v).mean())
    policies={}; ors={}
    for d in ('U','R','C'):
        for t in ('U','R','C'):
            direct=correct['D_'+d]; ask=correct['T_'+t]; gain=ask-direct
            wo=weights(gain,groups); wv=history_oracle(gain,groups,history)
            vals={'direct':avg(direct),'ask_all':avg(ask),'random_half':avg(direct+0.5*gain),'H':avg(direct+wh*gain),'B':avg(direct+wb*gain),'visible_history_oracle':avg(direct+wv*gain),'episode_oracle':avg(direct+wo*gain)}
            assert vals['visible_history_oracle'] <= vals['episode_oracle']+1e-12
            vals['headroom']=vals['episode_oracle']-vals['random_half']
            vals['regret_H']=vals['episode_oracle']-vals['H']; vals['regret_B']=vals['episode_oracle']-vals['B']
            vals['recovery_H']=(vals['H']-vals['random_half'])/vals['headroom'] if vals['headroom']>1e-12 else None
            vals['recovery_B']=(vals['B']-vals['random_half'])/vals['headroom'] if vals['headroom']>1e-12 else None
            policies[d+'_'+t]=vals; ors[d+'_'+t]=topicmeans((wb-wh)*gain)
    mu,mr,mc=ors['U_U'],ors['R_U'],ors['C_U']; contrast=mr-mu
    identity=topicmeans((wb-wh)*(correct['D_U']-correct['D_R']))
    if not np.allclose(contrast,identity,atol=1e-12,rtol=0): raise ValueError('contrast identity failure')
    rng=np.random.default_rng(9421); sample=rng.integers(0,len(topics),size=(10000,len(topics)))
    def interval(x,alpha):
        boots=x[sample].mean(axis=1)
        return {'estimate':float(x.mean()),'interval':[float(v) for v in np.quantile(boots,[alpha,1-alpha])]}
    result={'n':len(rows),'topics':len(topics),'source_sha256':EXPECTED,'results_sha256':hashlib.sha256((a.outputs/'results.jsonl').read_bytes()).hexdigest(),'primary':{'M_U':interval(mu,.05/6),'M_R':interval(mr,.05/6),'L':interval(contrast,.05/6)},'secondary':{'M_C':interval(mc,.025),'M_R_minus_M_C':interval(mr-mc,.0125),'crossed_interaction':interval(topicmeans((correct['T_R']-correct['D_R'])-(correct['T_C']-correct['D_C'])),.0125)},'policies':policies,'opposing_selection_mass':avg(abs(wb-wh))/2,'topics_with_distinct_choices':sum(bool(np.any(wb[ix]!=wh[ix])) for ix in groups),'exact_B_zeros':sum(x==0 for x in B),'bootstrap':{'resamples':10000,'seed':9421,'unit':'topic','rng':'numpy.default_rng'},'notes':'H/B are raw per-episode scores. Intervals condition on archived model outputs. History oracle uses exact visible inputs within topic.'}
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__': main()
