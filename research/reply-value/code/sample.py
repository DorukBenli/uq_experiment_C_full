"""Select a deterministic sample from the union of disagreements for an audit."""
import sys,hashlib
from cohort import HERE,OUT,load,top,dump,ORIGINAL,GPU
sys.path.insert(0,str(GPU))
from validate_channel import label


def selection(turn):
    raw=load(ORIGINAL/'records.jsonl')
    pool=set()
    for model in ['qwen','llama']:
        base=load(ORIGINAL/f'{model}.jsonl') if turn==2 else load(GPU/f'{model}-third-full-01.jsonl')
        full={r['id']:top((r['stages']['post'] if turn==2 else r['post'])['mean_probs']) for r in base}
        arm='reader' if turn==2 else 'literal3'
        alt={r['id']:r for r in load(GPU/f'{model}-{arm}-full-01.jsonl')}
        for r in raw:
            k=r['id']
            pol=label(r[f'a{turn}'])
            if pol not in ('yes','no') or k not in full:
                continue
            if top(alt[k][pol]['mean_probs'])!=full[k]:
                pool.add(k)
    ix=sorted(pool,key=lambda k: hashlib.sha256(f'reply-audit/{turn}/{k}'.encode()).digest())[:20]
    print('Turn',turn,'disagreements in union',len(pool),'sampled',len(ix))
    return [dict(turn=turn,id=k) for k in ix]


if __name__=='__main__':
    rows=selection(2)
    if (GPU/'llama-literal3-full-01.jsonl').exists():
        rows+=selection(3)
    dump(HERE/'audit/review-sample.json',rows)
