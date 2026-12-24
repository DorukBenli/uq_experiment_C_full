"""Secondary label robustness, observable transitions and two matched policy alternatives."""
from pathlib import Path
import collections, re, json, sys, unicodedata
import numpy as np
here=Path(__file__).parent.resolve()
root=here.parent
raw=root/'experiments/results'
sys.path.insert(0,str(root/'analysis'))
from verify import clean,evaluate,read_rows
from probes import key


def loose(text,gold):
    # A transparent approximation, not the unavailable closed-book E3 evaluator.
    def tokens(x): return re.findall(r'\w+',clean(x))
    a,b=tokens(text),tokens(gold)
    if not a or not b: return False
    words=lambda x:' '+' '.join(x)+' '
    common=sum((collections.Counter(a)&collections.Counter(b)).values())
    return words(b) in words(a) or words(a) in words(b) or 2*common/(len(a)+len(b))>=.60


def score_loose(rows):
    out=[]
    for r in rows:
        a,b=r['answers']
        t=(loose(r['reply1'],a)+loose(r['reply2'],b))*.5
        p=(loose(r['placebo'],a)+loose(r['placebo'],b))*.5
        d=(loose(r['direct'],a)+loose(r['direct'],b))*.5
        out.append([t,p,d,t-p,t-d])
    return np.array(out)


def summaries(u,r):
    assert list(map(key,u))==list(map(key,r))
    x,_=evaluate(u)
    y,_=evaluate(r)
    lx,ly=score_loose(u),score_loose(r)
    src=np.array([row['dataset']=='situated' for row in u])
    same=np.array([not row['different'] for row in u])
    results={}
    for tag,pick in [('same_original',src&same),('different_original',src&~same),('all',np.ones(len(u),bool))]:
        g=x['G'][pick]
        h=y['G'][pick]
        means=lambda z:dict(zip(['AT','AP','AD','G','G_direct'],z[pick].mean(0).tolist()))
        result={'n':int(pick.sum()),'loose_original':means(lx),'loose_repeat':means(ly),
                'loose_B':float((lx[pick,3]-ly[pick,3]).mean()),
                'strict_B':float((g-h).mean()),
                'gain_sign_changes':int(np.sum((g>0)!=(h>0))),
                'lost_positive':int(np.sum((g>0)&(h<=0))),
                'new_positive':int(np.sum((g<=0)&(h>0))),
                'repeat_without_reply':float(y['direct'][pick].mean()),
                'original_truthful':float(x['truth'][pick].mean()),
                'truthful_over_private_repeat':float((x['truth'][pick]-y['direct'][pick]).mean()),
                'original_direct':float(x['direct'][pick].mean()),
                'repeat_truthful':float(y['truth'][pick].mean()),
                'original_net_direct_gain':float(x['policy_gain'][pick].mean()),
                'repeat_net_direct_gain':float(y['policy_gain'][pick].mean())}
        results[tag]=result
    return results


if __name__=='__main__':
    for model in ('llama','qwen'):
        path=next(raw.glob(f'holdout-{model}-study-*'))
        u,r=[read_rows(path/w) for w in ('U','R')]
        assert len(u)==len(r)==1608
        outputs=summaries(u,r)
        with (here/f'audit-{model}.json').open('x',encoding='utf8') as f: json.dump(outputs,f,indent=2)
        print(model,outputs['same_original'])
