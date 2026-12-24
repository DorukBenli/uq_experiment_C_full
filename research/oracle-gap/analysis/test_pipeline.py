"""Synthetic endpoints on real menu shapes, never study predictions."""
import tempfile,json
from pathlib import Path
import numpy as np
import core,evaluate,extension
base=Path(__file__).resolve().parents[2]
rows=evaluate.read(base/'reply-value/local-data/records.jsonl')
rng=np.random.default_rng(123)
def arm(n):
    return dict(f=rng.dirichlet(np.ones(n)).tolist(),r=rng.dirichlet(np.ones(n)).tolist(),mass_f=.9,mass_r=.8,tokens_f=12,tokens_r=13)
def row(r):
    opts=[x['id'] for x in r['options']]
    return dict(id=r['id'],option_ids=opts,arms={k:arm(len(opts)) for k in core.ARMS},channel=[arm(3) for i in opts])
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    z=[row(r) for r in rows]
    (p/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in z),encoding='utf8')
    np.savez(p/'hidden.npz',ids=np.array([r['id'] for r in rows]),hidden=rng.normal(size=(450,21)),hidden_q=rng.normal(size=(450,21)))
    out,frame=evaluate.calculate(rows,p)
    print('Tested complete pipeline with artificial data.',len(json.dumps(out,allow_nan=False)),frame.shape,flush=True)
    keys=['q3_4','q3_06','q3_17','q3_8','q25_7','llama_8']
    extra,pred=extension.run(rows,dict.fromkeys(keys,z),dict.fromkeys(keys,frame),dict.fromkeys(keys,p))
    assert abs(extra['mixtures']['U']['vs_base']['oracle'][0])<1e-10
    print('Mixture and helper checks passed',len(json.dumps(extra,allow_nan=False)))
