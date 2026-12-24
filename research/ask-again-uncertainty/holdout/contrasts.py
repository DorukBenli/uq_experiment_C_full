"""Further paired summaries for H3. Use scores saved before the bootstrap."""
from pathlib import Path
import json,sys
import numpy as np
from threadpoolctl import threadpool_limits
from predict import load_arm, key, assess, report, raw, here
import transfer_table, scoreboard

pred=here/'predictions'
tables=['random','JS','S','menu_gain','menu_alignment','hidden_gain','hidden_alignment',
        'joint_gain','joint_alignment','oracle_gain','oracle_alignment']
comparators=['menu_gain','JS','parser','next_token_entropy','joint_alignment','hidden_gain']

@threadpool_limits.wrap(limits=1)
def compare(model):
    f=next(raw.glob(f'holdout-{model}-study-*'))
    reference=json.loads((pred/f'predict-{model}.json').read_text(encoding='utf8'))
    alloc={}
    for w,prefix in [('U',''),('R','repeat-')]:
        dev=next(raw.glob(prefix+model+'-full-study-*'))
        # Separate implementation from the Colab summary, all rows of the H3 notebook table.
        vals=reference[w]['pooled']['values']
        check=transfer_table.fit(dev,f/w,scoreboard).values
        full=[[vals[k][t]['level'][0] for t in ('gain','alignment')] for k in tables]
        np.testing.assert_allclose(check,100*np.array(full),atol=1e-9,rtol=0)
        rows,_=load_arm(f/w)
        scores=[json.loads(line) for line in (pred/f'scores-{model}-{w}.jsonl').read_text(encoding='utf8').splitlines()]
        assert all(json.loads(json.dumps(key(r)))==s['key'] for r,s in zip(rows,scores,strict=True))
        keys=set(comparators+tables+['menu_direct','hidden_direct','tfidf_gain','tfidf_alignment','joint_direct'])
        frozen={k:np.array([s['scores'][k] for s in scores]) for k in keys if not k.startswith('oracle_') and k!='random'}
        _,alloc[w]=assess(rows,frozen,5000)
        for k,v in alloc[w].items():
            np.testing.assert_allclose(report(v[:,0]),vals[k]['gain']['level'],atol=1e-12,rtol=0)
    out={}
    for k in ['hidden_gain','joint_gain','joint_direct']:
        for other in comparators:
            if k==other:continue
            dif={w:a[k]-a[other] for w,a in alloc.items()}
            dif['R_minus_U']=dif['R']-dif['U']
            out[k+' minus '+other]={w:{t:report(v[:,j]) for j,t in enumerate(('gain','alignment','direct'))} for w,v in dif.items()}
    return out

if __name__=='__main__':
    result={m:compare(m) for m in ('llama','qwen')}
    with (pred/'contrasts.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('Verified all 88 notebook point estimates. Contrast intervals in predictions/contrasts.json.')
