"""Reconstruct D, check the blind prompt hashes and evaluate fixed-reader allocations."""
import json, csv, sys, zipfile
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RV = ROOT.parent/'reply-value'
DEST = ROOT/'experiments/results'
sys.path[:0] = [str(ROOT/'gpu'), str(RV/'code')]
from evidence import examples, MODELS, RECORD_SHA
from selectors_build import selectors
from scores import allocation
from analyze import Replay
from cohort import dump

def get(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def aligned(a):
    j = a['i']
    return a['ab'][j]-a['ab'][1-j]

def inspect(z, m, pilot):
    base = m+('-pilot-' if pilot else '-full-')+'01'
    lines = z.read(base+'.log').decode().splitlines()
    meta = next(json.loads(s) for s in lines if s.startswith('{"model"'))
    assert (meta['model'],meta['checkpoint'])==MODELS[m] and meta['pilot']==pilot
    assert meta['records']==RECORD_SHA and meta['choices']==sha256((ROOT/'gpu/choices.json').read_bytes()).hexdigest()
    assert meta['script']==sha256((ROOT/'gpu/evidence.py').read_text(encoding='utf8').replace('\r\n','\n').encode()).hexdigest()
    assert ' rc 0 wall ' in lines[-1] and meta['batch']==64
    raw = z.read(base+'.jsonl')
    rows = list(map(json.loads, raw.splitlines()))
    assert len(rows)==(12 if pilot else 1798)
    output={}
    for (task,msg), row in zip(examples(records,choices,m,pilot),rows,strict=True):
        assert all(row[k]==v for k,v in task.items()) and len(row['ab'])==2
        assert np.all(np.isfinite(row['ab']+[row['logmass']])) and row['logmass']<1.e-4
        k=(row['turn'],row['id'],row['reverse'])
        assert k not in output and row['i']==int(not row['reverse'])
        output[k]=row
    return output, dict(meta=meta, name=base, n=len(rows), sha256=sha256(raw).hexdigest(),
                        seconds=float(lines[-1].split()[-1]),peak_gib=float(lines[-2].split()[-1]))

def analyze(m,turn,full):
    hist=get(DEST/f'{m}-turn{turn}-cases.csv')
    col=lambda k:np.array([float(x[k]) for x in hist])
    order=np.array([[aligned(full[turn,x['id'],rev]) for rev in (False,True)] for x in hist])
    mass=np.array([[np.exp(full[turn,x['id'],rev]['logmass']) for rev in (False,True)] for x in hist])
    pre,post=col('pre'),col('post')
    rep=Replay(np.array([x['topic'] for x in hist]),pre,post)
    d=rep.d
    vals=dict(D=order.mean(axis=1),forward=order[:,0],reverse=order[:,1],
              H=col('H'),R=col('consensus'),unconditional_insufficiency=(mass/(1.+np.exp(-order))).mean(axis=1))
    if turn==2:
        original=get(RV/'experiments/results'/f'{m}-cases.csv')
        assert [r['id'] for r in original]==[r['id'] for r in hist]
        for k in ['ask','words','B','S2']:
            if k in original[0]:
                vals[k]=np.array([float(x[k]) for x in original])
    w={k:allocation(a,rep.groups) for k,a in vals.items()}
    assert np.allclose(w['H'],col('w_H'))
    v=w['D']
    assert np.allclose(rep.M@v,.5)
    dif=v-w['H']
    out=dict(n=len(hist),min_mass=mass.min(),median_mass=np.median(mass),
             low_mass_90=int(np.sum(mass<.9)), label_flips=int(np.sum((order[:,0]>0)!=(order[:,1]>0))),
             either_zero=int((order==0).any(axis=1).sum()), unique=int(len(set(vals['D']))),
             nonzero_delta_alloc=int((abs(dif)>1.e-10).sum()),changed_effect=int(np.sum((abs(dif)>1.e-10)&(d!=0))),
             repair_difference=rep.summary(dif*(d>0)), harm_avoidance=rep.summary(-dif*(d<0)),
             accuracy=rep.summary(pre+v*d), error_auc=rep.auc(vals['D'],pre>=0,pre==0)[0],
             repair_auc=rep.auc(vals['D'],pre==0,d>0)[0],
             matched_residual=rep.summary((v-rep.matched(v))*d),
             comparisons={k:dict(accuracy=rep.summary(pre+u*d),D_minus=rep.summary((v-u)*d),vs_H=rep.summary((u-w['H'])*d))
                          for k,u in w.items()},
             vs_random=rep.summary((v-.5)*d), vs_H=rep.summary(dif*d),
             other_budgets={str(b):rep.summary((allocation(vals['D'],rep.groups,b)-allocation(vals['H'],rep.groups,b))*d)
                            for b in (.25,.75)})
    with (DEST/f'{m}-turn{turn}-D.csv').open('w',encoding='utf8',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['id','topic','pre','post',*vals,*['w_'+k for k in w]])
        for i,x in enumerate(hist):
            wr.writerow([x['id'],x['topic'],pre[i],post[i],*[v[i] for v in vals.values()],*[v[i] for v in w.values()]])
    return out

if __name__=='__main__':
    assert aligned(dict(i=1,ab=[4,6]))==aligned(dict(i=0,ab=[6,4]))==2.
    raw=(RV/'local-data/records.jsonl').read_bytes()
    assert sha256(raw).hexdigest()==RECORD_SHA
    records=list(map(json.loads,raw.splitlines()))
    choices=selectors(records)
    assert choices==json.loads((ROOT/'gpu/choices.json').read_bytes())
    result={'runs':[],'arms':{}}
    with zipfile.ZipFile(ROOT/'experiments/evidence.zip') as z:
        assert z.testzip() is None
        for m in MODELS:
            pilot,log1=inspect(z,m,True)
            full,log2=inspect(z,m,False)
            result['runs'].extend([log1,log2])
            assert all(v['prompt_hash']==full[k]['prompt_hash'] for k,v in pilot.items())
            for t in (2,3):
                value=analyze(m,t,full)
                print(m,t,value['accuracy']['mean'],value['vs_H'],value['label_flips'],value['min_mass'])
                result['arms'][m+'_turn'+str(t)]=value
    dump(DEST/'evidence.json',result)
