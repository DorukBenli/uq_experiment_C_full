"""Fit on 63 development questions only. Score disjoint archived prompts without tuning."""
from pathlib import Path
import sys, json, hashlib, argparse
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.feature_extraction.text import TfidfVectorizer

here=Path(__file__).resolve().parent
project=here.parent
raw=project/'experiments/results'
devdata=project.parents[1]/'pipeline/pretoken-steering/reclarification/followup_situated'
sys.path.insert(0,str(project/'analysis'))
from analyze import metrics,weights
from probes import key,lexical,load_arm,sea,kernel


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(rows):
    # No generation, reference, or accuracy fields used in the predictive features.
    result=[]
    for r in rows:
        m=metrics(dict(r,direct='',reply1='',reply2='',placebo='',answers=['x','y'],different=1))
        result.append([m[k] for k in ('entropy','ask','V','R','S','JS','TV','disagreement')]
                      +[np.mean([abs(r['p1']-.5),abs(r['p2']-.5)]),min(abs(r['p1']-.5),abs(r['p2']-.5))])
    return np.array(result)


def predict(train,x,held,h):
    assert len(train)==len(x)==252 and len(held)==len(h)==1608 and h.shape[1]==x.shape[1]
    assert set(r['source_id'] for r in train).isdisjoint(r['source_id'] for r in held)
    assert len(set(map(key,held)))==1608
    a=np.arange(len(train))
    b=np.arange(len(held))+len(train)
    fit_text=lexical(train,devdata)
    test_text=lexical(held,here/'data')
    tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True).fit(fit_text)
    matrices={'hidden':np.vstack([x,h]).astype(float),'menu':features(train+held),
              'tfidf':tf.transform(np.r_[fit_text,test_text])}
    kernels={k:kernel(mat,a,b) for k,mat in matrices.items()}
    kernels['joint']=tuple((i+j)/2 for i,j in zip(kernels['menu'],kernels['hidden']))
    y=np.array([[metrics(r)[k] for k in ('G','G_align','G_direct')] for r in train])
    targets=['gain','alignment','direct']
    scores={}
    for k,(train_k,held_k) in kernels.items():
        pred=held_k@np.linalg.solve(train_k+np.eye(len(a)),y-y.mean(0))+y.mean(0)
        for j,t in enumerate(targets): scores[k+'_'+t]=pred[:,j]
    ms=[metrics(r) for r in held]
    for k in ('S','JS','V','R','TV','entropy','ask','disagreement','parser'):
        scores[k]=np.array([m[k] for m in ms])
    scores['next_token_entropy']=np.array([r['next_token_entropy'] for r in held])
    return scores,{k:int(v.shape[1]) for k,v in matrices.items()}


def allocated(s,y,ix,counts):
    """Per-resample gains. Explicitly split tied score blocks and restore row weights."""
    vals,block=np.unique(-np.asarray(s),return_inverse=True)
    order=np.argsort(block,kind='stable')
    group=block[order]
    start=np.flatnonzero(np.r_[True,np.diff(group)!=0])
    result=[]
    for pos in range(0,len(counts),192):
        w=counts[pos:pos+192,ix[order]]
        mass=np.add.reduceat(w,start,axis=1)
        before=np.cumsum(mass,axis=1)-mass
        budget=w.sum(1,keepdims=True)*.5
        frac=np.clip((budget-before)/np.maximum(1,mass),0,1)
        chosen=frac[:,group]*w
        assert np.allclose(chosen.sum(1),budget[:,0])
        result.append((chosen@y[order])/w.sum(1,keepdims=True))
    return np.vstack(result)


def report(vec):
    return [float(vec[0]),*np.quantile(vec[1:],[.025,.975]).tolist()]


def assess(rows,scores,draws=5000):
    ms=[metrics(r) for r in rows]
    y=np.array([[m[k] for k in ('G','G_align','G_direct')] for m in ms])
    base=np.array([[m['AP'],0,m['AD']] for m in ms])
    ids,ix=np.unique([r['source_id'] for r in rows], return_inverse=True)
    counts=np.vstack([np.ones(len(ids),int),np.random.default_rng(20261224).multinomial(
        len(ids),np.full(len(ids),1/len(ids)),size=draws)])
    def avg(a):
        grouped=np.zeros((len(ids),a.shape[1]))
        np.add.at(grouped,ix,a)
        return (counts@grouped)/(counts@np.bincount(ix))[:,None]
    baseline=avg(base)
    scores={**scores,'random':np.zeros(len(rows)),'oracle_gain':y[:,0],
            'oracle_alignment':y[:,1],'oracle_direct':y[:,2]}
    allocation={name:allocated(s,y,ix,counts)+baseline for name,s in scores.items()}
    values={}
    for k,v in allocation.items():
        by_target={}
        for j,t in enumerate(('gain','alignment','direct')):
            by_target[t]={'level':report(v[:,j])}
            for ref in ('random','menu_'+t,'hidden_'+t,'JS','S','oracle_'+t):
                by_target[t]['vs_'+ref]=report(v[:,j]-allocation[ref][:,j])
        values[k]=by_target
    overlap={}
    for k in ('menu','hidden','joint','tfidf'):
        w1,w2=[np.array(weights(scores[k+t].tolist(),.5)) for t in ('_gain','_alignment')]
        overlap[k]=float(np.minimum(w1,w2).sum()/w1.sum())
    return dict(values=values,overlap=overlap,clusters=len(ids),states=len(rows)),allocation


@threadpool_limits.wrap(limits=1)
def main(model,out,draws=5000):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    dest=out/('predict-'+model+'.json')
    assert not dest.exists()
    study=next(raw.glob('holdout-'+model+'-study-*'))
    other='llama' if model=='qwen' else 'qwen'
    other_dir=next(raw.glob('holdout-'+other+'-study-*'),None)
    report_all={'model':model,'draws':draws,'seed':20261224,
                'schema':'[point, paired percentile 2.5%, 97.5%] in proportions. Gain level includes AP, direct level includes AD. Alignment is allocated gain.',
                'hashes':{f.name:digest(f) for f in (Path(__file__),project/'analysis/probes.py',project/'analysis/analyze.py')}}
    arrays={}
    for w,prefix in [('U',''),('R','repeat-')]:
        train_dir=next(raw.glob(prefix+model+'-full-study-*'))
        train,x=load_arm(train_dir)
        test,h=load_arm(study/w)
        scores,dims=predict(train,x,test,h)
        if other_dir is not None:
            other_rows,_=load_arm(other_dir/w)
            scores.update(sea(test,other_rows))
        assert all(np.isfinite(v).all() for v in scores.values())
        # Scores above have been frozen before using outcome labels for allocation evaluation.
        with (out/f'scores-{model}-{w}.jsonl').open('x',encoding='utf8') as f:
            for i,r in enumerate(test):
                f.write(json.dumps({'key':key(r),'scores':{k:float(v[i]) for k,v in scores.items()}},allow_nan=False)+'\n')
        result={'dims':dims,'train_keys':[key(r) for r in train],
                'hashes':{str(f.relative_to(project)):digest(f) for d in [train_dir,study/w] for f in d.glob('*') if f.is_file()}}
        for name in ('pooled','situated','situated_counterfactual'):
            keep=np.array([name=='pooled' or name==r['dataset'] for r in test])
            sub,al=assess([r for i,r in enumerate(test) if keep[i]],{k:v[keep] for k,v in scores.items()},draws)
            result[name]=sub
            if name=='pooled': arrays[w]=al
        report_all[w]=result
    report_all['R_minus_U_change_in_advantage_over_random']={
        k:[report((arrays['R'][k]-arrays['R']['random']-arrays['U'][k]+arrays['U']['random'])[:,j])
           for j in range(3)] for k in arrays['U']}
    with dest.open('x',encoding='utf8') as f: json.dump(report_all,f,allow_nan=False,indent=1)
    print(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['llama','qwen'])
    p.add_argument('--out',type=Path,default=here/'predictions')
    p.add_argument('--draws',type=int,default=5000)
    a=p.parse_args()
    main(a.model,a.out,a.draws)
