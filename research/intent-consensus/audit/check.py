import json, zipfile, hashlib, csv
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
read=lambda p:[json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]
def archived(path,name):
    with zipfile.ZipFile(path) as z: return [json.loads(x) for x in z.read(name).splitlines()]
def weights(s,groups):
    w=np.zeros(len(s))
    for g in groups:
        n=len(g)/2; c=sorted(s[g],reverse=True)[int(np.ceil(n))-1]; gt=s[g]>c; eq=s[g]==c
        w[g]=gt+eq*((n-gt.sum())/eq.sum())
        assert abs(w[g].sum()-n)<1e-10
    return w
def norm(d,ids):
    v=np.array([d[k] for k in ids],dtype=float); return v/v.sum()
def top(d): return sorted(d,key=lambda x:(-d[x],x))[0]
def test():
    g=[np.arange(5),np.arange(5,9)]; x=np.array([2,2,2,1,0,1,1,1,1]); w=weights(x,g)
    assert np.allclose(w[:3],5/6) and np.allclose(w[5:],.5)
    rng=np.random.default_rng(4); perm=rng.permutation(9); inv=np.argsort(perm); gp=[np.flatnonzero(np.isin(perm,a)) for a in g]
    assert np.allclose(weights(x[perm],gp)[inv],w)
    assert np.allclose(weights(np.ones(9),g),.5)
test()
rows=read(R/'reply-value/local-data/records.jsonl'); byid={x['id']:x for x in rows}; assert len(byid)==len(rows)==450
sha=hashlib.sha256((R/'reply-value/local-data/records.jsonl').read_bytes()).hexdigest(); assert sha=='7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'
old={m:archived(R/'reply-value/experiments/prior-scores.zip',m+'.jsonl') for m in ('qwen','llama')}
third={m:archived(R/'reply-value/experiments/reply_third.zip',m+'-third-full-01.jsonl') for m in old}
for m in old:
    assert [x['id'] for x in old[m]]==[x['id'] for x in rows]
    assert all(x['meta']['input_sha256']==sha for x in old[m]+third[m])
    assert [x['id'] for x in third[m]]==[x['id'] for x in rows if x['q3'].strip() and x['a3'].strip()]
out={}
for turn in (2,3):
  for m,peer in [('qwen','llama'),('llama','qwen')]:
    a={x['id']:x for x in old[m]}; b={x['id']:x for x in old[peer]}; t={x['id']:x for x in third[m]}
    chosen=rows if turn==2 else [x for x in rows if x['id'] in t]
    score=[]; ent=[]; pre=[]; post=[]; topics=[]; disagree=[]; histories=[]
    for x in chosen:
        i=x['id']; ids=[o['id'] for o in x['options']]; stage='pre' if turn==2 else 'post'
        p0=a[i]['stages'][stage]['mean_probs']; q0=b[i]['stages'][stage]['mean_probs']; end=a[i]['stages']['post']['mean_probs'] if turn==2 else t[i]['post']['mean_probs']
        assert list(p0)==list(q0)==list(end)==ids and x['topic_id']==a[i]['topic_id']==b[i]['topic_id']
        p,q=norm(p0,ids),norm(q0,ids); k=ids.index(top(p0)); score.append((p[np.arange(len(p))!=k].sum()+q[np.arange(len(q))!=k].sum())/2)
        ent.append(-sum(v*np.log(v) for v in p if v>0)); pre.append(int(top(p0)==x['facet_id'])); post.append(int(top(end)==x['facet_id'])); topics.append(x['topic_id']); disagree.append(top(p0)!=top(q0))
        histories.append(json.dumps([x['topic_id']]+[x[k] for k in (('request','q1','a1') if turn==2 else ('request','q1','a1','q2','a2'))]+[x['options']],sort_keys=True))
    s=np.array(score); h=np.array(ent); a0=np.array(pre); d=np.array(post)-a0; topics=np.array(topics); groups=[np.flatnonzero(topics==k) for k in sorted(set(topics))]; wr=weights(s,groups); wh=weights(h,groups); wo=weights(d,groups)
    # Outcome-informed ceiling restricted to identical visible inputs receiving equal weights.
    wf=np.zeros(len(chosen))
    for g in groups:
        partitions={}
        for j in g: partitions.setdefault(histories[j],[]).append(j)
        budget=len(g)/2
        for ix in sorted(partitions.values(),key=lambda ix:-float(d[ix].mean())):
            take=min(1.,budget/len(ix)); wf[ix]=take; budget-=take*len(ix)
        assert abs(budget)<1e-9
    rng=np.random.default_rng(9421); draw=rng.integers(0,len(groups),(10000,len(groups)))
    def summ(x):
        v=np.array([x[g].mean() for g in groups]); return {'mean':float(v.mean()),'ci95':np.quantile(v[draw].mean(axis=1),[.025,.975]).tolist()}
    csvpath=R/'intent-consensus/experiments/results'/f'{m}-turn{turn}-cases.csv'
    compare=None
    if csvpath.exists():
        with csvpath.open(encoding='utf8',newline='') as f: c=list(csv.DictReader(f))
        assert [x['id'] for x in c]==[x['id'] for x in chosen]
        compare={key:float(np.max(np.abs(vals-np.array([float(x[key]) for x in c])))) for key,vals in [('H',h),('consensus',s),('w_H',wh),('w_consensus',wr),('pre',a0),('post',a0+d)]}
    out[f'{m}_turn{turn}']={'n':len(chosen),'topics':len(groups),'history_groups':len(set(histories)),'disagreements':int(sum(disagree)),'entropy':summ(a0+wh*d),'consensus':summ(a0+wr*d),'contrast':summ((wr-wh)*d),'vs_random':summ((wr-.5)*d),'oracle':summ(a0+wo*d),'history_constrained_oracle':summ(a0+wf*d),'history_constrained_oracle_vs_entropy':summ((wf-wh)*d),'oracle_vs_entropy':summ((wo-wh)*d),'changed':int(np.sum(np.abs(wr-wh)>1e-10)),'changed_outcomes':int(np.sum((np.abs(wr-wh)>1e-10)&(d!=0))),'repair_contribution':summ((wr-wh)*(d>0)),'harm_contribution':summ(-(wr-wh)*(d<0)),'max_abs_csv_difference':compare}
(HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(json.dumps(out,indent=2))
