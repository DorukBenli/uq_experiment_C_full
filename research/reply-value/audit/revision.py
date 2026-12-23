import json, re, math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'local-data'; GPU=ROOT/'gpu'
def read(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def norm(v):
 a=np.array(v,dtype=float); assert np.isfinite(a).all() and (a>=0).all() and a.sum()>0; return a/a.sum()
def stage(st,ids):
 v=[]
 for ori in ('forward','reverse'):
  x=st[ori]
  if 'option_ids' in x: d=dict(zip(x['option_ids'],norm(x['probs'])))
  else: d=dict(zip(ids,norm([x[i] for i in ids])))
  assert set(d)==set(ids); v.append([d[i] for i in ids])
 return np.mean(v,axis=0)
def winner(p,ids): return min(range(len(p)),key=lambda i:(-p[i],ids[i]))
def threshold(p,c,k):
 v=[]
 for i in range(len(p)):
  if i==k or p[i]<=0: continue
  for r in range(3):
   if c[i,r]>c[k,r]:
    v.append(0. if c[k,r]==0 else np.log(p[k]/p[i])/np.log(c[i,r]/c[k,r]))
 return min(v,default=float('inf'))
def gain(p,c,k):
 j=p[:,None]*c; b=sum(max(j[:,r]-j[k,r]) for r in range(3)); return float(b)
def weights(s,t):
 w=np.zeros(len(t))
 for group in sorted(set(t)):
  ix=np.flatnonzero(t==group); remain=len(ix)/2
  for v in sorted(set(s[ix]),reverse=True):
   same=ix[s[ix]==v]; a=min(1.,max(0.,remain/len(same))); w[same]=a; remain-=a*len(same)
 return w
def summary(v,t):
 groups=sorted(set(t)); means=np.array([np.mean(v[t==g]) for g in groups]); rng=np.random.default_rng(9421); b=rng.integers(0,len(groups),(10000,len(groups))); return {'mean':float(means.mean()),'ci95':np.quantile(means[b].mean(axis=1),[.025,.975]).tolist(),'topics':len(groups)}
lead=re.compile(r'^\s*["\'\u201c\u2018(\[]*\s*(yes|no)\b',re.I); both=re.compile(r'\b(yes|no)\b',re.I)
def label(text):
 m=lead.search(text or '')
 if not m or len({x.group(1).lower() for x in both.finditer(text)})>1:return None,None
 return m.group(1).lower(),any(x.isalnum() for x in text[m.end():])
def run():
 records=read(DATA/'records.jsonl'); result={}
 for model in ('qwen','llama'):
  archive={x['id']:x for x in read(DATA/f'{model}.jsonl')}
  for turn in (2,3):
   rows=records if turn==2 else [r for r in records if r.get('q3','').strip() and r.get('a3','').strip()]; third={x['id']:x for x in read(GPU/f'{model}-third-full-01.jsonl')} if turn==3 else None
   if turn==3: assert len(third)==len(rows) and set(third)=={r['id'] for r in rows}
   if turn==2:
    raw=read(GPU/f'{model}-full-01.jsonl'); channel={(x['id'],x['option_id'],x['orientation']):x for x in raw}; assert len(raw)==len(channel)==sum(2*len(r['options']) for r in rows)
   ps=[]; cs=[]; idslist=[]; keys=[]; before=[]; after=[]; fullchoices=[]; B=[]; th=[]
   for r in rows:
    ids=[str(x['id']) for x in r['options']]; idslist.append(ids); st=archive[r['id']]['stages']['pre' if turn==2 else 'post']; p=stage(st,ids); k=winner(p,ids); key=ids.index(str(r['facet_id'])); C=[]
    for i,o in enumerate(ids):
     v=[]
     for z,ori in enumerate(('forward','reverse')):
      if turn==2: x=channel[(r['id'],o,ori)]; assert x['order']==(['yes','no','other'] if z==0 else ['other','no','yes']); q=[x['probabilities'][a] for a in ('yes','no','other')]
      else: q=third[r['id']]['channel'][i][z]
      v.append(norm(q))
     C.append(np.mean(v,axis=0))
    C=np.array(C); ps.append(p); cs.append(C); keys.append(key); before.append(k==key); item=archive[r['id']]['stages']['post'] if turn==2 else third[r['id']]['post']; fullchoices.append(winner(stage(item,ids),ids)); after.append(fullchoices[-1]==key); B.append(gain(p,C,k)); th.append(threshold(p,C,k))
   t=np.array([str(r['topic_id']) for r in rows]); groups=sorted(set(t)); before=np.array(before); after=np.array(after); delta=after.astype(int)-before.astype(int); B=np.array(B); B=np.where(B<1e-12,0,B); keys=np.array(keys); logp=[np.log(p,where=p>0,out=np.full_like(p,-np.inf)) for p in ps]; zero_key=sum(not np.isfinite(lp[k]) for lp,k in zip(logp,keys))
   def nll(i,inv): return logsumexp(logp[i]*inv)-logp[i][keys[i]]*inv
   matrix=np.full((len(rows),max(len(x) for x in logp)),-np.inf)
   for j,vec in enumerate(logp): matrix[j,:len(vec)]=vec
   goldlogs=matrix[np.arange(len(rows)),keys]
   temps={}
   for g in groups:
    ix=np.flatnonzero(t!=g); objective=lambda u: float(np.mean(logsumexp(matrix[ix]*u,axis=1)-goldlogs[ix]*u))
    if zero_key: temps[g]=None; continue
    opt=minimize_scalar(objective,bounds=(.01,1),method='bounded',options={'xatol':1e-13}); candidates=[(.01,objective(.01)),(1.,objective(1.)),(opt.x,opt.fun)]; val=min(x[1] for x in candidates); u=max(x[0] for x in candidates if x[1]<=val+1e-12); temps[g]=1/u
   arm={'rows':len(rows),'threshold_finite':int(sum(np.isfinite(th))),'threshold_below_1':int(sum(x<1 for x in th)),'structural_zero':int(sum(x>=1 for x in th)),'floored_zero':int(sum(B==0)),'structural_vs_floored_disagreements':int(sum((np.array(th)>=1)!=(B==0))),'zero_gold_prior':int(zero_key),'fit_range':None,'literal_status':'missing'}
   if not zero_key:
    newB=[]; nll0=[]; nllfit=[]; ent=[]
    for i,(p,c,ids) in enumerate(zip(ps,cs,idslist)):
     inv=1/temps[t[i]]; lp=logp[i]*inv; q=np.exp(lp-logsumexp(lp)); k=winner(p,ids); b=gain(q,c,k); newB.append(0. if b<1e-12 else b); nll0.append(nll(i,1)); nllfit.append(nll(i,inv)); ent.append(-sum(x*np.log(x) for x in p if x>0))
    newB=np.array(newB); nll0=np.array(nll0); nllfit=np.array(nllfit); ent=np.array(ent); w=weights(B,t); wt=weights(newB,t); wh=weights(ent,t)
    arm.update(fit_range=[min(temps.values()),max(temps.values())],heldout_nll=float(nllfit.mean()),original_nll=float(nll0.mean()),calibrated_zeros=int(sum(newB==0)),calibrated_minus_original=summary((wt-w)*delta,t),calibrated_minus_entropy=summary((wt-wh)*delta,t),intervals_condition_on_fitted_temperatures=True)
   litpath=GPU/(f'{model}-reader-full-01.jsonl' if turn==2 else f'{model}-literal3-full-01.jsonl')
   if litpath.exists():
    literal={x['id']:x for x in read(litpath)}; assert len(literal)==len(rows) and set(literal)=={r['id'] for r in rows}; indices=[]; literals=[]; suff=[]; polarity=[]; exact=[]
    for i,r in enumerate(rows):
     y,suffix=label(r['a2' if turn==2 else 'a3'])
     if y is None: continue
     ids=idslist[i]; pick=winner(stage(literal[r['id']][y],ids),ids); indices.append(i); literals.append(pick==keys[i]); suff.append(suffix); polarity.append(y); exact.append((r['a2' if turn==2 else 'a3']==y.capitalize()) and (pick!=fullchoices[i]))
    ix=np.array(indices); l=np.array(literals); f=after[ix]; pre=before[ix]; diff=f.astype(int)-l.astype(int); tags=np.array(suff); z=B[ix]==0
    def sub(mask):
     if not mask.any(): return {'n':0}
     return {'n':int(sum(mask)),'contrast':summary(diff[mask],t[ix][mask]),'cells':dict(Counter(f'{int(a)}{int(b)}' for a,b in zip(f[mask],l[mask])))}
    arm['literal_status']='complete'; arm['literal']={'n':len(ix),'polarity':dict(Counter(polarity)),'contrast':summary(diff,t[ix]),'cells':dict(Counter(f'{int(a)}{int(b)}' for a,b in zip(f,l))),'pre_errors':int(sum(~pre)),'full_repairs':int(sum(~pre&f)),'literal_repairs':int(sum(~pre&l)),'full_harms':int(sum(pre&~f)),'literal_harms':int(sum(pre&~l)),'exact_string_prediction_disagreements':int(sum(exact)),'B_zero':sub(z),'B_positive':sub(~z),'suffix_content':sub(tags),'suffix_none':sub(~tags),'zero_and_suffix':sub(z&tags),'zero_and_no_suffix':sub(z&~tags),'positive_and_suffix':sub(~z&tags),'positive_and_no_suffix':sub(~z&~tags)}
   result[f'{model}_turn{turn}']=arm
 (ROOT/'audit/revision-results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=np.array([.9,.1]); c=np.array([[.6,.4,0],[.4,.6,0]]); boundary=threshold(p,c,0); assert boundary>1
 def tempered(T): return norm(p**(1/T))
 assert gain(tempered(boundary),c,0)<1e-15 and gain(tempered(boundary*1.01),c,0)>0
 assert threshold(np.array([.5,.5]),np.array([[.6,.4,0],[.4,.6,0]]),0)==0
 assert math.isinf(threshold(np.array([.9,.1]),np.array([[.6,.4,0],[.6,.4,0]]),0))
 assert threshold(np.array([.9,.1]),np.array([[1,0,0],[0,1,0]]),0)==0
 run()
