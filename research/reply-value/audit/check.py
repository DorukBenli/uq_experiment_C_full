import json, math, hashlib, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
PROJECT=Path(__file__).resolve().parents[1]
R=PROJECT.parents[1]; BASE=R.parent
LOCAL=PROJECT/'local-data'
RECORDS=LOCAL/'records.jsonl'
INPUTS=LOCAL/'blind.jsonl'
PRIOR=LOCAL
if not RECORDS.exists():
 RECORDS=BASE/'tmp/ask-again-clariq/records.jsonl'
 INPUTS=PROJECT/'gpu/inputs.jsonl'
 PRIOR=BASE/'research/ask-again-continuation/experiments/results'
read=lambda p:[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def source_digest(p): return hashlib.sha256((p.read_text(encoding='utf-8').replace('\r\n','\n').rstrip('\n')+'\n').encode('utf-8')).hexdigest()
def entropy(p):
 p=np.asarray(p); x=p[p>0]; return float(-(x*np.log(x)).sum())
def weights(s,t,rate=.5):
 w=np.zeros(len(s))
 for group in sorted(set(t)):
  ix=np.flatnonzero(t==group); left=len(ix)*rate
  for v in sorted(set(s[ix]),reverse=True):
   ids=ix[s[ix]==v]; z=min(1,max(0,left/len(ids))); w[ids]=z; left-=z*len(ids)
  assert abs(left)<1e-8
 return w
def score(p,c):
 p=np.asarray(p); c=np.asarray(c); joint=p[:,None]*c; b=joint.max(axis=0).sum()-p.max(); assert b>=-1e-10 and b<=1-p.max()+1e-10
 mi=entropy(joint.sum(axis=0))-sum(p[i]*entropy(c[i]) for i in range(len(p))); assert mi>=-1e-10
 return (0. if b<1e-12 else float(b)),(0. if mi<1e-12 else float(mi))
def auc(y,s):
 a=s[y]; b=s[~y]
 if not len(a) or not len(b): return None
 return float(((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b)))
def auc_fast(y,s):
 n=int(y.sum()); m=len(y)-n
 if not n or not m: return None
 return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m))
def run():
 ap=argparse.ArgumentParser(); ap.add_argument('--baseline-only',action='store_true'); ap.add_argument('--skip-auc',action='store_true'); ap.add_argument('--output',default=str(PROJECT/'audit/results.json')); args=ap.parse_args()
 records=RECORDS; inputs=INPUTS; rows=read(records); safe=read(inputs); assert len(rows)==450 and len({x['id'] for x in rows})==450
 assert [{k:r[k] for k in ('id','request','q1','a1','q2','options')} for r in rows]==safe
 t=np.array([str(r['topic_id']) for r in rows]); topics=sorted(set(t)); assert len(topics)==51 and sum(len(r['options']) for r in rows)==2466
 rng=np.random.default_rng(9421); boot=rng.integers(0,len(topics),(10000,len(topics)))
 def summary(v):
  m=np.array([np.mean(v[t==z]) for z in topics]); q=np.quantile(m[boot].mean(axis=1),[.025,.975]); return {'mean':float(m.mean()),'ci95':q.tolist()}
 out={'input_sha256':digest(records),'sanitized_sha256':digest(inputs),'n':len(rows),'topics':len(topics),'hypotheses':sum(len(r['options']) for r in rows),'arms':{}}
 for model in ('qwen','llama'):
  path=PRIOR/f'{model}.jsonl'; rec=read(path); by={r['id']:r for r in rec}; assert len(by)==len(rows)==len(rec) and set(by)=={r['id'] for r in rows}
  pri=[]; pre=[]; post=[]; ents=[]
  for r in rows:
   x=by[r['id']]; ids=[str(o['id']) for o in r['options']]; assert str(x['topic_id'])==str(r['topic_id']) and len(set(ids))==len(ids) and str(r['facet_id']) in ids
   for stage in ('pre','question_only','post'):
    st=x['stages'][stage]; assert set(st['mean_probs'])==set(ids)
    ds=[]
    for orientation,order in [('forward',ids),('reverse',ids[::-1])]:
     z=st[orientation]; assert z['option_ids']==order and abs(sum(z['probs'])-1)<1e-6 and all(math.isfinite(p) and p>=0 for p in z['probs']); ds.append(dict(zip(order,z['probs'])))
    assert all(abs(st['mean_probs'][k]-(ds[0][k]+ds[1][k])/2)<1e-6 for k in ids)
   st=x['stages']['pre']; vs=[]
   for ori in ('forward','reverse'):
    z=st[ori]; vec=np.array(z['probs'],dtype=np.float64); vec/=vec.sum(); lookup=dict(zip(z['option_ids'],vec)); vs.append(np.array([lookup[i] for i in ids]))
   p=np.mean(vs,axis=0); pri.append(p); ents.append(entropy(p))
   def correct(stage):
    z=x['stages'][stage]['mean_probs']; return float(sorted(z,key=lambda k:(-z[k],k))[0]==str(r['facet_id']))
   pre.append(correct('pre')); post.append(correct('post'))
  pre=np.array(pre); post=np.array(post); d=post-pre; ents=np.array(ents); gates={'entropy':weights(ents,t),'random':np.full(len(t),.5)}
  arm={'archive_sha256':digest(path),'cells':{'repair':int(sum(d>0)),'harm':int(sum(d<0))},'channel_status':'not evaluated'}
  ch=PROJECT/f'gpu/{model}-full-01.jsonl'
  if not args.baseline_only and ch.exists():
   channel=read(ch); indexed={(x['id'],x['option_id'],x['orientation']):x for x in channel}; expected={(r['id'],str(o['id']),z) for r in rows for o in r['options'] for z in ('forward','reverse')}; assert len(channel)==len(indexed) and set(indexed)==expected, 'incomplete or duplicate channel'
   script=PROJECT/'gpu/channel_v2.py'
   for x in channel:
    assert x['meta']['input_sha256']==digest(inputs) and x['meta']['script_sha256']==source_digest(script), 'channel provenance hash mismatch'
   readerpath=PROJECT/f'gpu/{model}-reader-full-01.jsonl'; rr=read(readerpath); rb={x['id']:x for x in rr}; assert len(rb)==len(rr)==len(rows) and set(rb)=={r['id'] for r in rows}
   for x in rr: assert x['meta']['input_sha256']==digest(inputs) and x['meta']['script_sha256']==source_digest(PROJECT/'gpu/reader.py')
   bs=[]; mis=[]; gs=[]; reader_mismatches=0
   for r,p in zip(rows,pri):
    c=[]
    for o in r['options']:
     v=[]
     for ori,order in [('forward',['yes','no','other']),('reverse',['other','no','yes'])]:
      x=indexed[(r['id'],str(o['id']),ori)]; assert x['order']==order and set(x['probabilities'])==set(order); z=np.array([x['probabilities'][k] for k in ('yes','no','other')]); assert np.isfinite(z).all() and (z>=0).all() and abs(z.sum()-1)<1e-5; v.append(z/z.sum())
     c.append(np.mean(v,axis=0))
    b,mi=score(p,c); bs.append(b); mis.append(mi)
    ids=[str(o['id']) for o in r['options']]; reader=rb[r['id']]; decisions=[]
    for answer in ('yes','no'):
     v=[]
     for ori in ('forward','reverse'):
      raw=reader[answer][ori]; assert set(raw)==set(ids); z=np.array([raw[k] for k in ids],dtype=np.float64); assert np.isfinite(z).all() and (z>=0).all() and abs(z.sum()-1)<1e-5; v.append(z/z.sum())
     mean=np.mean(v,axis=0); choice=sorted(range(len(ids)),key=lambda i:(-mean[i],ids[i]))[0]; saved=reader[answer]['mean_probs']; savedchoice=sorted(range(len(ids)),key=lambda i:(-saved[ids[i]],ids[i]))[0]; reader_mismatches+=choice!=savedchoice; decisions.append(choice)
    k=sorted(range(len(ids)),key=lambda i:(-p[i],ids[i]))[0]; joint=p[:,None]*np.asarray(c); g=sum(joint[decisions[col],col]-joint[k,col] for col in (0,1)); g=0. if abs(g)<1e-12 else float(g); assert g<=b+1e-10; gs.append(g)
   gates['B']=weights(np.array(bs),t); gates['MI']=weights(np.array(mis),t); gates['G']=weights(np.array(gs),t); arm.update(channel_status='complete',channel_sha256=digest(ch),B_mean=float(np.mean(bs)),MI_mean=float(np.mean(mis)),reader_argmax_mismatches=reader_mismatches)
  arm['policies']={}
  def auc_interval(label, scores):
   scores=np.asarray(scores); values=[]; missing=0
   for draw in boot:
    ix=np.concatenate([np.flatnonzero(t==topics[j]) for j in draw]); ix=ix[pre[ix]==0] if label=='repair' else ix
    y=(d[ix]>0) if label=='repair' else (pre[ix]==0)
    v=auc_fast(y,scores[ix])
    if v is None: missing+=1
    else: values.append(v)
   return {'estimate':auc_fast((d[pre==0]>0) if label=='repair' else (pre==0),scores[pre==0] if label=='repair' else scores),'ci95':np.quantile(values,[.025,.975]).tolist() if values else None,'undefined_draws':missing}
  for name,w in gates.items():
   matched=np.zeros(len(t))
   for group in topics:
    for c in (0,1):
     ix=(t==group)&(pre==c)
     if ix.any(): matched[ix]=w[ix].mean()
   arm['policies'][name]={'value':summary(pre+w*d),'minus_random':summary((w-.5)*d),'residual':summary((w-matched)*d),'repair_contribution':summary((w-matched)*(d>0)),'harm_contribution':summary(-(w-matched)*(d<0)),'share_errors':float(w[pre==0].mean()),'repair_auc':auc((d>0)[pre==0],np.asarray(ents if name=='entropy' else bs if name=='B' else mis if name=='MI' else gs if name=='G' else w)[pre==0])}
  arm['auc']={}
  for name,scores in ([] if args.skip_auc else [('entropy',ents)]+([('B',np.array(bs)),('MI',np.array(mis)),('G',np.array(gs))] if 'B' in gates else [])):
   arm['auc'][name]={'repair':auc_interval('repair',scores),'error_detection':auc_interval('error',scores)}
  if 'B' in gates:
   arm['B_minus_entropy']=summary((gates['B']-gates['entropy'])*d)
   arm['G_minus_entropy']=summary((gates['G']-gates['entropy'])*d)
   arm['G_minus_B']=summary((gates['G']-gates['B'])*d)
   arm['G_mean']=float(np.mean(gs))
   def residual(w):
    m=np.zeros(len(t))
    for g in topics:
     for c in (0,1):
      ix=(t==g)&(pre==c)
      if ix.any(): m[ix]=w[ix].mean()
    return (w-m)*d
   arm['residual_B_minus_entropy']=summary(residual(gates['B'])-residual(gates['entropy']))
  out['arms'][model]=arm
 Path(args.output).write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8'); print(json.dumps(out,indent=2))
if __name__=='__main__':
 assert abs(score([.5,.5],[[1,0,0],[0,1,0]])[0]-.5)<1e-12
 assert score([.8,.2],[[.5,.5,0],[.4,.6,0]])[0]<1e-12
 assert score([.5,.5],[[.3,.4,.3],[.3,.4,.3]])[0]<1e-12
 assert np.allclose(score([.4,.6],[[.1,.3,.6],[.6,.2,.2]]),score([.4,.6],[[.6,.1,.3],[.2,.6,.2]]))
 assert np.allclose(weights(np.ones(4),np.array(['a']*4)),.5)
 run()
