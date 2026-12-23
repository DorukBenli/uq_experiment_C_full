import json, argparse
from pathlib import Path
import numpy as np
from check import PROJECT, PRIOR, RECORDS, read, digest, source_digest, entropy, weights

def gains(p,c):
 p=np.asarray(p,dtype=np.float64); c=np.asarray(c,dtype=np.float64); j=p[:,None]*c; k=int(np.argmax(p)); bstar=sum(max(j[:,r]-j[k,r]) for r in range(c.shape[1])); norm=np.linalg.norm(p); total=0.
 for r in range(c.shape[1]):
  x=j[:,r]; numer=sum((p[i]*p[h]*(c[h,r]-c[i,r]))**2 for i in range(len(p)) for h in range(i+1,len(p))); denom=norm*(norm*np.linalg.norm(x)+np.dot(p,x))
  if denom: total+=numer/denom
 assert bstar>=0 and total>=0 and abs(total-(sum(np.linalg.norm(j[:,r]) for r in range(c.shape[1]))-norm))<1e-12
 return bstar,total

def run():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',default=str(PROJECT/'audit/third-results.json')); a=ap.parse_args()
 records=RECORDS; allrows=read(records); result={}
 for model in ('qwen','llama'):
  archive={r['id']:r for r in read(PRIOR/f'{model}.jsonl')}
  for turn in (2,3):
   path=PROJECT/f'gpu/{model}-full-01.jsonl' if turn==2 else PROJECT/f'gpu/{model}-third-full-01.jsonl'
   if not path.exists(): result[f'{model}_turn{turn}']={'status':'missing'}; continue
   rows=allrows if turn==2 else [r for r in allrows if r.get('q3','').strip() and r.get('a3','').strip()]
   data=read(path)
   if turn==2:
    indexed={(x['id'],x['option_id'],x['orientation']):x for x in data}; expected={(r['id'],str(o['id']),ori) for r in rows for o in r['options'] for ori in ('forward','reverse')}; assert len(indexed)==len(data) and set(indexed)==expected
   else:
    indexed={x['id']:x for x in data}; assert len(indexed)==len(data)==449 and set(indexed)=={r['id'] for r in rows} and sum(len(r['options']) for r in rows)==2460
    for x in data: assert x['meta']['input_sha256']==digest(records) and x['meta']['script_sha256']==source_digest(PROJECT/'gpu/third.py')
   topics=np.array([str(r['topic_id']) for r in rows]); groups=sorted(set(topics)); assert len(groups)==51
   B=[]; H=[]; S=[]; BS=[]; delta=[]
   for r in rows:
    ids=[str(o['id']) for o in r['options']]; stage=archive[r['id']]['stages']['pre' if turn==2 else 'post']; vectors=[]
    for ori in ('forward','reverse'):
     z=stage[ori]; vec=np.array(z['probs']); vec/=vec.sum(); d=dict(zip(z['option_ids'],vec)); vectors.append([d[i] for i in ids])
    p=np.mean(vectors,axis=0); H.append(entropy(p)); channel=[]
    for n,o in enumerate(r['options']):
     vs=[]
     for ix,ori in enumerate(('forward','reverse')):
      if turn==2:
       z=indexed[(r['id'],str(o['id']),ori)]; assert z['order']==(['yes','no','other'] if ix==0 else ['other','no','yes']); vec=np.array([z['probabilities'][k] for k in ('yes','no','other')])
      else: vec=np.array(indexed[r['id']]['channel'][n][ix],dtype=float)
      assert np.isfinite(vec).all() and (vec>=0).all() and abs(sum(vec)-1)<1e-5; vs.append(vec/vec.sum())
     channel.append(np.mean(vs,axis=0))
    b,s=gains(p,channel); BS.append(b); B.append(0. if b<1e-12 else b); S.append(s)
    before=ids[sorted(range(len(ids)),key=lambda i:(-p[i],ids[i]))[0]]==str(r['facet_id'])
    if turn==2: post=archive[r['id']]['stages']['post']['mean_probs']
    else:
     z=indexed[r['id']]['post']; vv=[]
     for ori in ('forward','reverse'):
      v=z[ori]; assert set(v)==set(ids); vec=np.array([v[i] for i in ids]); assert np.isfinite(vec).all() and (vec>=0).all() and abs(sum(vec)-1)<1e-5; vv.append(vec/vec.sum())
     mean=np.mean(vv,axis=0); post=dict(zip(ids,mean))
    after=sorted(ids,key=lambda i:(-post[i],i))[0]==str(r['facet_id']); delta.append(int(after)-int(before))
   B,H,S,BS,delta=map(np.array,(B,H,S,BS,delta)); keys=[(b,h if b==0 else 0.) for b,h in zip(B,H)]; ranks={x:i for i,x in enumerate(sorted(set(keys)))}; bh=np.array([ranks[x] for x in keys]); gates={k:weights(v,topics) for k,v in [('B',B),('H',H),('B_to_H',bh),('S2',S),('Bstar',BS)]}; gates['random']=np.full(len(rows),.5)
   rng=np.random.default_rng(9421); boot=rng.integers(0,len(groups),(10000,len(groups)))
   def summary(v):
    m=np.array([np.mean(v[topics==g]) for g in groups]); return {'mean':float(m.mean()),'ci95':np.quantile(m[boot].mean(axis=1),[.025,.975]).tolist()}
   contrasts={f'{a}_minus_{b}':summary((gates[a]-gates[b])*delta) for a,b in [('S2','B'),('S2','H'),('S2','B_to_H'),('S2','random'),('B_to_H','B'),('H','B_to_H'),('H','B')]}
   result[f'{model}_turn{turn}']={'status':'complete','rows':len(rows),'sha256':digest(path),'zero_B':int(sum(B==0)),'exact_zero_Bstar':int(sum(BS==0)),'zero_S2':int(sum(S==0)),'repairs':int(sum(delta>0)),'harms':int(sum(delta<0)),'contrasts':contrasts}
 Path(a.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__':
 assert gains([.9,.1],[[.6,.4],[.6,.4]])==(0.,0.)
 assert gains([.9,.1],[[.6,.4],[.4,.6]])[1]>0
 assert np.allclose(gains([.5,.5],[[1,0,0],[0,1,0]]),[.5,1-2**-.5])
 assert gains([1,0],[[1,0,0],[0,1,0]])==(0.,0.)
 assert np.allclose(gains([.3,.7],[[.1,.2,.7],[.7,.2,.1]]),gains([.3,.7],[[.7,.1,.2],[.1,.7,.2]]))
 run()
