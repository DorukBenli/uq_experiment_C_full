import json, zipfile, hashlib, math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]; B=P/'reply-value'; A=P/'intent-consensus'; Z=A/'experiments/evidence.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
records_bytes=(B/'local-data/records.jsonl').read_bytes(); records=[json.loads(s) for s in records_bytes.splitlines()]
assert sha(records_bytes)=='7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'
choices_bytes=(A/'gpu/choices.json').read_bytes(); selectors=json.loads(choices_bytes)
scriptsha=sha((A/'gpu/evidence.py').read_bytes())
pins={'qwen':('Qwen/Qwen2.5-7B-Instruct','a09a35458c702b33eeacc393d103063234e8bc28','08c429c5a01b94f141f1ef6898ca781cb13f0c792a2842edb90a9860be5c8c6d'), 'llama':('unsloth/Meta-Llama-3.1-8B-Instruct','a2856192dd7c25b842431f39c179a6c2c2f627d1','0512f01b1e1a80676fb446e9c31d0170e7f60a1328ec87a59cbb490a4adadf77')}
def alloc(s, groups, rate=.5):
 w=np.zeros(len(s))
 for g in groups:
  quota=len(g)*rate; c=sorted(s[g],reverse=True)[math.ceil(quota)-1]; greater=s[g]>c; equal=s[g]==c
  w[g]=greater+equal*((quota-greater.sum())/equal.sum()); assert abs(w[g].sum()-quota)<1e-9
 return w
assert np.allclose(alloc(np.ones(5),[np.arange(5)]),.5)
assert np.allclose(alloc(np.array([2.,2.,2.,1.,0.]),[np.arange(5)])[:3],5/6)
def prompt(row,turn,k,rev):
 conversation='User: '+row['request']
 for i in range(1,turn): conversation+='\nAssistant: '+row[f'q{i}']+'\nUser: '+row[f'a{i}']
 goals=[v['text'] for v in row['options']]; menu='\n'.join('- '+g for g in (goals[::-1] if rev else goals))
 actions='A. Insufficient\nB. Sufficient' if rev else 'A. Sufficient\nB. Insufficient'
 return ('Decide whether the user has given enough evidence to distinguish the proposed goal from all the other possible goals. The proposal is a hypothesis and may be wrong. An assistant question alone is not evidence of what the user wants. Use Sufficient only if the user’s words, including replies in context, identify the proposed goal over the alternatives. Use Insufficient if the user favors another goal, or if multiple goals are still plausible. Reply with the letter of your judgment only.\n\n'+conversation+'\n\nPossible goals:\n'+menu+'\n\nProposed goal: '+goals[k]+'\n\n'+actions+'\n\nJudgment:')
def readzip(z,n): return [json.loads(x) for x in z.read(n).splitlines()]
with zipfile.ZipFile(B/'experiments/prior-scores.zip') as z:
 old={}
 for m in pins:
  raw=z.read(m+'.jsonl'); assert sha(raw)==pins[m][2]; old[m]=[json.loads(x) for x in raw.splitlines()]
with zipfile.ZipFile(B/'experiments/reply_third.zip') as z: third={m:{x['id']:x for x in readzip(z,m+'-third-full-01.jsonl')} for m in pins}
output={}
with zipfile.ZipFile(Z) as z:
 for model in pins:
  for typ in ('pilot','full'):
   stem=f'{model}-{typ}-01'; data=readzip(z,stem+'.jsonl'); lines=z.read(stem+'.log').decode('utf8').splitlines()
   meta=next(json.loads(line) for line in lines if line.startswith('{') and 'checkpoint' in line)
   assert meta['model']==pins[model][0] and meta['checkpoint']==pins[model][1] and meta['records']==sha(records_bytes) and meta['choices']==sha(choices_bytes) and meta['script']==scriptsha and meta['pilot']==(typ=='pilot')
   assert meta['dtype']=='torch.bfloat16' and len(meta['ids'])==2 and all(meta['ids']) and not set(meta['ids'][0])&set(meta['ids'][1])
   assert len(data)==(12 if typ=='pilot' else 1798)
   pos=0
   for turn in (2,3):
    eligible=[(r,o) for r,o in zip(records,old[model]) if turn==2 or (r['q3'].strip() and r['a3'].strip())]
    assert len(eligible)==(450 if turn==2 else 449); sel=selectors[model+str(turn)]; assert len(sel)==len(eligible)
    eligible=eligible[:3] if typ=='pilot' else eligible
    d=[]; d0=[]; d1=[]; h=[]; ask=[]; pre=[]; post=[]; topics=[]; masses=[]; same=[]
    for j,(r,o) in enumerate(eligible):
     assert r['id']==o['id'] and r['topic_id']==o['topic_id']; ids=[v['id'] for v in r['options']]
     probs=o['stages']['pre' if turn==2 else 'post']['mean_probs']; assert list(probs)==ids
     best=min(probs,key=lambda v:(-probs[v],v)); k=ids.index(best); assert int(sel[j])==k
     p=np.array([probs[i] for i in ids]); p=p/p.sum(); h.append(float(-sum(x*np.log(x) for x in p if x>0))); ask.append(o['ask']['mean_ask_probability']); pre.append(int(best==r['facet_id']))
     end=o['stages']['post']['mean_probs'] if turn==2 else third[model][r['id']]['post']['mean_probs']; post.append(int(min(end,key=lambda v:(-end[v],v))==r['facet_id'])); topics.append(r['topic_id'])
     odds=[]
     for rev in (False,True):
      row=data[pos]; pos+=1; expected=prompt(r,turn,k,rev)
      assert row['id']==r['id'] and row['turn']==turn and row['reverse']==rev and row['choice']==k and row['i']==(0 if rev else 1)
      assert row['prompt_hash']==sha(expected.encode()); assert len(row['ab'])==2 and all(math.isfinite(v) for v in row['ab']) and math.isfinite(row['logmass']) and row['logmass']<=1e-5
      # Verify upcoming fields cannot affect independently reconstructed bytes.
      decoy=dict(r,facet_id='AUDIT_SENTINEL',q3='AUDIT_SENTINEL',a3='AUDIT_SENTINEL')
      if turn==2: decoy.update(q2='AUDIT_SENTINEL',a2='AUDIT_SENTINEL')
      assert prompt(decoy,turn,k,rev)==expected
      idx=row['i']; odds.append(row['ab'][idx]-row['ab'][1-idx]); masses.append(math.exp(row['logmass']))
     d0.append(odds[0]); d1.append(odds[1]); d.append(sum(odds)/2); same.append((odds[0]>0)==(odds[1]>0))
    if typ=='pilot': continue
    topics=np.array(topics); pre=np.array(pre); delta=np.array(post)-pre; groups=[np.flatnonzero(topics==x) for x in sorted(set(topics))]; assert len(groups)==51
    rng=np.random.default_rng(9421); draw=rng.integers(0,len(groups),(10000,len(groups)))
    def summ(x):
     v=np.array([x[g].mean() for g in groups]); return {'mean':float(v.mean()),'ci95':np.quantile(v[draw].mean(axis=1),[.025,.975]).tolist()}
    ds=np.array(d); hs=np.array(h); wh=alloc(hs,groups); wd=alloc(ds,groups)
    results={'n':len(eligible),'score_vs_entropy':summ((wd-wh)*delta),'score_vs_random':summ((wd-.5)*delta),'score_value':summ(pre+wd*delta),'entropy_value':summ(pre+wh*delta),'orientation_binary_disagreement':int(len(same)-sum(same)),'orientation_pearson':float(np.corrcoef(d0,d1)[0,1]),'action_mass_min':float(min(masses)),'action_mass_median':float(np.median(masses)),'changed_allocations':int(np.sum(abs(wd-wh)>1e-10)),'orientations':{},'budgets':{}}
    for name,vals in [('forward',d0),('reverse',d1)]:
     w=alloc(np.array(vals),groups); results['orientations'][name]={'vs_entropy':summ((w-wh)*delta),'vs_average':summ((w-wd)*delta)}
    if turn==2: results['vs_ask']=summ((wd-alloc(np.array(ask),groups))*delta)
    for rate in (.25,.75): results['budgets'][str(rate)]=summ((alloc(ds,groups,rate)-alloc(hs,groups,rate))*delta)
    output[f'{model}_turn{turn}']=results
   assert pos==len(data)
# Compare independent calculations to the execution worker's published summaries.
worker=json.loads((A/'experiments/results/evidence.json').read_text(encoding='utf8'))['arms']
for name,v in output.items():
    w=worker[name]
    for ours,theirs in ((v['score_vs_entropy'],w['comparisons']['D']['vs_H']),
                        (v['score_value'],w['comparisons']['D']['accuracy']),
                        (v['orientations']['forward']['vs_entropy'],w['comparisons']['forward']['vs_H']),
                        (v['orientations']['reverse']['vs_entropy'],w['comparisons']['reverse']['vs_H'])):
        assert abs(ours['mean']-theirs['mean'])<1e-12 and np.allclose(ours['ci95'],theirs['ci95'],atol=1e-12,rtol=0)
    assert v['orientation_binary_disagreement']==w['label_flips']
(A/'audit/d_results.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
print(json.dumps(output,indent=2))
