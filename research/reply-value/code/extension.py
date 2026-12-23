"""Frozen next-turn stress test and retrospective second-turn decomposition."""
import ast
import csv
import hashlib
import sys
import string
from pathlib import Path
import numpy as np
from cohort import GPU, RECORDS, OUT, ARCHIVE, ORIGINAL, load, load_data, dump, digest, top
from analyze import Replay
from scores import unit, allocation, decision
from spherical import gains, entropy_tiebreak


def third(model):
    path=GPU/'third.py'
    tree=ast.parse(path.read_text(encoding='utf8'))
    tree.body=[n for n in tree.body if isinstance(n,ast.Assign) or getattr(n,'name',None) in
               ('redacted','history','channel_prompt','post_prompt')]
    ns={'string':string}
    exec(compile(tree,str(path),'exec'),ns)
    score_sha=hashlib.sha256(path.read_text(encoding='utf8').encode()).hexdigest()
    sha=digest(RECORDS)
    assert digest(ORIGINAL/f'{model}.jsonl')==ARCHIVE[model]
    pre={x['id']:x for x in load(ORIGINAL/f'{model}.jsonl')}
    rows=[x for x in load(RECORDS) if x['q3'].strip() and x['a3'].strip()]
    runs=load(GPU/f'{model}-third-full-01.jsonl')
    assert len(runs)==len(rows)==449 and sum(len(x['options']) for x in rows)==2460
    for x,y in zip(rows,runs):
        assert x['id']==y['id']
        a=y['meta']
        assert (a['model'],a['revision'])==ns['MODELS'][model]
        assert a['input_sha256']==sha==pre[x['id']]['meta']['input_sha256'] and a['script_sha256']==score_sha
        ids=[o['id'] for o in x['options']]
        channel=np.asarray(y['channel'])
        assert channel.shape==(len(ids),2,3) and np.allclose(channel.sum(axis=2),1,atol=1.e-6)
        ctx=ns['redacted'](x)
        h=hashlib.sha256()
        for o in x['options']:
            for flip in (False,True):
                prompt,_=ns['channel_prompt'](ctx,o['text'],flip)
                h.update(prompt.encode()+b'\0')
        for flip in (False,True):
            prompt,_=ns['post_prompt'](ctx,x['a3'],x['options'],flip)
            h.update(prompt.encode()+b'\0')
        assert h.hexdigest()==y['prompts_sha256']
        old=pre[x['id']]['stages']['post']['mean_probs']
        post=y['post']
        assert ids==list(old)==list(post['mean_probs'])==list(post['forward'])==list(post['reverse'])[::-1]
        assert all(min(d.values())>=0 and abs(sum(d.values())-1)<1.e-6 for d in post.values())
        assert all(abs((post['forward'][i]+post['reverse'][i])/2-post['mean_probs'][i])<1.e-12 for i in ids)
        yield x,old,post['mean_probs'],channel


def second(model):
    blind,rows,prior=load_data(model)
    for b,x,a in zip(blind,rows,prior):
        yield x,b['prior']['mean_probs'],a['stages']['post']['mean_probs'],b['channel']


def get_scores(p,cs):
    p=unit(p)
    cs=unit(cs)
    c=cs.mean(axis=1)
    main=decision(p,c)
    exact,s=gains(p,c)
    assert abs(main['B']-exact)<2.e-12
    return dict(B=main['B'],Bstar=exact,S2=s,entropy=main['entropy'],MI=main['MI'],U=main['U'],
                S2_reverse=-s,S2_forward_menu=gains(p,cs[:,0])[1],S2_reverse_menu=gains(p,cs[:,1])[1],
                S2_floor=s if s>=1e-12 else 0.)


def run(model,turn):
    inp=list((second if turn==2 else third)(model))
    z=[get_scores(list(a.values()),c) for x,a,b,c in inp]
    scores={k:np.array([row[k] for row in z]) for k in z[0]}
    scores['B_then_H']=entropy_tiebreak(scores['B'],scores['entropy'])
    t=np.array([x['topic_id'] for x,a,b,c in inp])
    pre=np.array([float(top(a)==x['facet_id']) for x,a,b,c in inp])
    post=np.array([float(top(b)==x['facet_id']) for x,a,b,c in inp])
    r=Replay(t,pre,post)
    assert r.n==51
    d=r.d
    weights={k:allocation(v,r.groups) for k,v in scores.items()}
    w=weights['B']
    z=scores['B']==0
    assert np.allclose(w[~z],weights['B_then_H'][~z])
    assert np.allclose(r.M@weights['B_then_H'],.5)
    assert np.allclose((weights['entropy']-w)*d,
                       (weights['entropy']-weights['B_then_H'])*d+(weights['B_then_H']-w)*d)
    out=dict(turn=turn,model=model,n=len(t),topics=r.n,pre=r.summary(pre),post=r.summary(post),
             random=r.summary(pre+.5*d),errors=int((pre==0).sum()),repairs=int((d>0).sum()),
             harms=int((d<0).sum()),zero_B=int(z.sum()),zero_Bstar=int((scores['Bstar']==0).sum()),
             zero_B_chosen=w[z].sum(),zero_B_repairs=int((z&(d>0)).sum()),zero_B_harms=int((z&(d<0)).sum()),
             topics_zero_cutoff=int(sum(w[ix][z[ix]].sum()>0 for ix in r.groups)),
             cases_changed_H_vs_BH=int((weights['entropy']!=weights['B_then_H']).sum()),
             nonzero_B_chosen_H=weights['entropy'][~z].sum(),nonzero_B_chosen_B=w[~z].sum(),
             strict_S2=int((scores['S2']>0).sum()),tiny_S2=int(((scores['S2']>0)&(scores['S2']<1e-12)).sum()),
             policies={},contrasts={})
    for name,s in scores.items():
        v=weights[name]
        matched=r.matched(v)
        out['policies'][name]=dict(value=r.summary(pre+v*d),vs_random=r.summary((v-.5)*d),
               vs_entropy=r.summary((v-weights['entropy'])*d),vs_B=r.summary((v-w)*d),
               repair_auc=r.auc(s,pre==0,d>0)[0],error_auc=r.auc(s,pre>=0,pre==0)[0],
               share_errors=v[pre==0].mean(),residual=r.summary((v-matched)*d),
               residual_repair=r.summary((v-matched)*(d>0)),residual_harm=r.summary(-(v-matched)*(d<0)),
               captured_repairs=v[d>0].sum(),captured_harms=v[d<0].sum(),
               budget={str(b):r.summary(pre+allocation(s,r.groups,b)*d) for b in (.25,.75)})
    for a,b in [('entropy','B'),('entropy','B_then_H'),('B_then_H','B'),('S2','B'),('S2','entropy'),
                ('S2','B_then_H'),('S2','MI'),('S2','U'),('S2','S2_floor'),('Bstar','B')]:
        diff=weights[a]-weights[b]
        out['contrasts'][a+'-'+b]=dict(delta=r.summary(diff*d),repair=r.summary(diff*(d>0)),
                harm=r.summary(-diff*(d<0)),zero=r.summary(diff*d*z),positive=r.summary(diff*d*(~z)),
                matched_contrast=r.summary((diff-r.matched(diff))*d),
                affected=int((np.abs(diff)>1.e-10).sum()),affected_flips=int(((np.abs(diff)>1.e-10)&(d!=0)).sum()),
                budgets={str(k):r.summary((allocation(scores[a],r.groups,k)-allocation(scores[b],r.groups,k))*d)
                         for k in (.25,.75)})
    if turn==2:
        prev=load_csv(OUT/f'{model}-cases.csv')
        for name in ['entropy','B','U','MI']:
            assert np.allclose(weights[name],[float(x['w_'+name]) for x in prev])
    stem=OUT/f'{model}-turn{turn}'
    dump(stem.with_suffix('.json'),out)
    with stem.with_suffix('.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['id','topic','pre','post',*scores,*['w_'+s for s in scores]])
        for i,(x,*_) in enumerate(inp):
            writer.writerow([x['id'],t[i],pre[i],post[i],*[s[i] for s in scores.values()],*[s[i] for s in weights.values()]])
    print(model,turn,{k:v for k,v in out.items() if not isinstance(v,dict)})
    for name,rec in out['policies'].items():
        print('%16s'%name,*[round(100*rec[k]['mean'],3) for k in ('value','vs_B','vs_entropy','residual','repair_auc')])
    for k in ('S2-B','S2-entropy','entropy-B_then_H','B_then_H-B','S2-S2_floor'):
        print(k,out['contrasts'][k]['delta'])


def load_csv(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    for turn in map(int,sys.argv[1:] or (2,3)):
        for name in ('qwen','llama'):
            run(name,turn)
