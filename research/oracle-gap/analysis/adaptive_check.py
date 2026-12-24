"""Retrospective two-stage entropy routing, exact enumeration of first-stage ties."""
import itertools,json,math,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from allocation import TopicStats,contexts,share
from depth_controls import full,fixed
from core import _two,action,H
from batch import MODELS

import sys
ROOT=Path(__file__).resolve().parents[1]

def probs(h,post):
    n=len(h);k=min(n//2,max(math.ceil(n/4),math.floor(n/3+.5)))
    if not 0<=n/2-k<=k:raise ValueError('infeasible k')
    cut=np.sort(h)[-k];higher=np.flatnonzero(h>cut);tied=np.flatnonzero(h==cut);need=k-len(higher)
    subsets=math.comb(len(tied),need);adaptive=np.zeros((n,3));static=np.zeros((n,3));left=n/2-k
    for selected_tie in itertools.combinations(tied,need):
        chosen=np.concatenate((higher,np.asarray(selected_tie,dtype=int)))
        assert len(chosen)==k
        for out,values in ((adaptive,post[chosen]),(static,h[chosen])):
            w=np.zeros(k)
            if left>0:
                threshold=np.sort(values)[-int(math.ceil(left))];above=values>threshold;eq=values==threshold
                w=above+eq*((left-above.sum())/eq.sum())
            out[:,0]+=1/subsets;out[chosen,0]-=1/subsets
            out[chosen,1]+=(1-w)/subsets;out[chosen,2]+=w/subsets
    for p in (adaptive,static):
        np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-12)
        np.testing.assert_allclose((p[:,1]+p[:,2]).sum(),k,atol=1e-10)
        np.testing.assert_allclose((p[:,1]+2*p[:,2]).sum(),n/2,atol=1e-10)
    return adaptive,static,k,subsets

def main(raw_dir,RECORDS,study):
    OUT=study/'turns/adaptive.json'
    if OUT.exists():raise FileExistsError(OUT)
    rows=[json.loads(x) for x in RECORDS.read_text(encoding='utf8').splitlines()];ref={r['id']:r for r in rows}
    output={'definition':'Select k by original H; within selected rank T_U entropy for adaptive or original H for static. Exact uniform enumeration of initial cutoff ties, fractional revisit ties. Topic budget exactly 0.5.', 'models':{},'inputs_sha256':{str(RECORDS):hashlib.sha256(RECORDS.read_bytes()).hexdigest()}}
    for model in MODELS:
        allocfile=study/'turns'/(model+'-allocations.csv');mainfile=study/'main'/(model+'.csv');raw=list(raw_dir.glob(model+'-full-*/outputs/results.jsonl'))
        if len(raw)!=1:raise ValueError('ambiguous raw file')
        for f in (allocfile,mainfile,raw[0]):output['inputs_sha256'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
        a=pd.read_csv(allocfile,dtype={'id':str,'topic_id':str},float_precision='round_trip');main=pd.read_csv(mainfile,dtype={'id':str,'topic_id':str},float_precision='round_trip').set_index('id').loc[a.id]
        records={x['id']:x for x in (json.loads(s) for s in raw[0].read_text(encoding='utf8').splitlines())}
        if len(a)!=449 or len(set(a.id))!=449:raise ValueError('case count')
        ent=[]
        for j,id in enumerate(a.id):
            row=ref[id];result=records[id];ids=[o['id'] for o in row['options']]
            if result['option_ids']!=ids:raise ValueError('option mismatch')
            f,r=_two(result['arms']['T_U'],len(ids),id+' T_U');p=(f+r)/2
            if int(ids[action(p,ids)]==row['facet_id'])!=int(a.T_U.iloc[j]):raise ValueError('T outcome mismatch')
            ent.append(H(p))
        ent=np.asarray(ent);h=main.H.to_numpy(float);t=TopicStats(a.topic_id.to_numpy());hist=contexts([ref[id] for id in a.id]);adaptive=np.zeros((len(a),3));static=np.zeros_like(adaptive);ks=[];ties=[]
        for g in t.groups:
            x,y,k,n=probs(h[g],ent[g]);adaptive[g]=x;static[g]=y;ks.append(k);ties.append(n)
        g1,g2=[share(a[k].to_numpy(float),hist) for k in ('forecast_gain1','forecast_gain2')]
        joint=full(g1,g2,t);forecast=a[['forecast_two_p0','forecast_two_p1','forecast_two_p2']].to_numpy(float)
        options={'adaptive_entropy':adaptive,'static_matched_entropy':static,'H_one':fixed(share(h,hist),t,1),'H_two':fixed(share(h,hist),t,2),'exact_joint_two':joint,'forecast_two':forecast}
        ans=a[['D_U','T_U','third']].to_numpy(float);acc={name:(p*ans).sum(1) for name,p in options.items()}
        result={'states':len(a),'topics':len(t.groups),'k_per_topic':ks,'tie_enumeration_per_topic':ties,'policies':{},'comparisons':{}}
        for name,p in options.items():
            cost=p[:,1]+2*p[:,2]
            if max(t.mat@cost)>.5+1e-9:raise AssertionError('budget exceeded')
            if name!='forecast_two' and not np.allclose(t.mat@cost,.5):raise AssertionError('exact cost failed')
            result['policies'][name]={'accuracy_pp':t.ci(acc[name]),'spend':t.avg(cost),'spend_by_topic_minmax':[float(min(t.mat@cost)),float(max(t.mat@cost))],'twice_share':t.avg(p[:,2])}
        for x,y in [('adaptive_entropy','static_matched_entropy'),('adaptive_entropy','exact_joint_two'),('adaptive_entropy','forecast_two'),('adaptive_entropy','H_one'),('adaptive_entropy','H_two')]:result['comparisons'][x+'_minus_'+y]=t.ci(acc[x]-acc[y])
        # Sensitivity: initial H is shared within identical visible histories.
        shared_h=share(h,hist); shared_a=np.zeros_like(adaptive); shared_s=np.zeros_like(static)
        for group in t.groups:
            shared_a[group],shared_s[group],_,_=probs(shared_h[group],ent[group])
        for group in hist:
            np.testing.assert_allclose((shared_a[:,1]+shared_a[:,2])[group],(shared_a[:,1]+shared_a[:,2])[group[0]],atol=1e-12)
        aa=(shared_a*ans).sum(1);ss=(shared_s*ans).sum(1)
        result['history_shared_initial']={'adaptive_accuracy_pp':t.ci(aa),'static_accuracy_pp':t.ci(ss),
            'adaptive_minus_static':t.ci(aa-ss),'adaptive_minus_exact_joint_two':t.ci(aa-acc['exact_joint_two']),
            'adaptive_minus_forecast_two':t.ci(aa-acc['forecast_two']),
            'spend':t.avg(shared_a[:,1]+2*shared_a[:,2])}
        output['models'][model]=result
    with OUT.open('x',encoding='utf8') as f:json.dump(output,f,indent=2,allow_nan=False)
    print(json.dumps({k:v['comparisons'] for k,v in output['models'].items()},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main(*map(Path,sys.argv[1:]))
