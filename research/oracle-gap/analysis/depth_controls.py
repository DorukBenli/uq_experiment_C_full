"""Retrospective matched-budget controls. Uses precomputed held-out forecasts."""
import json,sys
from pathlib import Path
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
from allocation import TopicStats,contexts,share,weights
from frontier import frontier
from batch import MODELS,TITLES,dump
from evaluate import read

def fixed(s,t,turns):
    w=weights(s,t.groups,.5/turns)
    p=np.zeros((len(s),3));p[:,turns]=w;p[:,0]=1-w
    return p

def full(g1,g2,t):
    # Adding a common positive constant per unit makes the cap bind without
    # changing order among alternatives spending exactly the allowed amount.
    p=np.zeros((len(g1),3))
    c=1+np.max(np.abs(g1))+np.max(np.abs(g2))
    for ix in t.groups:
        p[ix]=frontier(g1[ix]+c,g2[ix]+2*c)
        assert np.isclose((p[ix,1]+2*p[ix,2]).mean(),.5,atol=1e-10)
    return p

def detail(rows,main,alloc):
    by={r['id']:r for r in rows}
    matched=[by[i] for i in alloc.id]
    df=main.set_index('id').loc[alloc.id]
    assert len(matched)==449 and all(r['a3'] and r['q3'] for r in matched)
    np.testing.assert_array_equal(df.D_U,alloc.D_U);np.testing.assert_array_equal(df.T_U,alloc.T_U)
    t=TopicStats(alloc.topic_id.to_numpy());hist=contexts(matched)
    ans=alloc[['D_U','T_U','third']].to_numpy(float)
    probs={k:alloc[[k+'_p'+str(j) for j in range(3)]].to_numpy() for k in ('forecast_one','forecast_two','oracle_history_two')}
    g1,g2=[share(alloc[k].to_numpy(float),hist) for k in ('forecast_gain1','forecast_gain2')]
    probs['exact_joint_one']=fixed(g1,t,1)
    probs['exact_joint_two']=full(g1,g2,t)
    rule_names=[]
    for key in ['H','error','ensemble_H']:
        s=share(df[key].to_numpy(float),hist)
        for j in range(5):
            name=key+'_'+str(j)
            probs[name]=fixed(s,t,1 if j==0 else 2) if j in [0,4] else full(s,s*(1+j/4),t)
            rule_names.append(name)
    # Each possible allocation uses only that topic's proposed questions and forecasts.
    def accuracy(p):return (p*ans).sum(1)
    training=t.mat@np.column_stack([accuracy(probs[k]) for k in rule_names])
    nested=np.empty_like(probs['H_0']);choice={}
    for i,ix in enumerate(t.groups):
        # Hold out all labels of this topic when choosing the rule.
        k=rule_names[int(np.argmax(np.delete(training,i,axis=0).mean(0)))]
        nested[ix]=probs[k][ix];choice[str(alloc.topic_id.iloc[ix[0]])]=k
    probs['heldout_rule']=nested
    a={k:accuracy(p) for k,p in probs.items()}
    final={}
    for k,p in probs.items():
        cost=p[:,1]+2*p[:,2]
        assert max(t.mat@cost)<.5+1e-9
        assert np.allclose(p,share(p,hist)) and np.allclose(p.sum(1),1.)
        assert np.all((t.mat@(a['oracle_history_two']-a[k]))>=-1e-8)
        item=dict(accuracy=t.ci(a[k]),spend=t.avg(cost),two_turn_share=t.avg(p[:,2]))
        for other in ['H_0','H_4','error_4','heldout_rule','forecast_two','exact_joint_one','exact_joint_two','oracle_history_two']:
            item['minus_'+other]=t.ci(a[k]-a[other])
        final[k]=item
    return dict(policies=final,chosen_by_topic=choice)

@threadpool_limits.wrap(limits=1)
def main(records,path,out):
    rows=read(records);result={};table={}
    keys=['H_0','H_4','error_4','H_2','heldout_rule','exact_joint_one','exact_joint_two','forecast_two','oracle_history_two']
    for model in MODELS:
        df=pd.read_csv(path/'main'/(model+'.csv'),dtype={'id':str,'topic_id':str},float_precision='round_trip')
        alloc=pd.read_csv(path/'turns'/(model+'-allocations.csv'),dtype={'id':str,'topic_id':str},float_precision='round_trip')
        result[model]=detail(rows,df,alloc)
        table[TITLES[model]]=[result[model]['policies'][k]['accuracy'][0] for k in keys]
    frame=pd.DataFrame.from_dict(table,orient='index',columns=['Entropy ×1','Entropy ×2','Error ×2','Discount ½','Topic holdout','Joint ×1','Joint ≤2 exact','Joint ≤2 cap','Shared oracle'])
    dump(out,result)
    frame.to_csv(out.with_suffix('.csv'),mode='x')
    print(frame.round(2).to_string())

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
