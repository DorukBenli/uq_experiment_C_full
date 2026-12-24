"""Fixed-allocation audit of question and reply endpoints. File creation is exclusive."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from batch import MODELS,TITLES,locate,dump
from evaluate import read,action_score
from core import action
from allocation import contexts,share,TopicStats
from depth_controls import fixed,full
from frontier import _probabilities

def decode(r,item):
    ids=[o['id'] for o in r['options']]
    assert ids==item['option_ids']
    a=item['arms']['T3']
    p=np.array([a['f'],a['r']],float)
    assert p.shape==(2,len(ids)) and np.min(p)>=0 and np.max(abs(p.sum(1)-1))<1e-5
    v=(p/p.sum(1,keepdims=True)).mean(0)
    pred=ids[action(v,ids)]
    return float(pred==r['facet_id']),pred,v

def analyze(raw,paths,records,study,m):
    rows=[r for r in read(records) if r['q3'] and r['a3']]
    x=pd.read_csv(study/'turns'/(m+'-allocations.csv'),dtype={'id':str,'topic_id':str},float_precision='round_trip')
    assert [r['id'] for r in rows]==list(x.id)
    data={}
    for arm,folder,pat in [('base',raw,'-full-'),('third',raw,'-third-'),('paths',paths,'-paths-')]:
        output=locate(folder,m+pat+'*/outputs')
        config=json.loads((output/'config.json').read_text(encoding='utf8'))
        agreement={k:config[k] for k in ['model','model_path','dtype','letter_token_ids','chat_template','enable_thinking']}
        if arm=='base':ref=agreement
        else:assert agreement==ref
        values=read(output/'results.jsonl')
        data[arm]={u['id']:u for u in values}
        assert len(data[arm])==len(values)==dict(base=450,third=449,paths=958)[arm]
    alt=[]; control=[]; diff=[]; y=[]
    for row in rows:
        i=row['id']
        old=decode(row,data['third'][i])
        def get(k):return decode(row,data['paths'][k+'|'+i])
        rep=get('repeat');q=get('question')
        paired='alternate|'+i in data['paths']
        if paired:alt.append(i)
        a=get('alternate') if paired else old
        aq=get('alternateQ') if paired else q
        control.append(rep[1]!=old[1]);diff.append(max(abs(rep[2]-old[2])))
        y.append([old[0],rep[0],q[0],a[0],aq[0],float(paired)])
    assert len(alt)==30
    z,rep,q3,other,altq,pair=np.array(y).T
    np.testing.assert_array_equal(z,x.third)
    d=x.D_U.to_numpy(float);t=x.T_U.to_numpy(float)
    original=[data['base'][i] for i in x.id]
    q2=action_score(rows,original,['Q'])
    np.testing.assert_array_equal(t,action_score(rows,original,['T_U']))
    np.testing.assert_array_equal(d,action_score(rows,original,['D_U']))
    s=TopicStats(x.topic_id);hist=contexts(rows);ci=s.ci
    assert len(set(x.topic_id[pair>0]))==16
    def transitions(a,b,w):
        plus=(b>a).astype(float);minus=(b<a).astype(float)
        return dict(fixes=int(plus.sum()),harms=int(minus.sum()),fix_pp=ci(w*plus),harm_pp=ci(w*minus),net_pp=ci(w*(b-a)))
    risk=(d==0)&(t==0); repairs=risk&(z==1);question_repairs=risk&(q3==1)
    both=repairs&question_repairs
    res=dict(n=len(rows),alt_ids=alt,topics=len(s.groups),option_changes=int(sum(control)),
        decision_drift=int(sum(z!=rep)),max_prob_drift=float(max(diff)),
        full_repairs=int(repairs.sum()),question_repairs=int(question_repairs.sum()),
        common_repairs=int(both.sum()),only_full=int(sum(repairs&~question_repairs)),
        only_question=int(sum(question_repairs&~repairs)),alternative_vs_old_flips=int(sum(other!=z)),
        alternate_vs_repeat=dict(fixes=int(sum((other>rep)&(pair>0))),harms=int(sum((other<rep)&(pair>0))),net_pp=ci(pair*(other-rep))),
        second_question=transitions(d,q2,1),second_reply=transitions(q2,t,1),
        third_question=transitions(t,q3,1),third_reply=transitions(q3,rep,1),
        policies={},optimized={})
    def policy(name):return x[[name+'_p'+str(j) for j in range(3)]].to_numpy(float)
    a,b=[share(x[k].to_numpy(float),hist) for k in ['forecast_gain1','forecast_gain2']]
    for kind in ['oracle_episode','oracle_history','forecast','exact']:
        u,p=(fixed(a,s,1),full(a,b,s)) if kind=='exact' else (policy(kind+'_one'),policy(kind+'_two'))
        net=p[:,1]+p[:,2]-u[:,1];w=p[:,2]
        v1=d+u[:,1]*(t-d);v2=d+p[:,1]*(t-d)+w*(z-d)
        terms=dict(second_question=net*(q2-d),second_reply=net*(t-q2),third_question=w*(q3-t),third_reply=w*(rep-q3),drift=w*(z-rep))
        np.testing.assert_allclose(sum(terms.values()),v2-v1,atol=1e-12)
        alt_delta=w*(other-z)
        res['policies'][kind]=dict(one=ci(v1),two=ci(v2),delta=ci(v2-v1),
            components={k:ci(g) for k,g in terms.items()},reallocation=ci(net*(t-d)),
            second_question=transitions(d,q2,p[:,1]+w),second_reply=transitions(q2,t,p[:,1]+w),
            third_question=transitions(t,q3,w),third_reply=transitions(q3,rep,w),
            already_correct_pp=ci(w*both),total_repaired_pp=ci(w*repairs),
            frozen_q3=ci(v2+w*(q3-z)),alternate_only=ci(v2+alt_delta),
            average_paths=ci(v2+.5*alt_delta),mean_change=ci(.5*alt_delta),
            alternate_vs_repeat=ci(w*pair*(other-rep)),alternate_question_change=ci(w*(altq-q3)),
            original_exchange_cost=s.avg(p[:,1]+2*w))
        for k,vec in [('delta',v2-v1),*terms.items()]:
            res['policies'][kind].setdefault('by_topic_pp',{})[k]={str(x.topic_id.iloc[g[0]]):float(100*vec[g].mean()) for g in s.groups}
    for mode in ['episode','history']:
        result={};orig=x['oracle_'+mode+'_two_accuracy'].to_numpy()
        for k,end in [('original',z),('q3',q3),('average_paths',(other+z)/2),('alternate',other),('average_questions',(q3+altq)/2)]:
            p=_probabilities(t-d,end-d,s.groups,hist,mode,True)
            val=d+p[:,1]*(t-d)+p[:,2]*(end-d)
            if k=='original':np.testing.assert_allclose(val,orig,atol=1e-10)
            result[k]=dict(accuracy=ci(val),delta_vs_original=ci(val-orig))
        res['optimized'][mode]=result
    return res

@threadpool_limits.wrap(limits=1)
def main(raw,paths,records,study):
    ans={};frame={}
    for m in MODELS:
        a=ans[m]=analyze(raw,paths,records,study,m)
        o=a['optimized']['episode'];f=a['policies']['forecast'];e=a['policies']['oracle_episode']
        frame[TITLES[m]]=[a['full_repairs'],a['common_repairs'],a['only_question'],a['decision_drift'],o['q3']['accuracy'][0],o['original']['accuracy'][0],e['components']['third_reply'][0],f['components']['third_reply'][0],f['average_paths'][0]]
    df=pd.DataFrame.from_dict(frame,orient='index',columns=['Full fixes','Also Q3','Only Q3','Drift','Q3 ceiling','Full ceiling','Reply on oracle (pp)','Reply on forecast (pp)','Mean paths forecast'])
    dump(study/'turns/paths.json',ans)
    df.to_csv(study/'turns/paths.csv',mode='x')
    print(df.round(3).to_string())

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
