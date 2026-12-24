"""Exploratory 0/1/2-extra-turn at-most-budget frontier; no I/O or inference.

evaluate(rows, df, hidden, third) -> (JSON-safe summary, per-record DataFrame).
All choices are committed before seeing a2/q3/a3. Two-turn outcomes assume
both logged turns are received, at cost two. Only complete rows are evaluated.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from core import SCALAR_SIGNALS
import allocation


def frontier(g1,g2=None,budget=.5,groups=None,exact=False):
    """Solve per-topic LP on 0/1/2 costs, sharing tied slope mass fairly.

    groups is a list of disjoint index arrays with identical visible histories.
    Group utility is mean over members and all members share the action mixture.
    Exact is implemented for one-turn allocation only, as an attribution check.
    """
    g1=np.asarray(g1,float);n=len(g1)
    if g1.ndim!=1 or n==0 or not np.isfinite(g1).all() or not np.isfinite(budget) or not 0<=budget<=1:raise ValueError('invalid gain or budget')
    two=g2 is not None
    if two:
        g2=np.asarray(g2,float)
        if g2.shape!=(n,) or not np.isfinite(g2).all() or exact:raise ValueError('invalid two-turn inputs')
    groups=[np.array([i]) for i in range(n)] if groups is None else [np.asarray(x,dtype=int) for x in groups]
    if any(len(g)==0 for g in groups) or sorted(np.concatenate(groups).tolist())!=list(range(n)):raise ValueError('groups must partition records')
    # Concave upper envelope of (0,0), (1,mean gain1), (2,mean gain2).
    segments=[]
    for group in groups:
        a=float(g1[group].mean());mass=len(group)
        if not two:
            if exact or a>0:segments.append((a,0,1,mass,group))
        else:
            b=float(g2[group].mean())
            if b>2*a:
                if b>0:segments.append((b/2,0,2,2*mass,group))
            else:
                if a>0:segments.append((a,0,1,mass,group))
                if b>a and b-a>0:segments.append((b-a,1,2,mass,group))
    segments.sort(key=lambda x:-x[0]);p=np.zeros((n,3));p[:,0]=1.;left=n*budget
    i=0
    while i<len(segments) and left>1e-12:
        j=i+1
        while j<len(segments) and segments[j][0]==segments[i][0]:j+=1
        band=segments[i:j];capacity=sum(s[3] for s in band);fraction=min(1.,left/capacity)
        for _,start,end,_,group in band:
            p[group,start]-=fraction;p[group,end]+=fraction
        left-=fraction*capacity;i=j
    if exact and left>1e-9:raise AssertionError('exact budget infeasible')
    if (p < -1e-10).any() or not np.allclose(p.sum(axis=1),1,atol=1e-10):raise AssertionError('invalid action mixture')
    if float((p[:,1]+2*p[:,2]).sum())>n*budget+1e-9:raise AssertionError('budget exceeded')
    return p


def _probabilities(pred1,pred2,topics,histories,mode,allow_two=False,exact=False):
    n=len(pred1);out=np.zeros((n,3))
    for g in topics:
        if mode=='history':
            local={int(idx):j for j,idx in enumerate(g)}
            subgroups=[np.array([local[int(i)] for i in h]) for h in histories if int(h[0]) in local]
        elif mode=='episode':subgroups=None
        else:raise ValueError('unknown grouping')
        out[g]=frontier(pred1[g],pred2[g] if allow_two else None,groups=subgroups,exact=exact)
    return out


def _kernel(x,train,test,standardize):
    mu=x[train].mean(axis=0);z=x-mu
    if standardize:
        scale=x[train].std(axis=0);scale=np.where(scale>1e-12,scale,1.)
        z=z/scale
    tr=z[train];te=z[test];k=tr@tr.T;cross=te@tr.T
    denom=max(float(np.trace(k)/len(k)),1e-12)
    return k/denom,cross/denom


@threadpool_limits.wrap(limits=1)
def _predict(df,hidden,topics,histories,third):
    scalar=df[list(SCALAR_SIGNALS)].to_numpy(dtype=float)
    hid=np.asarray(hidden,dtype=float)
    if scalar.ndim!=2 or hid.ndim!=2 or len(hid)!=len(df) or not np.isfinite(scalar).all() or not np.isfinite(hid).all():raise ValueError('bad pre-reply features')
    # The fit uses the original pre-reply features without test-topic pooling.
    direct=df['D_U'].to_numpy(float);truth=df['T_U'].to_numpy(float)
    y=np.column_stack([truth-direct,third-direct]);n=len(df);pred=np.empty((n,2))
    if len(topics)<2:raise ValueError('out-of-topic fitting requires at least two topics')
    for hold in topics:
        test=np.zeros(n,dtype=bool);test[hold]=True;train=~test
        k1,c1=_kernel(scalar,train,test,True);k2,c2=_kernel(hid,train,test,False)
        center=y[train].mean(axis=0)
        pred[test]=((c1+c2)/2)@np.linalg.solve((k1+k2)/2+np.eye(train.sum()),y[train]-center)+center
    if not np.isfinite(pred).all():raise ValueError('nonfinite forecast')
    return pred


def evaluate(rows,df,hidden,third,draws=10000,seed=9421,budget=.5):
    if not isinstance(rows,list) or not len(rows) or len(rows)!=len(df) or len(rows)!=len(hidden):raise ValueError('row alignment mismatch')
    if not np.isclose(budget,.5,rtol=0,atol=0):raise ValueError('this protocol fixes a half-turn budget')
    if not isinstance(draws,int) or draws<1:raise ValueError('positive integer draws required')
    if any(str(r.get('id'))!=str(df.iloc[i]['id']) or str(r.get('topic_id'))!=str(df.iloc[i]['topic_id']) for i,r in enumerate(rows)):raise ValueError('ID/topic alignment mismatch')
    ids=[r.get('id') for r in rows]
    if len(set(ids))!=len(ids) or any(not isinstance(k,str) or not k for k in ids):raise ValueError('duplicate or invalid IDs')
    third=np.asarray(third,dtype=float)
    if third.shape!=(len(rows),) or np.isinf(third).any() or not np.isin(third[~np.isnan(third)],[0,1]).all():raise ValueError('bad third outcomes')
    complete=np.array([bool(r.get('q3')) and bool(r.get('a3')) for r in rows])
    if not np.array_equal(complete,~np.isnan(third)):raise ValueError('third outcome/complete-history mismatch')
    indices=np.flatnonzero(complete);subrows=[rows[i] for i in indices];sub=df.iloc[indices].reset_index(drop=True)
    third=third[indices];hidden=np.asarray(hidden,dtype=float)[indices]
    direct=sub['D_U'].to_numpy(float);one=sub['T_U'].to_numpy(float)
    if not np.isin(direct,[0,1]).all() or not np.isin(one,[0,1]).all():raise ValueError('bad binary outcomes')
    topics=allocation.grouping([str(r['topic_id']) for r in subrows]);histories=allocation.contexts(subrows)
    # Existing context key uses only topic/request/q1/a1/q2/ordered options.
    pred=_predict(sub,hidden,topics,histories,third);g1=one-direct;g2=third-direct
    policies={
        'forecast_one':_probabilities(pred[:,0],pred[:,1],topics,histories,'history'),
        'forecast_two':_probabilities(pred[:,0],pred[:,1],topics,histories,'history',True),
        'oracle_episode_one_exact':_probabilities(g1,g2,topics,histories,'episode',exact=True),
        'oracle_episode_one':_probabilities(g1,g2,topics,histories,'episode'),
        'oracle_episode_two':_probabilities(g1,g2,topics,histories,'episode',True),
        'oracle_history_one_exact':_probabilities(g1,g2,topics,histories,'history',exact=True),
        'oracle_history_one':_probabilities(g1,g2,topics,histories,'history'),
        'oracle_history_two':_probabilities(g1,g2,topics,histories,'history',True),
        'random_one':np.tile([.5,.5,0.],(len(sub),1)),
        'random_two':np.tile([.75,0.,.25],(len(sub),1)),
        'direct':np.tile([1.,0.,0.],(len(sub),1))}
    arrays={};details={}
    for name,p in policies.items():
        value=p[:,0]*direct+p[:,1]*one+p[:,2]*third
        turns=p[:,1]+2*p[:,2]
        fixes=p[:,1]*(one>direct)+p[:,2]*(third>direct)
        harms=p[:,1]*(one<direct)+p[:,2]*(third<direct)
        incremental_fix=p[:,2]*(third>one);incremental_harm=p[:,2]*(third<one)
        if not np.allclose(value-direct,fixes-harms):raise AssertionError('fix/harm attribution')
        arrays[name]={'accuracy':value,'spend':turns,'p0':p[:,0],'p1':p[:,1],'p2':p[:,2],
                      'fixes':fixes,'harms':harms,'two_turn_fixes_vs_one':incremental_fix,'two_turn_harms_vs_one':incremental_harm}
        for g in topics:
            if np.mean(turns[g])>budget+1e-10:raise AssertionError('per-topic budget exceeded')
        if name.startswith('forecast_') or name.startswith('oracle_history'):
            for g in histories:
                if not np.allclose(p[g],p[g[0]],atol=1e-10,rtol=0):raise AssertionError('history consistency')
    for one_name,two_name in [('oracle_episode_one','oracle_episode_two'),('oracle_history_one','oracle_history_two'),('oracle_episode_one_exact','oracle_episode_one'),('oracle_history_one_exact','oracle_history_one'),('oracle_history_two','oracle_episode_two')]:
        for g in topics:
            if arrays[two_name]['accuracy'][g].mean()+1e-10<arrays[one_name]['accuracy'][g].mean():raise AssertionError('oracle nesting failed')
    stats=allocation.TopicStats([str(r['topic_id']) for r in subrows],draws=draws,seed=seed)
    def interval(a):
        means=stats.mat@np.asarray(a,float);b=stats.reps@means
        return {'estimate':float(means.mean()),'ci95':[float(x) for x in np.quantile(b,[.025,.975])]}
    summary={'n_input':len(rows),'n_complete':len(sub),'n_missing':len(rows)-len(sub),'n_topics':len(topics),'n_histories':len(histories),
             'budget_per_topic':budget,'bootstrap_draws':draws,'seed':seed,'unit':'whole topic; topic-macro means',
             'assumptions':'ex-ante action commitments; 2-turn action always receives both logged replies and costs 2; fixed out-of-topic forecasts; no adaptive stopping',
             'policies':{},'contrasts':{}}
    for name,values in arrays.items():summary['policies'][name]={k:interval(v) for k,v in values.items()}
    pairs=[('forecast_two','forecast_one'),('oracle_episode_one','oracle_episode_one_exact'),('oracle_episode_two','oracle_episode_one'),
           ('oracle_history_one','oracle_history_one_exact'),('oracle_history_two','oracle_history_one'),
           ('oracle_episode_two','oracle_history_two'),('forecast_one','random_one'),('forecast_two','random_one'),
           ('oracle_episode_one','forecast_one'),('oracle_episode_two','forecast_two')]
    for a,b in pairs:
        summary['contrasts'][a+'_minus_'+b]={k:interval(arrays[a][k]-arrays[b][k]) for k in ('accuracy','spend','fixes','harms')}
    summary['attribution']={'allow_abstention_episode':'oracle_episode_one minus oracle_episode_one_exact',
        'allow_abstention_history':'oracle_history_one minus oracle_history_one_exact',
        'expand_actions_episode':'oracle_episode_two minus oracle_episode_one',
        'expand_actions_history':'oracle_history_two minus oracle_history_one'}
    frame=pd.DataFrame({'id':[r['id'] for r in subrows],'topic_id':[r['topic_id'] for r in subrows],
                        'D_U':direct,'T_U':one,'third':third,'forecast_gain1':pred[:,0],'forecast_gain2':pred[:,1]})
    for name,p in policies.items():
        for j in range(3):frame[name+'_p'+str(j)]=p[:,j]
        frame[name+'_accuracy']=arrays[name]['accuracy'];frame[name+'_spend']=arrays[name]['spend']
    return summary,frame
