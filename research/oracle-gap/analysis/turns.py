"""Audit the expanded action space against an independent closed-form bound."""
from batch import MODELS,TITLES,locate,dump
from evaluate import read,action_score
from core import build
from threadpoolctl import threadpool_limits
import numpy as np,pandas as pd, json
from pathlib import Path
import frontier,allocation

def check_count(df,report):
    by_topic=[]
    for _,f in df.groupby("topic_id"):
        d=f['D_U'].to_numpy();t=f['T_U'].to_numpy();q=f['third'].to_numpy()
        # A one-turn repair costs 1; an additional possible repair that failed
        # after one question costs 2. No other action can improve a 0/1 label.
        n=len(d);cap=.5*n
        fixes=min(cap,float(np.sum((d==0)&(t==1))))
        extra=min((cap-fixes)/2,float(np.sum((d==0)&(t==0)&(q==1))))
        by_topic.append([(d.sum()+fixes)/n,(d.sum()+fixes+extra)/n])
    ref=np.array([report['policies']['oracle_episode_'+name]['accuracy']['estimate'] for name in ['one','two']])
    np.testing.assert_allclose(np.mean(by_topic,axis=0),ref,atol=1e-12,rtol=0)
    return np.mean(by_topic,axis=0).tolist()

def table(rows):
    out={}
    for m,z in rows.items():
        v=z['policies'];d=z['contrasts']
        acc=lambda k:100*v[k]['accuracy']['estimate']
        def interval(k):
            x=d[k]['accuracy'];a,l,h=np.asarray([x['estimate'],*x['ci95']])*100
            return f'{a:+.2f} [{l:+.2f}, {h:+.2f}]'
        out[TITLES[m]]=[acc('oracle_episode_one'),acc('oracle_episode_two'),interval('oracle_episode_two_minus_oracle_episode_one'),
            acc('oracle_history_two'),acc('forecast_one'),acc('forecast_two'),interval('forecast_two_minus_forecast_one'),
            v['forecast_two']['spend']['estimate']]
    return pd.DataFrame.from_dict(out,orient='index',columns=['Oracle ≤1','Oracle ≤2','Oracle Δ [95%]','Shared ≤2','Forecast ≤1','Forecast ≤2','Forecast Δ [95%]','Turns used']).round(3)

@threadpool_limits.wrap(limits=1)
def main(root,records,dest):
    dest.mkdir(exist_ok=False,parents=True)
    rows=read(records)
    keep=np.array([bool(r['q3'] and r['a3']) for r in rows])
    valid=[r for i,r in enumerate(rows) if keep[i]]
    assert len(valid)==449
    summary={}
    for model in MODELS:
        orig=locate(root,model+'-full-*/outputs')
        extra=locate(root,model+'-third-*/outputs')
        a,b=[json.loads((p/'config.json').read_text(encoding='utf8')) for p in (orig,extra)]
        for k in ['model','model_path','dtype','letter_token_ids','chat_template','enable_thinking']:assert a[k]==b[k],k
        df=build(rows,read(orig/'results.jsonl'))
        r3=read(extra/'results.jsonl')
        for row,item in zip(valid,r3,strict=True):
            assert row['id']==item['id'] and [o['id'] for o in row['options']]==item['option_ids']
            v=item['arms']['T3']
            for order in ('f','r'):
                assert len(v[order])==len(row['options']) and min(v[order])>=0 and abs(sum(v[order])-1)<1e-5
        y=np.full(len(rows),np.nan);y[keep]=action_score(valid,r3,['T3'])
        with np.load(orig/'hidden.npz',allow_pickle=False) as z:
            assert list(z['ids'])==list(df.id)
            report,frame=frontier.evaluate(rows,df,z['hidden'],y)
        report['closed_form']=check_count(frame,report)
        summary[model]=report
        frame.to_csv(dest/(model+'-allocations.csv'),mode='x',index=False)
        print(model,'verified',len(frame),'complete outcomes and independent oracle',flush=True)
    dump(dest/'turns.json',summary)
    table(summary).to_csv(dest/'turns.csv',mode='x')

if __name__=='__main__':
    import sys
    main(*map(Path,sys.argv[1:]))
