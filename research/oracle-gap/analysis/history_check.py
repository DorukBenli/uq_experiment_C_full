"""History-shared primary and lexicographic contrasts. No fitting or inference."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import core
from allocation import TopicStats,contexts,share,weights,primary

MODELS=('q3_06','q3_17','q3_4','q3_8','q25_7','llama_8')
def read(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(raw,records,study):
    out=study/'main/history-check.json'
    if out.exists():raise FileExistsError(out)
    rows=read(records); histories=contexts(rows);result={'records_sha256':sha(records),'n_rows':len(rows),'n_histories':len(histories),
       'protocol':'Scores are averaged within exact visible histories; 50% per topic; paired topic bootstrap 10000 seed 9421; primary intervals simultaneous alpha .05/3.', 'models':{}}
    for model in MODELS:
        csv=study/'main'/(model+'.csv');old=study/'main'/(model+'.json');paths=list(raw.glob(model+'-full-*/outputs/results.jsonl'))
        if len(paths)!=1:raise ValueError('expected exactly one raw model result')
        rpath=paths[0];frame=pd.read_csv(csv,dtype={'id':str,'topic_id':str},float_precision='round_trip');source=read(rpath)
        if frame.id.tolist()!=[r['id'] for r in rows]:raise ValueError('CSV ID mismatch')
        calculated=core.build(rows,source)
        for k in ('D_U','D_R','D_C','T_U','T_R','T_C','B','H','B_H'):
            np.testing.assert_allclose(frame[k].to_numpy(float),calculated[k].to_numpy(float),atol=1e-12,rtol=0)
        t=TopicStats(frame.topic_id); base=frame.copy()
        h=share(frame.H.to_numpy(float),histories);b=share(frame.B.to_numpy(float),histories);ordinal=share(frame.B_H.to_numpy(float),histories)
        # Lexicographic rank of the shared (B,H) values, with exact pair ties.
        pairs=list(zip(b.tolist(),h.tolist()));ranks={pair:i for i,pair in enumerate(sorted(set(pairs)))}
        lex=np.array([ranks[p] for p in pairs],float)
        outputs={}
        for name,score in [('B',b),('shared_B_H_rank',ordinal),('lex_of_shared_B_H',lex)]:
            test=base.copy();test['H']=h;test['B']=score
            w1,w2=weights(score,t.groups),weights(h,t.groups)
            for g in histories:
                np.testing.assert_allclose(w1[g],w1[g[0]],atol=1e-12,rtol=0)
                np.testing.assert_allclose(w2[g],w2[g[0]],atol=1e-12,rtol=0)
            x=primary(t,test);x['UU_score_accuracy']=100*t.avg(frame.D_U.to_numpy()+w1*(frame.T_U.to_numpy()-frame.D_U.to_numpy()))
            x['UU_H_accuracy']=100*t.avg(frame.D_U.to_numpy()+w2*(frame.T_U.to_numpy()-frame.D_U.to_numpy()))
            outputs[name]=x
        prev=json.loads(old.read_text(encoding='utf8'));reference=prev['history_sensitivity']
        for name,refname in [('B','B'),('shared_B_H_rank','B_H')]:
            np.testing.assert_allclose(outputs[name]['UU_score_accuracy'],reference[refname],atol=1e-9,rtol=0)
        np.testing.assert_allclose(outputs['B']['UU_H_accuracy'],reference['H'],atol=1e-9,rtol=0)
        result['models'][model]={'shared':outputs,'original_primary':prev['primary'],
            'history_sensitivity_verified':{k:reference[k] for k in ('B','B_H','H')},
            'hashes':{str(p):sha(p) for p in (csv,old,rpath)}}
    with out.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return result

if __name__=='__main__':
    if len(sys.argv)!=4:raise SystemExit('usage: history_check.py RAW_DIR RECORDS_PATH STUDY_DIR')
    with threadpool_limits(limits=1):
        result=run(*map(Path,sys.argv[1:]))
    print(json.dumps({m:{k:{x:v[x] for x in ('MU','MR','L','reversal')} for k,v in d['shared'].items()} for m,d in result['models'].items()},indent=2))
