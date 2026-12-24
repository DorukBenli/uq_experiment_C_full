"""One reproducible analysis path for the new notebook and local archive."""
from pathlib import Path
import sys, argparse,json,hashlib,platform,time,os
import numpy as np, pandas as pd, sklearn
from threadpoolctl import threadpool_limits
import evaluate, extension, allocation

MODELS=['q3_06','q3_17','q3_4','q3_8','q25_7','llama_8']
NAMES=['Qwen3 0.6B','Qwen3 1.7B','Qwen3 4B','Qwen3 8B','Qwen2.5 7B','Llama 3.1 8B']
TITLES=dict(zip(MODELS,NAMES))

def dump(f,obj):
    with f.open('x',encoding='utf8') as h:json.dump(obj,h,allow_nan=False,indent=1,ensure_ascii=False,default=lambda x:x.item())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup(path):
    path.mkdir(exist_ok=False,parents=True)
    return path

def load_json(path):return json.loads(path.read_text(encoding='utf8'))
def locate(root,pattern):
    v=list(root.glob(pattern))
    if len(v)!=1:raise RuntimeError(f'Expected one {pattern} in {root}, got {v}')
    return v[0]

def evaluate_folder(raw,records,dest,models=MODELS,with_peers=True):
    start=time.monotonic()
    dest=setup(dest)
    rows=evaluate.read(records)
    dirs={m:locate(raw,m+'-full-*/outputs') for m in models}
    cache={};pred={};mixed={};summary=[];provenance={}
    for m,folder in dirs.items():
        meta=load_json(folder/'config.json')
        assert meta['model']==m and meta['n']==450 and meta['input_sha256']=='0f0d3d72034e6716885d7d64f4cb3a60f8eaa07a1ee47c6832fa4798da9891b7'
        assert not meta['enable_thinking']
        provenance[m]={f.name:sha(f) for f in folder.iterdir() if f.is_file()}
        val,frame=evaluate.calculate(rows,folder,cache)
        pred[m]=frame
        mixed[m]=evaluate.read(folder/'results.jsonl')
        dump(dest/(m+'.json'),val)
        frame.to_csv(dest/(m+'.csv'),index=False,mode='x')
        acc=val['policies']['UU']['accuracy']
        summary.append(dict(model=m,**acc))
        print(m,'verified',len(frame),'episodes,',frame.topic_id.nunique(),'topics',flush=True)
    pd.DataFrame(summary).to_csv(dest/'scores.csv',index=False,mode='x')
    if with_peers:
        info,frames=extension.run(rows,mixed,pred,dirs)
        dump(dest/'peer-results.json',info)
        for m,df in frames.items():df.to_csv(dest/('peer-'+m+'.csv'),index=False,mode='x')
    report=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,files=provenance,
                seconds=round(time.monotonic()-start,3),input_hash=sha(records),units="percent and percentage points. Triples are point, lower, upper.")
    dump(dest/'summary.json',report)
    print("All comparisons saved",report['seconds'],"seconds",flush=True)

def independent(raw,dest,models=MODELS):
    import subprocess
    for m in models:
        f=locate(raw,m+'-full-*/outputs')
        info=json.loads(subprocess.check_output([sys.executable,'-B',str(Path(__file__).with_name('independent.py')),str(f)]))
        main=load_json(dest/(m+'.json'));a=main['primary']
        def close(x,y):np.testing.assert_allclose(x,y,atol=1e-9,rtol=0)
        for k,key in [('MU','M_U'),('MR','M_R'),('L','L')]:
            x=info['primary'][key];close(a[k],np.array([x['estimate']]+x['interval'])*100)
        for k,key in [('MC','M_C'),('R_minus_C','M_R_minus_M_C'),('gain_interaction_RC','crossed_interaction')]:
            x=info['secondary'][key];close(a[k],np.array([x['estimate']]+x['interval'])*100)
        close(a['switched_pp'],info['opposing_selection_mass']*100)
        assert a['zeros_B']==info['exact_B_zeros']
        for k,result in info['policies'].items():
            b=main['policies'][k.replace('_','')]
            close(b['direct'],result['direct']*100);close(b['ask'],result['ask_all']*100)
            for j,ref in [('B','B'),('H','H'),('random','random_half'),('history','visible_history_oracle'),('oracle','episode_oracle')]:
                close(b['accuracy'][j],result[ref]*100)
        saved=dest/f'check-{m}.json'
        if saved.exists():assert info==load_json(saved)
        else:dump(saved,info)
        print(m,'independently verified for 9 action pairs',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path);p.add_argument('records',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--only',choices=MODELS,nargs='+')
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if not a.check:evaluate_folder(a.raw,a.records,a.dest,a.only or MODELS,a.only is None)
        if Path(__file__).with_name('independent.py').exists():independent(a.raw,a.dest,a.only or MODELS)
