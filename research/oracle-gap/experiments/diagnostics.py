"""Run retrospective checks into a new --out replay or verify and register existing outputs."""
from pathlib import Path
import sys,json,os,subprocess,argparse
from replay import check_raw,root,base,source,analysis,raw,sha,read
from import_run import ingest

paths=base/'audit-results'
def verify():
    check_raw()
    spec=read(base/'audit-export.json')
    manifest=read(paths/(Path(spec['name']).stem+'-manifest.json'))
    assert len(manifest)==24
    for name,digest in manifest.items():assert sha(paths/name)==digest
    print('Verified',len(manifest),'additional path-audit files')

def run(dest):
    for f in ['depth','splits','ablations','adaptive','paths']:
        if (dest/'turns'/(f+'.json')).exists():raise FileExistsError(f)
    if (dest/'main/history-check.json').exists():raise FileExistsError('history-check')
    for file,args in [('depth_controls',[source,dest,dest/'turns/depth.json']),
        ('split_check',[raw,source,dest]),('depth_ablations',[raw,source,dest]),
        ('adaptive_check',[raw,source,dest]),('history_check',[raw,source,dest]),
        ('path_audit',[raw,paths,source,dest])]:
        p=subprocess.run([sys.executable,'-B',str(analysis/(file+'.py')),*map(str,args)],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8',
            OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        if p.returncode:raise RuntimeError(p.stdout.decode('utf8',errors='replace')[-2400:])
        print(file,'complete',flush=True)

def validate(dest):
    import numpy as np
    independent=json.loads(subprocess.check_output([sys.executable,'-B',str(analysis/'check_paths.py'),str(paths),str(source),str(dest)]))
    tab=read(dest/'turns/paths.json')
    for m,check in independent['models'].items():
        v=tab[m]
        assert check['wrong_wrong_right_count']==v['full_repairs'] and check['question_only_correct_among_those']==v['common_repairs']
        assert check['repeat_accuracy_disagreements']==v['decision_drift'] and check['alternate_outcome_changes']==v['alternative_vs_old_flips']
        for name,key in [('original','original'),('question_only','q3')]:
            np.testing.assert_allclose(check[name+'_oracle_at_most_two']*100,v['optimized']['episode'][key]['accuracy'][0],atol=1e-9,rtol=0)
        for orig,new in [('forecast_two_equal_path_mean','average_paths'),('forecast_two_original','two'),('forecast_two_mean_minus_original','mean_change')]:
            metric=check[orig]
            np.testing.assert_allclose(np.array([metric['estimate'],*metric['ci95']])*100,v['policies']['forecast'][new],atol=1e-8,rtol=0)
    print('All six path audits agree with independent LPs, counts, paired intervals and means')

def register(dest):
    allruns=[];old=[json.loads(x) for x in (dest/'registry.jsonl').read_text(encoding='utf8').splitlines()]
    for prev in [v for v in old if v['experiment_id'].startswith('turns-')]:
        m=prev['model_version'].split('@')[0]
        def add(name,script,table,metric,interval,seed=9421,**flags):
            entry=dict(prev,experiment_id=name+'-'+m,hypothesis_id=name,method=script,code_revision=sha(analysis/(script+'.py')),
              config_path='reviews/audit-plan.md' if name in ['histories','paths'] else 'research-packet.md',
              purpose='exploratory',seed=seed,metrics=metric,uncertainty=interval,
              artifact_paths=[table],notes='Retrospective. Topic-macro, fitted scores fixed. See named output for all secondary metrics.')
            entry.update(flags);allruns.append(entry)
        def turns(name):return read(dest/'turns'/(name+'.json'))
        d=turns('depth')[m]['policies']
        add('spend','depth_controls','turns/depth.json',{k:v['accuracy'][0] for k,v in d.items()},d['exact_joint_two']['minus_exact_joint_one'])
        shared=turns('adaptive')['models'][m]
        for k,src in [('raw',shared['comparisons']['adaptive_entropy_minus_static_matched_entropy']),('shared',shared['history_shared_initial']['adaptive_minus_static'])]:
            add('adaptive-'+k,'adaptive_check','turns/adaptive.json',{'gain_pp':src[0]},src)
        features=turns('ablations')['models'][m]
        add('features','depth_ablations','turns/ablations.json',{k:v['accuracy']['estimate'] for k,v in features.items()},features['hidden']['minus_joint'])
        for seed,v in turns('splits')[m].items():
            add('split-'+seed,'split_check','turns/splits.json',v,{'design':'single grouped five-fold partition'},int(seed))
        h=read(dest/'main/history-check.json')['models'][m]['shared']
        pre=next(e for e in old if e['experiment_id']=='pre-'+m)
        add('histories','history_check','main/history-check.json',{k:v['L'][0] for k,v in h.items()},h['B']['L'],dataset_version=pre['dataset_version'],split=pre['split'])
        z=turns('paths')[m];v=z['policies']['forecast']
        add('paths','path_audit','turns/paths.json',{'full_fixes':z['full_repairs'],'also_q3':z['common_repairs'],'mean_paths_pp':v['average_paths'][0]},v['mean_change'])
        folder,=paths.glob(m+'-paths-*');info=read(folder/'summary.json');cfg=folder/'outputs/config.json';meta=read(cfg)
        assert info['n_rows']==958 and info['revision']==prev['model_version'].split('@')[1]
        assert meta['input_sha256']=='665216e159c28736fba908f4adeb02c96fe76b07d2fc3bc8a70b0b0486d29d8d'
        assert meta['script_sha256']==sha(base/'paths.py')
        allruns.append(dict(allruns[-1],experiment_id=info['slug'],method='paths.py',code_revision=meta['script_sha256'],
            dataset_version=meta['input_sha256'],split='449 original and 30 alternative paths, question and reply views',
            seed=meta['seed'],environment={k:meta[k] for k in ('gpu','torch','cuda','transformers','dtype','batch','python')},
            config_path=cfg.relative_to(root).as_posix(),artifact_paths=[folder.relative_to(root).as_posix(),'turns/paths.json'],
            resource_usage={'inference_wall_seconds':info['seconds']}))
    assert len(allruns)==len({s['experiment_id'] for s in allruns})==102
    with (dest/'diagnostics.jsonl').open('x',encoding='utf8') as h:
        for row in allruns:h.write(json.dumps(row,allow_nan=False)+'\n')
    print(len(allruns),'supplemental entries')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--recompute',action='store_true')
    p.add_argument('--register',action='store_true')
    arg=p.parse_args();dest=arg.study.resolve()
    if arg.archive:ingest(arg.archive,read(base/'audit-export.json')['sha256'],paths)
    verify()
    if arg.recompute:run(dest)
    validate(dest)
    if arg.register or arg.recompute:register(dest)
