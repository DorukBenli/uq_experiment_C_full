"""Verify all submitted GPU exports, reconstruct offline tables and inventory the study."""
from pathlib import Path
import argparse,hashlib,json,sys,subprocess
from import_run import ingest
base=Path(__file__).resolve().parent
root=base.parent
spec=base/'exports.json'
source=root.parent/'reply-value/local-data/records.jsonl'
if not source.exists():source=root/'data/records.jsonl'
raw=base/'results';analysis=root/'analysis'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(script,*args):
    subprocess.run([sys.executable,'-B',str(analysis/script),*map(str,args)],check=True)

def check_raw():
    records=read(spec);count=0
    for name,archive in records.items():
        manifest=read(raw/(Path(name).stem+'-manifest.json'))
        for member,expected in manifest.items():
            assert sha(raw/member)==expected,member
            count+=1
    assert sha(source)=='7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'
    lock=read(analysis/'initial-lock.json')
    for path,expected in lock['files'].items():
        assert hashlib.sha256((root/path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected,path
    print(len(records),'exports,',count,'verified files and locked inputs')

def register(dest):
    summaries=[]
    for path in sorted(raw.glob('*/summary.json')):
        summary=read(path);folder=path.parent
        cfg=folder/'outputs/config.json';meta=read(cfg);pilot=summary['pilot'];m=meta['model']
        third='third' in folder.name
        code=base/('third.py' if third else 'runner.py')
        assert meta['script_sha256']==hashlib.sha256(code.read_text(encoding='utf-8-sig').rstrip().encode()+b'\n').hexdigest()
        assert meta['model_path'].endswith(summary['revision'])
        expected=(2 if pilot else (449 if third else 450))
        assert meta['n']==expected and len((folder/'outputs/results.jsonl').read_bytes().splitlines())==expected
        if not pilot:assert meta['input_sha256']==('3fe03a6707d98c41534536a694005fb626603f63f2c89c343ebd7eab4052b6d9' if third else '0f0d3d72034e6716885d7d64f4cb3a60f8eaa07a1ee47c6832fa4798da9891b7')
        metrics={};uncertainty={};paths=[str(folder.relative_to(root).as_posix())]
        if not pilot:
            if third:
                f=dest/'turns/turns.json'
                t=read(f)[m]
                metrics={k:d['accuracy']['estimate'] for k,d in t['policies'].items()}
                uncertainty={'units':'proportions','paired_contrasts':t['contrasts']}
            else:
                f=dest/'main'/(m+'.json')
                t=read(f)
                metrics=t['policies']['UU']['accuracy']
                uncertainty={'units':'percent or pp','primary':t['primary'],'joint_minus_H':t['policies']['UU']['delta_H']['joint']}
            paths.append(f.relative_to(dest).as_posix())
        summaries.append(dict(experiment_id=summary['slug'],hypothesis_id='TURNS' if third else 'RANK',
            purpose='pilot' if pilot else 'exploratory' if third else 'confirmatory' if m=='q3_4' else 'replication',
            method=code.name,code_revision=meta['script_sha256'],dataset_version=meta['input_sha256'],
            split='synthetic pairs' if pilot else f'ClariQ 46885a5, {expected} cases, 51 topics',
            model_version=m+'@'+summary['revision'],config_path=cfg.relative_to(root).as_posix(),
            seed=meta['seed'],environment={k:meta[k] for k in ('gpu','cuda','torch','transformers','python','dtype','batch')},
            status='completed',metrics=metrics,uncertainty=uncertainty,artifact_paths=paths,
            resource_usage={'inference_wall_seconds':summary['seconds']},notes='Logged outcomes. No reader fitting.'))
    assert len(summaries)==14
    for m in ['q3_06','q3_17','q3_4','q3_8','q25_7','llama_8']:
        for family,script,method,table in [('pre','probes.py','leave-one-topic-out kernel ridge','main/'+m+'.json'),
              ('peer','extension.py','peer and helper scoring','main/peer-results.json'),
              ('turns','frontier.py','paired action frontiers','turns/turns.json')]:
            prev=next(r for r in summaries if r['model_version'].startswith(m+'@') and r['purpose']!='pilot' and r['hypothesis_id']==('TURNS' if family=='turns' else 'RANK'))
            v=read(dest/table)
            if family=='peer':mx=v['readers'][m]['accuracy'];ci=v['readers'][m]['delta_H']['peer_error']
            elif family=='pre':mx=v['policies']['UU']['accuracy'];ci=v['policies']['UU']['delta_H']['joint']
            else:mx=prev['metrics'];ci=v[m]['contrasts']['forecast_two_minus_forecast_one']['accuracy']
            item=dict(prev,experiment_id=family+'-'+m,hypothesis_id=family,method=method,purpose='exploratory',
                    code_revision=sha(analysis/script),config_path='plan.md' if family=='pre' else 'analysis/'+('extension-plan.md' if family=='peer' else 'frontier-plan.md'),
                    environment='CPU, see main/summary.json',seed=9421,metrics=mx,
                    uncertainty={'paired_95':ci,'resamples':10000,'cluster':'topic'},artifact_paths=[table],
                    resource_usage={},notes='Fixed-score intervals conditional on fitted predictions.')
            summaries.append(item)
            if family=='pre':
                for seed in range(20261224,20261227):
                    key='perm_'+str(seed)
                    summaries.append(dict(item,experiment_id='shuffle-'+m+'-'+str(seed),seed=seed,method='within-fold shuffled targets',metrics={'accuracy':mx[key]},uncertainty={'vs_H':v['policies']['UU']['delta_H'][key]}))
    assert len({s['experiment_id'] for s in summaries})==len(summaries)
    with (dest/'registry.jsonl').open('x',encoding='utf8') as stream:
        for s in summaries:stream.write(json.dumps(s,allow_nan=False)+'\n')
    print(len(summaries),'registered entries')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--archives',type=Path)
    a.add_argument('--out',type=Path)
    a.add_argument('--check',type=Path)
    a.add_argument('--register',type=Path)
    arg=a.parse_args()
    if arg.archives:
        for fname,info in read(spec).items():ingest(arg.archives/fname,info['sha256'],raw)
    check_raw()
    if arg.out:
        dest=arg.out.resolve();dest.mkdir(parents=True,exist_ok=False)
        command('batch.py',raw,source,dest/'main')
        command('turns.py',raw,source,dest/'turns')
        sys.path.insert(0,str(analysis))
        import display_results, explorer
        display_results.export(dest/'main',dest/'figures')
        explorer.export(dest/'main',dest/'figures/explorer.html')
        register(dest)
    if arg.check:command('batch.py',raw,source,arg.check.resolve()/'main','--check')
    if arg.register:register(arg.register.resolve())
