"""Rebuild the audit index from verified Colab files. Never edit an inference output."""
from pathlib import Path
import argparse, json, hashlib, re, sys
from collections import Counter
import numpy as np

base=Path(__file__).resolve().parent
project=base.parent
sys.path.insert(0,str(project/'analysis'))
from analyze import metrics
from probes import key,load_arm


def sha(p,source=False):
    data=p.read_bytes()
    return hashlib.sha256(data.replace(b'\r\n',b'\n') if source else data).hexdigest()


codes={'uq4_runner.py':'experiments/uq4_smoke.py','uq4_study.py':'experiments/uq4_runner.py',
       'catalogue.py':'transfer/transfer_runner.py','repeat_catalogue.py':'transfer/repeat_catalogue.py',
       'repeat_question.py':'experiments/repeat_question.py','repeat_question_v2.py':'experiments/repeat_question_v2.py',
       'holdout_runner.py':'holdout/runner.py'}
pins={'llama':'a2856192dd7c25b842431f39c179a6c2c2f627d1','qwen':'a09a35458c702b33eeacc393d103063234e8bc28'}


def describe(folder):
    rows,h=load_arm(folder)
    assert np.isfinite(h).all() and len(set(map(key,rows)))==len(rows)
    m=[metrics(r) for r in rows]
    outputs=['direct','placebo','reply1','reply2']+[k for k in ['generic_reminder','neutral_named'] if k in rows[0]]
    assert all(isinstance(r[k],str) for r in rows for k in outputs)
    for k in ['p0','p1','p2','ask']:
        prob=np.asarray([r[k+'_raw_ab'] for r in rows])
        assert np.allclose(prob.sum(-1),1) and np.isfinite(prob).all()
        assert np.array_equal((prob[:,0,0]+prob[:,1,1])*.5,[r[k] for r in rows])
    return {'states':len(rows),'unique_sources':len({r.get('dialogue_id',r['source_id']) for r in rows}),
            'hidden':list(h.shape),'free_text_answers':len(outputs)*len(rows),
            'missing_eos':{k:sum(not r[k+'_eos_seen'] for r in rows) if k+'_eos_seen' in rows[0] else None for k in outputs},
            'means':{k:float(np.mean([v[k] for v in m])) for k in ['AD','AP','AT','G','G_direct','G_align']}}


def record(root):
    contents=(root/'run.log').read_text(encoding='utf8')
    cmd=json.loads(contents.splitlines()[0])
    code=codes[Path(cmd[1]).name]
    model=cmd[cmd.index('--model')+1]
    smoke='smoke' in root.name
    holdout=root.name.startswith('holdout-')
    domain='catalogue' if root.name.startswith(('catalogue-','catrepeat-')) else 'temporal'
    cfg=next(root.glob('*config.json'))
    meta=json.loads(cfg.read_text(encoding='utf8'))
    assert meta['model']==model and meta['model_path'].endswith(pins[model])
    assert meta['seed']==20261224 and meta['max_new_tokens']==32
    complete='Complete ' in contents and 'Traceback (most recent call last)' not in contents
    measurements={}
    if complete:
        if holdout:
            for word in ['U','R']: measurements[word]=describe(root/word)
        else: measurements['R' if root.name.startswith(('repeat-','catrepeat-')) else 'U']=describe(root)
        expected=4 if smoke else (1608 if holdout else (142 if domain=='catalogue' else 252))
        assert all(res['states']==expected for res in measurements.values())
    elapsed=re.findall(r'Complete [^\n]* seconds ([0-9.]+)',contents)
    base_cohort='new-402' if holdout and not smoke else ('hybrid-142' if domain=='catalogue' else 'development-63')
    purpose='pilot' if smoke else 'exploratory'
    hypothesis='H2' if holdout else 'H1'
    if not smoke and (holdout or root.name.startswith(('llama-full','qwen-full'))):
        purpose='confirmatory' if model=='llama' else 'replication'
    if root.name.startswith(('repeat-','catrepeat-')): hypothesis='H2-development'
    return dict(experiment_id=root.name,hypothesis_id=hypothesis,purpose=purpose,
                method=code,code_revision=sha(project/code,True),dataset_version=base_cohort,
                split='old source pilot' if smoke else 'selected, pooled source splits',
                model_version=meta['model_path'].split('/models--')[-1],config_path=cfg.relative_to(project).as_posix(),
                seed=meta['seed'],environment={k:meta.get(k) for k in ['gpu','cuda','torch','transformers','dtype','batch']},
                status='completed' if complete else 'failed',metrics=measurements,
                uncertainty={'source':'holdout/H2-'+model+'.json' if holdout else 'analysis/corrected.json' if root.name.startswith(('llama-','qwen-')) else 'analysis/restatement-summary.md'} if (complete and not smoke) else {},
                artifact_paths=[root.relative_to(project).as_posix()],resource_usage={'inference_seconds':float(elapsed[-1]) if elapsed else None},
                notes=None if complete else contents.strip().splitlines()[-1])


def build():
    raw=base/'results'
    manifests=list(raw.glob('*-manifest.json'))
    for manifest in manifests:
        for name,digest in json.loads(manifest.read_text(encoding='utf8')).items():
            assert sha(raw/name)==digest, name
    records=[dict(experiment_id='preflight-cache-01',hypothesis_id='H1',purpose='pilot',
                method='HF snapshot verification',status='failed',metrics={},seed=None,
                notes='Metadata files omitted by the download filter. Located the pinned config in the cache and restarted only the new setup.',
                artifact_paths=['experiments/logs/cache-check-failed.txt'])]
    for root in sorted(raw.iterdir()):
        if root.is_dir() and (root/'run.log').exists():records.append(record(root))
    for log in sorted((project/'analysis').glob('corrected-probe-*.json')):
        vals=json.loads(log.read_text(encoding='utf8'))['tables']
        for seed in ['20261224','20261225','20261226']:
            records.append(dict(experiment_id=log.stem+'-'+seed,hypothesis_id='H3-development',purpose='exploratory',
                method='source-grouped 5-fold ridge',seed=int(seed),status='completed',metrics=vals[seed],
                uncertainty={'unit':'partition sensitivity only'},dataset_version='development-63',
                split='5-fold grouped',model_version=log.stem.split('-')[2],code_revision=sha(project/'analysis/probes.py',True),
                config_path='analysis/probe-plan.md',environment='local CPU',resource_usage={},
                artifact_paths=[log.relative_to(project).as_posix()],notes='Columns: G, practical, alignment, binary-trained G. Values are allocated gains.'))
    for log in sorted((project/'holdout/predictions').glob('predict-*.json')):
        p=json.loads(log.read_text(encoding='utf8'))
        for w in ('U','R'):
            table=p[w]['pooled']
            scores=log.parent/('scores-'+p['model']+'-'+w+'.jsonl')
            assert len(scores.read_text(encoding='utf8').splitlines())==table['states']==1608
            records.append(dict(experiment_id=log.stem+'-'+w,hypothesis_id='H3',purpose='exploratory',
                method='frozen ridge and scalar controls, '+w,seed=p['seed'],status='completed',
                metrics={k:v['gain']['level'][0] for k,v in table['values'].items()},
                uncertainty=dict(draws=p['draws'],unit='source question',source=log.relative_to(project).as_posix()),
                dataset_version='development-63 to new-402',split='train 252 states, evaluate 1608',
                model_version=p['model']+'@'+pins[p['model']],code_revision=p['hashes']['predict.py'],
                config_path='holdout/plan.md',environment='local CPU',resource_usage={},
                artifact_paths=[f.relative_to(project).as_posix() for f in (log,scores)],
                notes='Accuracy at half budget, pooled across archives. See linked outputs for paired intervals, alignment, direct and subgroup results.'))
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=base/'registry.jsonl')
    a=p.parse_args()
    records=build()
    with a.out.open('x',encoding='utf8') as f:
        for row in records: f.write(json.dumps(row,allow_nan=False)+'\n')
    print(a.out,Counter(r['status'] for r in records))
