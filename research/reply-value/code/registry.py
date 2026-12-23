"""Rebuild the machine-readable registry using measured run times and immutable hashes."""
from cohort import HERE, GPU, OUT, digest
from pathlib import Path
import re, json, platform
import numpy as np
import scipy, sklearn

ex=HERE/'experiments'
log=(ex/'logs/colab.txt').read_text(encoding='utf8')
log+='\n'+(ex/'logs/colab-revision.txt').read_text(encoding='utf8')
runs=[]
pin='ClariQ 46885a544581a0af8aff0681d29e4971807e2912'
local=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)
for token,seconds in re.findall(r'^((?:qwen|llama)[\w-]+-\d\d) 0 (\d+\.\d+)',log,flags=re.M):
    path=GPU/(token+'.jsonl')
    raw=path.read_bytes().splitlines()
    m=json.loads(raw[0])['meta']
    pilot='pilot' in token
    third='third' in token or 'literal3' in token
    revision='literal3' in token or 'matched2' in token
    reader='reader' in token
    script=token.split('-')[1]+'.py' if revision else 'third.py' if third else 'reader.py' if reader else 'channel.py' if token=='qwen-pilot-01' else 'channel_v2.py'
    assert digest(GPU/script)==m['script_sha256']
    runs.append(dict(experiment_id=token,hypothesis_id='R1-001' if revision else 'H3' if third else 'HG' if reader else 'H1-H2',
                purpose='pilot' if pilot else 'exploratory' if token.startswith('qwen') else 'replication',
                method=script,code_revision=m['script_sha256'],dataset_version=pin,input_sha256=m['input_sha256'],
                split='first 3 eligible' if pilot else '449 third exchanges' if third else '450 second exchanges',
                model_version=m['model']+'@'+m['revision'],config_path='gpu/'+token+'.log',seed=None,
                environment={k:m[k] for k in ['python','torch','transformers','cuda','gpu','dtype','batch_size']},
                status='completed',metrics={'records_written':len(raw)},uncertainty={},
                artifact_paths=['gpu/'+path.name,'gpu/'+token+'.log','gpu/'+script,'experiments/logs/colab-revision.txt' if revision else 'experiments/logs/colab.txt'],
                output_sha256=digest(path),resource_usage={'elapsed_seconds':float(seconds)},
                notes='Deterministic forced-choice inference. First pilot lacks menu mass.' if token=='qwen-pilot-01'
                else 'Deterministic forced-choice inference. Interpret only through paired replay analysis.'))
assert len(runs)==21
for kind,script,names,contrast in [('E-replay','analyze.py',['qwen','llama'],'B-entropy'),
                                  ('E-extension','extension.py',[f'{model}-turn{turn}' for model in ('qwen','llama') for turn in [2,3]],'S2-B')]:
    paths=[OUT/(n+'.json') for n in names]
    vals={n:json.loads(p.read_text())['contrasts'][contrast]['total' if kind=='E-replay' else 'delta'] for n,p in zip(names,paths)}
    runs.append(dict(experiment_id=kind,hypothesis_id='H1-H2-HG' if kind=='E-replay' else 'H3',purpose='exploratory',
             method=contrast,code_revision={p.name:digest(p) for p in sorted((HERE/'code').glob('*.py'))},
             dataset_version=pin,split='450 logged second exchanges' if kind=='E-replay' else '450 second and 449 third exchanges',
             model_version='See paired GPU entries',config_path='plan.md' if kind=='E-replay' else 'extension-plan.md',
             seed=9421,environment=local,status='completed',metrics={n:d['mean'] for n,d in vals.items()},
             uncertainty={n:d['ci95'] for n,d in vals.items()},artifact_paths=['experiments/results/'+p.name for p in paths],
             resource_usage={'paired_topic_bootstrap_draws':10000},notes='Accuracy differences on [−1,1]. Multiply by 100 for percentage points. Reassignment control uses seed 1337.'))
for file,metric,script in [('literal','full minus literal','literal'),('temperature','calibrated B minus original B','temperature'),
                           ('spherical-controls','S2 minus shuffled','controls')]:
    results=json.loads((OUT/(file+'.json')).read_text())
    diffs={k:(v['all']['delta'] if file=='literal' else v['B_change'] if file=='temperature' else
              v['shuffled']['spherical_minus_control']) for k,v in results.items()}
    runs.append(dict(experiment_id='E-'+script,hypothesis_id='R1-001' if file!='spherical-controls' else 'H3',
              purpose='exploratory',method=metric,code_revision=digest(HERE/'code'/(script+'.py')),
              dataset_version=pin,split='explicit leading polarity' if file=='literal' else 'all eligible exchanges',
              model_version='Paired Qwen 7B and Llama 8B',config_path='decisions.md' if script=='controls' else 'revision-plan.md',
              seed=9421,environment=local,status='completed',metrics={k:v['mean'] for k,v in diffs.items()},
              uncertainty={k:v['ci95'] for k,v in diffs.items()},artifact_paths=['experiments/results/'+file+'.json'],
              resource_usage={'topic_draws':10000},notes='Condition on fitted quantities. Control shuffle seed 1337.'))
gain = json.loads((OUT/'expected-gain.json').read_text(encoding='utf8'))
runs.append(dict(experiment_id='E-expected-gain', hypothesis_id='post-review', purpose='exploratory',
    method='Three-outcome logistic model on log entropy and top-two reply distance',
    code_revision=digest(HERE/'code/expected_gain.py'), dataset_version=pin,
    split='Leave one topic out. Separate fits by reader and turn.', model_version='Paired Qwen 7B and Llama 8B',
    config_path='expected-gain-plan.md', seed=9421, environment=local, status='completed',
    metrics={key:v['minus_entropy']['mean'] for key,v in gain.items()},
    uncertainty={key:v['minus_entropy']['ci95'] for key,v in gain.items()},
    artifact_paths=['experiments/results/expected-gain.json','experiments/results/expected-gain-models.json',
                    *['experiments/results/'+p.name for p in sorted(OUT.glob('*-gain.csv'))]],
    resource_usage={'topic_draws':10000,'new_gpu_runs':0},
    notes='Difference from entropy at 50% budget as fractions. Conditional on fits. Separate from the reviewed study.'))
(ex/'registry.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in runs),encoding='utf8')
print(len(runs),'entries. Colab subprocess wall time',round(sum(x['resource_usage'].get('elapsed_seconds',0) for x in runs),2),'seconds.')
