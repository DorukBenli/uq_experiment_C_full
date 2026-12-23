"""Machine-readable provenance for the two analyses, GPU jobs and follow-up search."""
import json, zipfile, hashlib, platform
from pathlib import Path
import numpy as np
import scipy, sklearn, pandas
P=Path(__file__).resolve().parents[1]
R=P/'experiments/results'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
get=lambda f: json.loads(f.read_text(encoding='utf8'))
env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pandas=pandas.__version__)
runs=[]
def add(token,hyp,method,role,protocol,source,artifacts,metrics,unc,resource,split,notes,model='Qwen 2.5 7B and Llama 3.1 8B',environment=env,seed=9421,status='completed'):
    runs.append(dict(experiment_id=token,hypothesis_id=hyp,method=method,purpose=role,
                code_revision={p:sha(P/p) for p in source},dataset_version='ClariQ 46885a544581a0af8aff0681d29e4971807e2912',
                split=split,model_version=model,config_path=protocol,seed=seed,environment=environment,
                status=status,metrics=metrics,uncertainty=unc,artifact_paths=artifacts,
                resource_usage=resource,notes=notes))
common='51 topics, 450 second and 449 third exchanges'
base=get(R/'consensus.json')
gpu=get(R/'evidence.json')
blend=get(R/'blend.json')
sens=get(R/'sensitivity.json')
bounds=get(P/'audit/bounds.json')
def cpu(tag,hyp,method,plan,src,out,contrast,note,split=common):
    add(tag,hyp,method,'exploratory',plan,src,out,
        {k:v['mean'] for k,v in contrast.items()},{k:v.get('ci95') for k,v in contrast.items()},
        dict(gpu_calls=0,paired_topic_draws=10000 if any('ci95' in v for v in contrast.values()) else 0),
        split,note)
add('T2-smoke-encoding','R','test command','pilot','plan.md',[],['workers/methods.md'],{}, {},
    dict(gpu_calls=0),'synthetic','Intermediate command failed on file encoding. No model results produced. Exact failed file unavailable. Corrected before final tests.',seed=None,status='failed')
add('T2-smoke-final','R','score identities and quota tests','pilot','plan.md',['code/tests.py','code/consensus.py'],['workers/methods.md'],{'checks':'passed'}, {},dict(gpu_calls=0),'synthetic','UTF-8 source with encoding correction.',seed=None)
for tag,info in [('raw','Initial CPU comparison before full plan checks'),('final','Full diagnostics after plan completion')]:
    cpu('R-'+tag,'R','fixed-choice pooled risk','plan.md',['code/consensus.py'] if tag=='final' else [],
        ['experiments/results/consensus.json','audit/verification.json','workers/methods.md'],
        {m+'_'+t:v['policies']['consensus']['vs_H'] for t,p in base.items() for m,v in p.items()},
        info+'. Accuracy differences in fractions. Initial numerical results confirmed by the final rerun, preliminary source snapshot unavailable.')
assert sha(P/'experiments/evidence.zip')=='57fcc9b289f0c31f88c16d484b39af72ab3106c5eee3740805d3d81684ca62d7'
for r in gpu['runs']:
    a=r['meta']
    add(r['name'],'D','direct evidence judgment','pilot' if a['pilot'] else 'exploratory',
        'gpu/protocol.md',['gpu/evidence.py','gpu/selectors_build.py'],
        ['experiments/evidence.zip','experiments/logs/colab.txt','gpu/choices.json'],
        dict(prompts=r['n'],output_sha256=r['sha256']),{},
        dict(wall_seconds=r['seconds'],peak_allocated_gib=r['peak_gib']),
        'First 3 per turn' if a['pilot'] else common,'Two orientations per case, grouped letter logits. No generation.',
        model=a['model']+'@'+a['checkpoint'],environment=a,seed=None)
cpu('D-replay','D','average insufficiency log odds','gpu/protocol.md',['code/insufficient.py'],
    ['experiments/results/evidence.json','audit/d_results.json'],{k:v['vs_H'] for k,v in gpu['arms'].items()},'Differences vs H in fractions.')
for iteration in ['initial','expanded']:
    cpu('mix-'+iteration,'Mix','rank combination with training-only weight selection','amendment.md',
        ['code/blend.py'] if iteration=='expanded' else [],['experiments/results/blend.json','experiments/results/blend-folds.csv','experiments/results/blend-curve.csv'],
        {k:v['crossfit_vs_H'] for k,v in blend['arms'].items()},
        'Conditional paired intervals in fractions. Expanded run also saves interval lengths and the shared grid. Initial version produced the same arm estimates, source not retained.',
        'Leave one of 51 topics out separately per reader and turn')
cpu('mix-LP','Mix','retrospective monotone relaxation','amendment.md',['audit/bounds.py'],
    ['audit/bounds.json'],{k:{'mean':v['gain_vs_entropy']} for k,v in bounds.items()},'Outcome-informed upper bounds in fractions. No generalization intervals.')
cpu('mix-sensitivity','Mix','fixed equal blend, sign-flip and history sensitivity','decisions.md',['code/sensitivity.py'],
    ['experiments/results/sensitivity.json'],{k:{'mean':v['half']} for k,v in sens.items()},'Exploratory fixed half-weight differences vs H. Holm tests and sensitivity variants in output.')
cpu('mix-cutoff','Mix','first open interval and equal-blend transitions','decisions.md',['code/cutoff.py'],
    ['experiments/results/cutoff.json'],{k:{'mean':v['right_limit']['delta']} for k,v in get(R/'cutoff.json').items()},
    'Post-hoc attribution of changes in expected correctness using rational cutoff shares. Per-record terms in output.')
lev=get(R/'leverage.json')
for tag in ['second-only','both-turns']:
    cpu('revision-transition-'+tag,'R1-001','Transition and initial-error volume decomposition','revision-plan.md',
        ['code/leverage.py'] if tag=='both-turns' else [],['experiments/results/leverage.json','workers/leverage.md'],
        {k+'-'+name:x['policies'][name]['within_cell_component'] for k,x in lev.items()
            for name in ('D','blend') if tag=='both-turns' or not k.endswith('turn3')},
        'Within-cell differences vs H, in accuracy fractions. Q2 was first computed then reproduced in the expanded script. Earlier script not retained.',
        common if tag=='both-turns' else '450 second exchanges')
ori=get(P/'audit/orientations.json')
cpu('revision-orientations','R1-002','Presentation and history pooling sensitivity','revision-plan.md',
    ['audit/orientations.py'],['audit/orientations.json','workers/orientations.md'],
    {k+'-'+label:v['fitted'] for k,x in ori['arms'].items() for label,v in x.items()},
    'Training-only weights, held-out accuracy differences from corresponding H, intervals conditional on fits.')
cpu('revision-topics','R1-003','Independent topic effects and decomposition','revision-plan.md',
    ['audit/independent-t12.py'],['audit/independent-t12.json'],
    {k+'-'+label:v for k,x in get(P/'audit/independent-t12.json').items() for label,v in x['effects'].items()},
    'Conditional paired intervals, accuracy fractions. B here denotes the equal blend of ranks.')
assert len({r['experiment_id'] for r in runs})==len(runs)
assert all((P/f).is_file() for r in runs for f in r['artifact_paths'])
(P/'experiments/registry.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in runs),encoding='utf8')
print('Registry entries',len(runs))
