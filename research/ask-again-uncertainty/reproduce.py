"""Check the study or replay its CPU analysis to a new directory."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import numpy as np

root=Path(__file__).resolve().parent
raw=root/'experiments/results'
ref=root.parents[1]/'pipeline/pretoken-steering/reclarification/followup_situated'
sys.path[:0]=[str(root/'analysis'),str(root/'experiments'),str(root/'holdout')]
from register import build
from analyze import check_data,validate_results,analyze
from verify import read_rows
from predict import main as predictions
from independent import compare
from restatement import analyze_pairs
from probes import load_arm,run


def one(pattern):
    found=list(raw.glob(pattern))
    if len(found)!=1: raise ValueError(f'Expected one {pattern} result, got {found}')
    return found[0]


def invoke(script,*args):
    subprocess.run([sys.executable,str(root/script),*map(str,args)],cwd=root,check=True)


def write(file,result):
    with file.open('x',encoding='utf8') as f:json.dump(result,f,allow_nan=False,indent=1)


def main(dest=None):
    if dest: dest.mkdir(parents=True,exist_ok=False)
    invoke('notebook/restore_data.py')
    runs=build()
    print('Registry validated',len(runs),'entries')
    assert check_data(ref)['source_count']==63
    assert check_data(root/'holdout/data')['source_count']==402
    dual=json.loads((root/'analysis/restatement-transcript-clusters.json').read_text(encoding='utf8'))
    models=('llama','qwen')
    original=json.loads((root/'analysis/corrected.json').read_text(encoding='utf8'))['analyses']
    for model in models:
        for setting in ['full','masked']:
            rows=read_rows(one(f'{model}-{setting}-study-*'))
            assert len(rows)==252 and not any(v['missing'] for v in validate_results(rows,ref).values())
            est=analyze(rows,5000 if dest else 0)
            archived=next(a for a in original if a['condition']==[model,setting] and a['normalization']=='strict')
            np.testing.assert_allclose(est['summary']['primary_difference'],archived['summary']['primary_difference'],atol=1e-12)
            if dest:
                np.testing.assert_allclose(est['summary']['primary_interval'],archived['summary']['primary_interval'],atol=1e-12)
                write(dest/f'{model}-{setting}.json',est)
        for a,b,label in [('','repeat-','temporal'),('catalogue-','catrepeat-','catalogue')]:
            initial=read_rows(one(f'{a}{model}-full-study-*'))
            changed=read_rows(one(f'{b}{model}-full-study-*'))
            assert len(initial)==len(changed)==(252 if a=='' else 142)
            if dest:write(dest/f'{model}-{label}-paired.json',analyze_pairs(initial,changed,dual if a else None))
        check=compare(model)
        print(model,'independent held-out estimate and interval',check['B'])
        if dest:
            folder=one(f'holdout-{model}-study-*')
            invoke('holdout/measure.py','--U',folder/'U/results.jsonl','--R',folder/'R/results.jsonl',
                   '--reference',root/'holdout/data','--sensitivity',root/'holdout/data/sensitivity_clusters.json',
                   '--output',dest/f'H2-{model}.json')
            predictions(model,dest)
            for tag,pattern in [('full','{}-full-study-*'),('masked','{}-masked-study-*'),('repeat','repeat-{}-full-study-*')]:
                rows,h=load_arm(one(pattern.format(model)))
                other=read_rows(one(pattern.format(models[1-models.index(model)])))
                tables,_=run(rows,other,h,ref)
                write(dest/f'{model}-{tag}-crossfit.json',tables)
    print('Checked paired data, A/B alignment, raw-output hashes and primary estimates.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--check',action='store_true')
    choice.add_argument('--out',type=Path)
    a=parser.parse_args()
    main(a.out)
