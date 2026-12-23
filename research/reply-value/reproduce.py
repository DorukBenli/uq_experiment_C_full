"""Reproduce CPU analyses locally. Run from any directory with Python 3.12."""
from pathlib import Path
from subprocess import run
from sys import executable
import os
import json
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE/'experiments/results'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'


def launch(name,*args):
    run([executable,str(HERE/name),*args],check=True,cwd=HERE)


def verify():
    ref=json.loads((HERE/'audit/third-results.json').read_text())
    r2=json.loads((HERE/'audit/results.json').read_text())
    revision=json.loads((HERE/'audit/revision-results.json').read_text())
    temperatures=json.loads((DATA/'temperature.json').read_text())
    paired=json.loads((DATA/'literal.json').read_text())
    def same(a,b):
        for key in ('mean','ci95'):
            np.testing.assert_allclose(a[key],b[key],atol=1.e-10,rtol=0)
    for m in ('qwen','llama'):
        result=json.loads((DATA/(m+'.json')).read_text())
        arm=r2['arms'][m]
        for key in ('B','entropy','MI','G'):
            for col in ('value','residual','repair_contribution','harm_contribution'):
                same(result['policies'][key][col.replace('_contribution','_part')],arm['policies'][key][col])
        for t in (2,3):
            key=f'{m}_turn{t}'
            rc=revision[key]
            assert rc['literal_status']=='complete'
            temp=temperatures[key]
            assert temp['calibrated']['zeros']==rc['calibrated_zeros']
            np.testing.assert_allclose(temp['calibrated']['mean_nll'],rc['heldout_nll'],atol=1.e-8)
            same(temp['B_change'],rc['calibrated_minus_original'])
            same(temp['B_new_minus_H_old'],rc['calibrated_minus_entropy'])
            same(paired[key]['all']['delta'],rc['literal']['contrast'])
            for src,dst in [('zero_1','B_zero'),('zero_0','B_positive'),('suffix_0','suffix_none'),('suffix_1','suffix_content')]:
                same(paired[key][src]['delta'],rc['literal'][dst]['contrast'])
            data=json.loads((DATA/f'{m}-turn{t}.json').read_text())
            gold=ref[f'{m}_turn{t}']
            for key in ('zero_B','repairs','harms'):
                assert data[key]==gold[key]
            assert data['zero_Bstar']==gold['exact_zero_Bstar']
            for key,comp in gold['contrasts'].items():
                a,b=key.split('_minus_')
                name=lambda x:{'H':'entropy','B_to_H':'B_then_H'}.get(x,x)
                val=data['policies'][a]['vs_random'] if b=='random' else data['contrasts'][name(a)+'-'+name(b)]['delta']
                same(val,comp)
    print("Independent policy values, counts and paired contrasts agree.")


if __name__=='__main__':
    launch('code/prepare.py')
    launch('code/unpack.py')
    launch('code/unpack.py','--third')
    launch('code/unpack.py','--revision')
    launch('code/test_scores.py')
    launch('code/spherical.py')
    for model in ('qwen','llama'):
        launch('gpu/validate_channel.py','--records','local-data/records.jsonl',
               '--channel',f'gpu/{model}-full-01.jsonl','--output',f'gpu/{model}-validation.json')
    launch('code/analyze.py')
    launch('code/extension.py')
    launch('code/controls.py')
    launch('code/temperature.py')
    launch('code/literal.py')
    launch('code/sample.py')
    launch('code/figure.py')
    verify()
    launch('code/expected_gain.py')
    launch('audit/gain_check.py')
