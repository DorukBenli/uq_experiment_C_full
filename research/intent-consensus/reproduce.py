"""Run the saved-output replay and all checks in the unpacked directory."""
from pathlib import Path
import os, sys, subprocess, json, hashlib, zipfile
import numpy as np
base=Path(__file__).resolve().parent
rv=base.parent/'reply-value'
result=base/'experiments/results'
def go(path,*args):
    run=subprocess.run([sys.executable,str(path),*args],cwd=base,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                       env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONUTF8':'1'})
    if run.returncode:
        print(run.stdout.decode('utf8','replace')[-3200:])
        run.check_returncode()
    print('OK',path.name,*args,flush=True)
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def verify():
    data=read(result/'consensus.json')
    direct=read(result/'evidence.json')['arms']
    mixed=read(result/'blend.json')['arms']
    v=read(base/'audit/verification.json')
    b=read(base/'audit/bounds.json')
    s=read(result/'sensitivity.json')
    orientation=read(base/'audit/orientations.json')['arms']
    independent=read(base/'audit/independent-t12.json')
    leverage=read(result/'leverage.json')
    assert hashlib.sha256((base/'experiments/evidence.zip').read_bytes()).hexdigest()=='57fcc9b289f0c31f88c16d484b39af72ab3106c5eee3740805d3d81684ca62d7'
    for key,ev in v.items():
        name=key.replace('_','-')
        a=mixed[name]
        d=direct[key]
        m,t=key.split('_turn')
        p=data[t][m]['policies']['consensus']
        for k in ('mean','ci95'):
            np.testing.assert_allclose(p['vs_H'][k],ev['contrast'][k],atol=1.e-11,rtol=0)
            np.testing.assert_allclose(a['D_vs_H'][k],d['vs_H'][k],atol=1.e-11,rtol=0)
        assert max(ev['max_abs_csv_difference'].values()) < 1.e-11
        assert b[key]['blend_check']['folds_checked']==51
        assert max(a['oracle_gain'],a['crossfit_vs_H']['mean'],0.,d['vs_H']['mean'])<=b[key]['gain_vs_entropy']+1.e-9
        assert b[key]['gain_vs_entropy']<=b[key]['oracle_headroom']+1.e-9
        assert abs(a['half_vs_H']['mean']-s[name]['half'])<1.e-12
        check=independent[name]
        for label,target in [('R',p['vs_H']),('D',d['vs_H']),('B',a['half_vs_H']),('crossfit',a['crossfit_vs_H'])]:
            z=check['effects'][label]
            assert [z['positive'],z['negative']]==target['topics_pos_neg']
            for col in ('mean','ci95'):
                np.testing.assert_allclose(z[col],target[col],atol=1.e-10,rtol=0)
        x=leverage[m if t=='2' else key]
        for label,diagnostic in check['decomposition'].items():
            w=x['policies']['D' if label=='D' else 'blend']
            for col,stat in [('effect','effect'),('repair','repair'),('harm','harm'),('volume','selection_component'),('residual','within_cell_component')]:
                np.testing.assert_allclose(diagnostic['means'][col],w[stat]['mean'],atol=1.e-10,rtol=0)
                np.testing.assert_allclose(diagnostic['ci95'][col],w[stat]['ci95'],atol=1.e-10,rtol=0)
        for cat in ['within','across','pooled']:
            for count in ['wins','ties','losses']:
                assert check['repair_auc'][cat][count]==x['auc'][cat][count]
        assert abs(orientation[name]['D']['fitted']['mean']-a['crossfit_vs_H']['mean'])<1.e-12
        assert abs(orientation[name]['pooled_D']['best_gain']-s[name]['pooled_best'])<1.e-12
    print('Both audit implementations agree on transitions, support counts, components and paired intervals.')
    print('Paired comparisons, 204 fold selections, dominance bounds and archive checks passed.')

if __name__=='__main__':
    assert __debug__, 'Run without -O'
    if '--verify-only' not in sys.argv:
        go(rv/'code/prepare.py')
        go(rv/'code/unpack.py')
        go(rv/'code/unpack.py','--third')
        for path in ['code/tests.py','gpu/selectors_build.py','code/consensus.py','audit/check.py',
                     'code/insufficient.py','audit/d_check.py','code/blend.py','audit/bounds.py',
                     'code/sensitivity.py','code/cutoff.py','code/explorer.py','code/figure.py',
                     'code/leverage.py','audit/orientations.py','audit/independent-t12.py']:
            go(base/path)
    verify()
