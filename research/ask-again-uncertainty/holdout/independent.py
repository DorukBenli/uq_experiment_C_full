"""Verify H2 from raw strings without using measure.py or analyze.py."""
from pathlib import Path
import sys,json,random
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'analysis'))
import scoreboard as board
import verify


def compare(model):
    folder,=list((root/'experiments/results').glob(f'holdout-{model}-study-*'))
    orig,repeated=board.same_answers([board.scored(folder/w) for w in ['U','R']])
    ref=json.loads((here/('H2-'+model+'.json')).read_text(encoding='utf8'))
    sel=np.argsort(orig.ID.to_numpy())
    x,y=[a.iloc[sel] for a in (orig,repeated)]
    assert len(x)==402 and x.ID.nunique()==402
    a=x.echo.to_numpy()
    b=y.echo.to_numpy()
    net=a*y.unresolved.to_numpy()-b*x.unresolved.to_numpy()
    v={'B':x.gain-y.gain,'AP_change':y.unresolved-x.unresolved,'AT_change':y.truth-x.truth,
       'AD_change':y.direct-x.direct,'direct_contrast':x.practical-y.practical,
       'echo_reduction':x.echo-y.echo,'R_minus_C_AP':y.unresolved-x.generic,
       'C_minus_U_AP':x.generic-x.unresolved,'echo_component':net,'other_component':y.unresolved-x.unresolved-net}
    rng=random.Random(20261224)
    idx=np.array([[rng.randrange(len(x)) for _ in range(len(x))] for _ in range(5000)])
    test=ref['primary_strict']['subgroups']['primary_same_natural']
    results={}
    for k,z in v.items():
        z=np.asarray(z)
        values=np.r_[np.mean(z),np.quantile(z[idx].mean(1),[.025,.975])]
        np.testing.assert_allclose(values,[test['estimates'][k],*test['ci95'][k]],atol=1e-12,rtol=0)
        results[k]=values.tolist()
    for w in ['U','R']:
        data=verify.read_rows(folder/w)
        assert len(data)==1608 and len(set(r['source_id'] for r in data))==402
        response,scores=verify.evaluate(data)
        assert np.allclose(response['alignment']+response['nonalignment'],response['G'])
    return results


if __name__=='__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    pairs={}
    for model in ['llama','qwen']:
        pairs[model]=board.same_answers([board.scored(next((root/'experiments/results').glob(f'holdout-{model}-study-*'))/w) for w in ('U','R')])
    print(board.paired_table(pairs).to_string())
    print(board.confirmation(pairs).to_string())
    results={name:compare(name) for name in pairs}
    fig=board.plot_confirmation({'Llama 3.1 8B':pairs['llama'],'Qwen 2.5 7B':pairs['qwen']})
    (root/'figures').mkdir(exist_ok=True)
    with (root/'figures/restatement.png').open('xb') as stream: fig.savefig(stream,format='png',dpi=165)
    with (here/'independent-checks.json').open('x',encoding='utf8') as stream:
        json.dump(results,stream,indent=2)
