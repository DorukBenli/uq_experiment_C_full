"""Compare the original reader's full and literal readings for the same logged exchange."""
from pathlib import Path
import sys, json, ast, string, csv, hashlib
import numpy as np
from cohort import HERE,GPU,OUT,load,top,digest,dump,ORIGINAL,RECORDS
from analyze import Replay
sys.path.insert(0,str(GPU))
from validate_channel import label, LEADING


def summary(cases):
    if not cases:
        return {'n':0}
    col=lambda k:np.array([c[k] for c in cases])
    t=col('topic')
    a,f,l=col('pre'),col('full'),col('literal')
    sim=Replay(t,a,f)
    repair=(1-a)*(f-l)
    avoiding=a*(f-l)
    assert np.array_equal(f-l,repair+avoiding)
    return dict(n=len(t),topics=sim.n,yes=col('yes').sum(),initial_errors=(1-a).sum(),
            full_correct=f.sum(),literal_correct=l.sum(),both_correct=(f*l).sum(),
            both_wrong=((1-f)*(1-l)).sum(),full_only=(f*(1-l)).sum(),literal_only=(l*(1-f)).sum(),
            full_repairs=((1-a)*f).sum(),literal_repairs=((1-a)*l).sum(),
            full_only_repairs=((1-a)*f*(1-l)).sum(),literal_only_repairs=((1-a)*l*(1-f)).sum(),
            full_harms=(a*(1-f)).sum(),literal_harms=(a*(1-l)).sum(),
            prediction_disagreement=col('disagree').sum(),full=sim.summary(f),literal=sim.summary(l),
            delta=sim.summary(f-l),repair_part=sim.summary(repair),harm_avoided=sim.summary(avoiding))


def checked_reader(path,model,turn,rows,source,matched):
    records=load(path)
    assert [r['id'] for r in records]==[r['id'] for r in rows]
    code=(GPU/source).read_text(encoding='utf8')
    tree=ast.parse(code)
    tree.body=[n for n in tree.body if getattr(n,'name',None)=='facet' or isinstance(n,ast.Assign)]
    ns={'string':string}
    exec(compile(tree,source,'exec'),ns)
    m=records[0]['meta']
    assert (m['model'],m['revision'])==ns['MODELS'][model]
    assert m['script_sha256']==hashlib.sha256(code.encode()).hexdigest()
    assert m['input_sha256']==digest(RECORDS if matched or turn==3 else ORIGINAL/'blind.jsonl')
    for x,y in zip(records,rows):
        assert x['meta']==m
        ids=[o['id'] for o in y['options']]
        for pol in (['yes','no','full'] if matched else ['yes','no']):
            vals=x[pol]; p=vals['mean_probs']
            assert list(p)==ids==list(vals['forward'])==list(vals['reverse'])[::-1]
            assert all(abs(p[i]-(vals['forward'][i]+vals['reverse'][i])/2)<1e-12 for i in ids)
            for key in ['forward','reverse']:
                assert min(vals[key].values())>=0 and abs(sum(vals[key].values())-1)<1.e-6
                if turn==3:
                    text=ns['facet'](y,pol.title(),key=='reverse')[0]
                    assert hashlib.sha256(text.encode()).hexdigest()==vals['prompt_sha256'][key]
    return {x['id']:x for x in records}


def paired(model,turn,matched=False):
    rows=[r for r in load(RECORDS) if turn==2 or (r['q3'] and r['a3'])]
    old={r['id']:r['stages'] for r in load(ORIGINAL/f'{model}.jsonl')}
    scoring=list(csv.DictReader((OUT/f'{model}-turn{turn}.csv').open(encoding='utf8')))
    assert [r['id'] for r in rows]==[r['id'] for r in scoring]
    arm='matched2' if matched else 'reader' if turn==2 else 'literal3'
    rr=checked_reader(GPU/f'{model}-{arm}-full-01.jsonl',model,turn,rows,arm+'.py',matched)
    if turn==3:
        third={r['id']:r['post'] for r in load(GPU/f'{model}-third-full-01.jsonl')}
    if matched:
        original_literals={r['id']:r for r in load(GPU/f'{model}-reader-full-01.jsonl')}
    changed_f=changed_l=0
    cases=[]
    for row,s in zip(rows,scoring):
        rid=row['id']
        target=row['facet_id']
        pre=top(old[rid]['pre' if turn==2 else 'post']['mean_probs'])
        full=top((old[rid]['post'] if turn==2 else third[rid])['mean_probs'])
        assert float(pre==target)==float(s['pre']) and float(full==target)==float(s['post'])
        if matched:
            new_full=top(rr[rid]['full']['mean_probs'])
            changed_f+=int(new_full!=full)
            full=new_full
            changed_l+=sum(int(top(original_literals[rid][k]['mean_probs'])!=top(rr[rid][k]['mean_probs'])) for k in ('yes','no'))
        answer=row[f'a{turn}']
        pol=label(answer)
        if pol not in ['yes','no']:
            continue
        lit=top(rr[rid][pol]['mean_probs'])
        suffix=answer[LEADING.search(answer).end():]
        cases.append(dict(id=rid,topic=row['topic_id'],pre=int(pre==target),full=int(full==target),
                         literal=int(lit==target),disagree=int(lit!=full),yes=int(pol=='yes'),
                         zero=int(float(s['B'])==0),identical=int(answer==pol.title()),
                         suffix=int(any(ch.isalnum() for ch in suffix))))
    if turn==2:
        assert len(cases)==275
    result={'all':summary(cases),'matched':matched,'eligible_base':len(rows),
            'visible_histories':len({tuple(r[k] for k in (['request','q1','a1','q2'] if turn==2 else
                ['request','q1','a1','q2','a2','q3'])) for r in rows})}
    for k in ['zero','suffix','yes','identical']:
        for v in (0,1):
            result[f'{k}_{v}']=summary([c for c in cases if c[k]==v])
    for b in (0,1):
        for s in (0,1):
            result[f'zero_{b}_suffix_{s}']=summary([c for c in cases if c['zero']==b and c['suffix']==s])
    if matched:
        result.update(changed_full_predictions=changed_f,changed_literal_predictions=changed_l)
    with (OUT/f'{model}-{arm}-ablation.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=cases[0]);w.writeheader();w.writerows(cases)
    return result


if __name__=='__main__':
    out={}
    for m in ['qwen','llama']:
        for turn,match in [(2,False),(2,True),(3,False)]:
            key=f'{m}_turn{turn}'+('_matched' if match else '')
            d=out[key]=paired(m,turn,match)
            print(key,d['visible_histories'],d['all'],d['zero_1']['full_only_repairs'])
            print('format control',d['suffix_0']['n'],d['suffix_0']['delta'],'identical',d['identical_1'].get('prediction_disagreement'))
    dump(OUT/'literal.json',out)
