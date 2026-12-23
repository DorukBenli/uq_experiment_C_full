"""Export the top choice indices only. No assignments, current correctness or future predictions."""
from hashlib import sha256
from pathlib import Path
import json
import zipfile

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / 'reply-value'
PINS = dict(qwen="08c429c5a01b94f141f1ef6898ca781cb13f0c792a2842edb90a9860be5c8c6d",
            llama="0512f01b1e1a80676fb446e9c31d0170e7f60a1328ec87a59cbb490a4adadf77")


def selectors(rows):
    out = {}
    with zipfile.ZipFile(BASE/'experiments/prior-scores.zip') as z:
        for m in PINS:
            raw = z.read(m+'.jsonl')
            assert sha256(raw).hexdigest()==PINS[m]
            readings = list(map(json.loads,raw.splitlines()))
            assert len(rows) == len(readings) == 450
            for turn, stage in [(2,'pre'),(3,'post')]:
                result = []
                for r, obj in zip(rows,readings):
                    assert r['id']==obj['id']
                    if turn==3 and not (r['q3'].strip() and r['a3'].strip()):
                        continue
                    p = obj['stages'][stage]['mean_probs']
                    menu = [o['id'] for o in r['options']]
                    assert list(p)==menu
                    result.append(str(menu.index(min(p,key=lambda i:(-p[i],i)))))
                assert len(result)==(450 if turn==2 else 449)
                out[m+str(turn)]=''.join(result)
    return out


if __name__ == '__main__':
    records = (BASE/'local-data/records.jsonl').read_bytes()
    assert sha256(records).hexdigest() == '7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'
    rows = list(map(json.loads,records.splitlines()))
    vals = selectors(rows)
    from evidence import visible, prompt, examples
    for m in PINS:
        for meta, msg in examples(rows,vals,m,True):
            turn = meta['turn']
            row = next(r for r in rows if r['id']==meta['id'])
            decoy = dict(row,facet_id='NEVER', q3='NEVER', a3='NEVER')
            if turn==2:
                decoy.update(q2='NEVER',a2='NEVER')
            before = visible(decoy,turn)
            assert 'NEVER' not in msg and before==visible(row,turn)
            i = meta['choice']
            f, a = prompt(before,i,False)
            r, b = prompt(before,i,True)
            assert (a,b)==(1,0) and ('Proposed goal: '+before['goals'][i]) in f and f!=r
            assert [s for s in f.splitlines() if s.startswith('- ')][::-1]==[s for s in r.splitlines() if s.startswith('- ')]
            assert 'A. Sufficient\nB. Insufficient' in f and 'A. Insufficient\nB. Sufficient' in r
    dest = HERE/'gpu'/'choices.json'
    dest.write_bytes(json.dumps(vals,sort_keys=True).encode())
    print('Passed. Choices SHA',sha256(dest.read_bytes()).hexdigest())
