"""Match the audit input digest held by all six models from source records."""
from pathlib import Path
from contextlib import redirect_stdout
import io,sys,json,hashlib
from pairs import extract
q=Path(__file__).resolve().parents[1]
source=q.parent/'reply-value/local-data'
sys.path.insert(0,str(q/'experiments'))
import paths,third
s=io.StringIO()
with redirect_stdout(s):extract(source)
alts=json.loads(s.getvalue())
payload=[]
for row in map(json.loads,(source/'records.jsonl').read_bytes().splitlines()):
    if not (row['q3'] and row['a3']):continue
    i=row['id']
    def add(arm,values,masked):
        item={k:row[k] for k in ('id','request','q1','a1','q2','a2','q3','a3','options')}
        item.update(id=arm+'|'+i,q3=values['q3'],a3='[withheld]' if masked else values['a3'])
        for reverse in [False,True]:
            ref=third.prompt(dict(row,q3=values['q3'],a3=values['a3']),reverse)
            if masked:ref=ref.replace("\nUser reply to next question: "+values['a3']+"\n\nOptions:", "\n\nOptions:")
            assert paths.prompt(item,reverse)==ref
        payload.append(item)
    add('repeat',row,False);add('question',row,True)
    if i in alts:add('alternate',alts[i],False);add('alternateQ',alts[i],True)
paths.validate(payload)
digest=hashlib.sha256(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in payload).encode()).hexdigest()
configs=list((q/'experiments/audit-results').glob('*-paths-*/outputs/config.json'))
assert len(configs)==6 and len(payload)==958
for file in configs:
    cfg=json.loads(file.read_text(encoding='utf8'))
    assert cfg['input_sha256']==digest
    assert cfg['script_sha256']==hashlib.sha256((q/'experiments/paths.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    outputs=[json.loads(s) for s in (file.parent/'results.jsonl').read_bytes().splitlines()]
    assert [r['id'] for r in outputs]==[r['id'] for r in payload]
print(len(configs),'configs matched 958 rows, 1916 prompt checks, digest',digest)
