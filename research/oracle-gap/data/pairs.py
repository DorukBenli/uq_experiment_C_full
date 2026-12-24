"""Extract every alternate third exchange in the pinned upstream table."""
from pathlib import Path
import csv,hashlib,json,sys
def extract(source):
    f=source/'multi_turn_human_generated_data.tsv'
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='632a7c92dfedcc294e35bea6b2185df222d5705bf97a229d42b1186117cf203c'
    cases=[json.loads(x) for x in (source/'records.jsonl').read_text(encoding='utf8').splitlines()]
    lookup={tuple(r[k] for k in ('topic_id','facet_id','request','q1','a1','q2','a2')):r for r in cases}
    other={}
    with f.open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            k=tuple(r[t].strip() for t in ('topic_id','facet_id','initial_request','question1','answer1','question2','answer2'))
            if k not in lookup:continue
            x=lookup[k];i=x['id'];j='clariq-'+r['Unnamed: 0']
            if i==j:continue
            assert i not in other and x['q3'] and x['a3']
            other[i]={'alternate_id':j,'q3':r['question3'].strip(),'a3':r['answer3'].strip()}
            assert other[i]['a3'] and other[i]['q3'] and other[i]['a3']!=x['a3']
    assert len(other)==30
    print(json.dumps(other,ensure_ascii=True,sort_keys=True))
if __name__=='__main__':extract(Path(sys.argv[1]))
