"""Exploratory sensitivity to duplicate masked prompts: reuse either paired output."""
import argparse
import copy
import json
from pathlib import Path
from analyze import analyze

FIELDS=('p0','p1','p2','ask','direct','placebo','reply1','reply2')

def run(rows):
    index={(str(r['source_id']),tuple(r['candidate_years']),r['dataset']):r for r in rows}
    out={}
    for donor in ('situated','situated_counterfactual'):
        rewritten=[]
        for r in rows:
            k=(str(r['source_id']),tuple(r['candidate_years']),donor)
            source=index[k]; q=copy.deepcopy(r)
            for field in FIELDS: q[field]=source[field]
            rewritten.append(q)
        out[donor]=analyze(rewritten)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    result={}
    for path in a.inputs:
        with path.open(encoding='utf8') as f: rows=[json.loads(line) for line in f if line.strip()]
        if any(r['evidence']!='masked' for r in rows): raise ValueError('masked only')
        result[rows[0]['model']]=run(rows)
    with a.output.open('x',encoding='utf8') as f: json.dump(result,f,indent=2,allow_nan=False)
if __name__=='__main__': main()
