"""Generate a disjoint paired SituatedQA cohort; no inference is run."""
import argparse
import collections
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ORIGINAL=ROOT/'pipeline/pretoken-steering/reclarification/followup_situated'
spec=importlib.util.spec_from_file_location('original_situated_build',ORIGINAL/'build.py')
old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=HERE/'source')
    parser.add_argument('--out',type=Path,default=HERE)
    a=parser.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    paths=[a.out/name for name in ('situated.json','situated_counterfactual.json','manifest.json')]
    if any(p.exists() for p in paths): raise FileExistsError('Refusing to overwrite output')
    original=json.loads((ORIGINAL/'situated.json').read_text(encoding='utf-8'))
    original_ids={r['source_id'] for r in original}
    original_questions={old.norm(r['source_question']) for r in original}
    assert len(original_ids)==len(original_questions)==63
    seen_ids=set(original_ids)|set(old.EXCLUDE)
    seen_questions=set(original_questions)
    rows=[]; coverage={}
    for split in ('test','dev','train'):
        items=old.load(a.source,split)
        grouped=collections.defaultdict(list)
        for r in items: grouped[str(r['id'])].append(r)
        counts=collections.Counter(official_rows=len(items),official_ids=len(grouped))
        for qid,values in sorted(grouped.items()):
            if qid in old.EXCLUDE: counts['excluded_id']+=1; continue
            if qid in seen_ids: counts['prior_or_duplicate_id']+=1; continue
            annotated=[r for r in values if r['date_type']=='sampled_year' and r['date'].isdigit()]
            if not annotated: continue
            counts['sampled_year_ids']+=1
            questions={r['question'] for r in annotated}
            if len(questions)!=1: counts['multiple_question_texts']+=1; continue
            question=next(iter(questions))
            if old.norm(question) in seen_questions: counts['prior_or_duplicate_normalized_question']+=1; continue
            buckets=collections.defaultdict(list)
            for r in annotated: buckets[int(r['date'])].extend(x for x in r['answer'] if x.strip())
            mapping={y:min(v,key=lambda s:(len(s),s)) for y,v in buckets.items() if len({old.norm(x) for x in v})==1}
            classes=collections.Counter(old.norm(v) for v in mapping.values())
            if len(classes)!=2: continue
            counts['exactly_two_answer_classes']+=1
            if min(classes.values())<2: continue
            counts['both_classes_at_least_two_years']+=1
            options=[(x,y,z) for x,y,z in itertools.permutations(sorted(mapping),3)
                     if old.norm(mapping[x])==old.norm(mapping[y])!=old.norm(mapping[z])
                     and all(old.norm(str(t)) not in classes for t in (x,y,z))]
            if not options: counts['candidate_year_in_menu_no_valid_triple']+=1; continue
            counts['valid_triples']+=1
            result=old.question_pair(split,qid,question,mapping,options)
            assert len(result)==2 and (result[0]['different'],result[1]['different'])==(0,1)
            for r in result:
                assert not ({old.norm(str(y)) for y in r['candidate_years']} & {old.norm(x) for x in r['vocabulary']})
            rows.extend(result)
            seen_ids.add(qid); seen_questions.add(old.norm(question))
        counts['retained_questions']=sum(r['source_split']==split for r in rows)//2
        counts['retained_states']=2*counts['retained_questions']
        coverage[split]=dict(counts)
    control=old.counterfactual(rows)
    for path,data in zip(paths[:2],[rows,control]):
        with path.open('x',encoding='utf-8',newline='\n') as f: json.dump(data,f,ensure_ascii=False,indent=2); f.write('\n')
    manifest={'source':old.REPO,'revision':old.REVISION,'source_lf_sha256':old.SHA,
              'license':'CC-BY-SA-4.0','attribution':'Michael J. Q. Zhang and Eunsol Choi, SituatedQA',
              'license_url':old.LICENSE_URL,'original_builder_sha256':digest(ORIGINAL/'build.py'),
              'original_data_sha256':digest(ORIGINAL/'situated.json'),'original_exclusion_ids':old.EXCLUDE,
              'coverage':coverage,'questions':len(rows)//2,'states_per_file':len(rows),
              'dataset_sha256':{p.name:digest(p) for p in paths[:2]},
              'chronology_rule':{p.name:sum(old.chronology_score(r)==r['different'] for r in data) for p,data in zip(paths[:2],[rows,control])},
              'scope':'correctness is defined by displayed source and counterfactual records, not independent historical verification',
              'selection':'original algorithm with equal-gap restriction removed; exclude original ids/questions and original EXCLUDE ids; require candidate years distinct from menu strings'}
    with paths[2].open('x',encoding='utf-8',newline='\n') as f: json.dump(manifest,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps(manifest,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
