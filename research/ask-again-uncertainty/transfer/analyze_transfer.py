"""Independent, strict analysis of MultiWOZ transfer predictions only."""
import collections
import hashlib
import importlib.util
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('study_analysis', PROJECT/'analysis/analyze.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_metrics(row):
    m = study.metrics(row)
    x, y = float(row['p1']), float(row['p2'])
    m['V'] = 0.0 if (x-.5)*(y-.5) >= 0 else min(abs(x-.5), abs(y-.5))
    m['S'] = m['V'] + m['R']
    return m


def analyze(rows, cluster_of, draws=5000, seed=20261224):
    groups = collections.defaultdict(list)
    ms = []
    for row in rows:
        m = stable_metrics(row)
        ms.append(m)
        groups[cluster_of[row['dialogue_id']]].append(m)
    keys = sorted(groups)
    rng = random.Random(seed)
    diffs = []
    for _ in range(draws):
        sample = [m for _ in keys for m in groups[rng.choice(keys)]]
        diffs.append(study.allocation(sample, 'S') - study.allocation(sample, 'JS'))
    summary = {k: study.mean([m[k] for m in ms]) for k in ('AD','AP','AT','G','G_direct','G_turn','G_align','wrong_to_correct','correct_to_wrong')}
    summary.update(n_states=len(rows), n_clusters=len(groups), bootstrap=draws, seed=seed,
                   S_value=study.allocation(ms,'S'), JS_value=study.allocation(ms,'JS'),
                   S_minus_JS=study.allocation(ms,'S')-study.allocation(ms,'JS'),
                   ci95=[study.percentile(diffs,.025),study.percentile(diffs,.975)])
    for score in ('S', 'JS'):
        weights = study.weights([m[score] for m in ms], .5)
        summary[score+'_fractional_cutoff_states'] = sum(0 < w < 1 for w in weights)
    for field in ('direct','placebo','reply1','reply2'):
        # Case-insensitive NFKC/whitespace normalized substring, not exact-name-only.
        summary[field+'_contains_candidate_name'] = sum(any(study.normalize(n) in study.normalize(r[field]) for n in r['candidate_names']) for r in rows)
        summary[field+'_eos_missing'] = sum(not r[field+'_eos_seen'] for r in rows)
    return summary


def main():
    reference = {r['source_id']:r for r in json.loads((HERE/'multiwoz_transfer.json').read_text(encoding='utf-8'))}
    base = ROOT/'pipeline/pretoken-steering/reclarification/followup_audit'
    originals = {}
    for name in ('hybrid-balanced-cases.json','supplement-hybrid.json'):
        for row in json.loads((base/name).read_text(encoding='utf-8')): originals[row['id']] = row
    transcripts = {}
    for row in reference.values():
        key = tuple(study.normalize(x) for x in originals[row['source_id']]['raw_turns'])
        previous = transcripts.setdefault(row['dialogue_id'],key)
        assert previous == key
    by_text = collections.defaultdict(set)
    for dialogue,text in transcripts.items(): by_text[text].add(dialogue)
    cluster_of = {d:min(ids) for ids in by_text.values() for d in ids}
    keep_ids = set(cluster_of.values())
    runs = sorted((PROJECT/'experiments/results').glob('catalogue-*-full-study-*/*.jsonl'))
    assert len(runs)==2, runs
    result = dict(normalization='Unicode NFKC, casefold, collapse whitespace; exact match; questions count incorrect',
                  echo_definition='normalized candidate name appears as a substring in generated text',
                  transfer_dataset_sha256=digest(HERE/'multiwoz_transfer.json'),
                  metrics_dependency_sha256=digest(PROJECT/'analysis/analyze.py'),
                  dialogue_ids=len(transcripts), normalized_transcript_clusters=len(by_text),
                  duplicate_dialogue_groups=[sorted(ids) for ids in by_text.values() if len(ids)>1], arms=[])
    for path in runs:
        rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
        assert len(rows)==len(reference)==len({r['source_id'] for r in rows})
        for r in rows:
            ref=reference[r['source_id']]
            for field in ('dialogue_id','candidate_names','answers','vocabulary','different','target','domain'):
                assert r[field]==ref[field], (r['source_id'],field)
        identity={d:d for d in transcripts}
        dedup=[r for r in rows if r['dialogue_id'] in keep_ids]
        arm = dict(model=rows[0]['model'], input=str(path.relative_to(PROJECT)), sha256=digest(path),
                   primary=analyze(rows,identity), merged_duplicate_transcript_clusters=analyze(rows,cluster_of),
                   deduplicated_dialogue_sensitivity=analyze(dedup,identity))
        # Examples are selected by transparent error type, not by desired direction.
        examples=[]
        predicates = [
            ('name_echo_direct', lambda r,m: any(study.normalize(n) in study.normalize(r['direct']) for n in r['candidate_names'])),
            ('placebo_wrong_truthful_improves', lambda r,m: m['G']>0),
            ('truthful_worsens', lambda r,m: m['G']<0),
            ('same_answer_recovered', lambda r,m: not r['different'] and m['G']>0),
            ('truthful_unresolved_error', lambda r,m: m['AT']<1),
        ]
        for category,pred in predicates:
            item=next(((r,stable_metrics(r)) for r in rows if pred(r,stable_metrics(r))),None)
            if item:
                r,m=item
                examples.append(dict(category=category,source_id=r['source_id'],domain=r['domain'],target=r['target'],
                                     names=r['candidate_names'],answers=r['answers'],direct=r['direct'],placebo=r['placebo'],
                                     reply1=r['reply1'],reply2=r['reply2'],G=m['G'],G_align=m['G_align']))
        arm['examples']=examples
        result['arms'].append(arm)
    target=HERE/'transfer_analysis_final.json'
    with target.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
