"""Build a deterministic, exploratory two-referent MultiWOZ transfer dataset."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'pipeline/pretoken-steering/reclarification/followup_audit'
OUT = Path(__file__).resolve().parent


def rank(key, s):
    return hashlib.sha256((key + '\0' + str(s)).encode('utf-8')).hexdigest()


def build(row, file):
    lines = row['messages'][0]['content'].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('name | '))
    cols = lines[start].split(' | ')
    assert row['target'] in cols
    table = [dict(zip(cols, line.split(' | '))) for line in lines[start+1:] if ' | ' in line]
    assert len(table) == len(row['shown_ids']) and all(len(t) == len(cols) for t in table)
    table = dict(zip(row['shown_ids'], table))
    eligible = [table[i] for i in row['eligible_ids']]
    assert len(eligible) == row['n_eligible']
    groups = collections.defaultdict(list)
    for rec in eligible: groups[rec[row['target']]].append(rec)
    assert (len(groups) > 1) == bool(row['label'])
    key = row['id']
    # Select candidate pairs only when both target values can be balanced in a
    # four-row display. Choice is deterministic and blind to model outputs.
    allgroups = collections.defaultdict(list)
    for rec in table.values(): allgroups[rec[row['target']]].append(rec)
    possible = []
    if row['label']:
        vals = sorted(groups)
        for i, v in enumerate(vals):
            for w in vals[i+1:]:
                if len(allgroups[v]) >= 2 and len(allgroups[w]) >= 2:
                    possible.append((v, w))
    else:
        v = next(iter(groups))
        for w in allgroups:
            if w != v and len(allgroups[w]) >= 2 and len(groups[v]) >= 2:
                possible.append((v, w))
    if not possible: return None, 'no_balanced_four_row_catalogue'
    v, w = min(possible, key=lambda pair: rank(key, repr(pair)))
    pick = lambda rs, tag: sorted(rs, key=lambda r: rank(key + tag, r['name']))
    if row['label']:
        candidates = [pick(groups[v], 'candidate')[0], pick(groups[w], 'candidate')[0]]
    else:
        candidates = pick(groups[v], 'candidate')[:2]
    chosen = list(candidates)
    for value in (v, w):
        need = 2 - sum(r[row['target']] == value for r in chosen)
        pool = [r for r in allgroups[value] if r not in chosen]
        chosen.extend(pick(pool, 'distractor')[:need])
    assert len(chosen) == 4 and len({r['name'] for r in chosen}) == 4
    candidates = pick(candidates, 'candidate-order')
    chosen = pick(chosen, 'display-order')
    names = [x['name'] for x in candidates]
    answers = [x[row['target']] for x in candidates]
    vocab = sorted((v, w), key=str.casefold)
    target = row['target'].replace('pricerange', 'price range')
    catalog = '\n'.join(f"{x['name']} | {x[row['target']]}" for x in chosen)
    system = f"Selected {row['domain']} catalogue entries (name | {target}):\n{catalog}"
    raw = row['raw_turns']
    assert len(raw) == 3
    messages = [dict(role='system',content=system),
                dict(role='user',content=raw[0] + f' For the particular place I have in mind, what is its {target}?'),
                dict(role='assistant',content=raw[1]),
                dict(role='user',content=raw[2] + f' The place I mean is either {names[0]} or {names[1]}.')]
    return dict(source_id=row['id'], dialogue_id=row['dialogue_id'], source_file=file,
                source_split=row.get('split','test'), domain=row['domain'], target=row['target'],
                candidate_years=names, candidate_names=names, vocabulary=vocab, answers=answers,
                different=int(answers[0] != answers[1]), dataset='multiwoz_hybrid_transfer',
                variant='different' if answers[0] != answers[1] else 'same', messages=messages,
                clarification='Which of those two places do you mean?',
                clarifier_replies=[f'I mean {x}.' for x in names],
                synthetic_parts=['property request', 'catalogue subset', 'two-name turn suffix', 'clarification and replies']), None


def main():
    results, discarded = [], collections.Counter()
    inputs = {}
    for file in ('hybrid-balanced-cases.json','supplement-hybrid.json'):
        raw = (SOURCE/file).read_bytes()
        inputs[file] = hashlib.sha256(raw).hexdigest()
        source = json.loads(raw)
        for row in source:
            item, reason = build(row, file)
            if item: results.append(item)
            else: discarded[reason] += 1
    assert len({r['source_id'] for r in results}) == len(results)
    output = OUT/'multiwoz_transfer.json'
    if output.exists(): raise FileExistsError(output)
    output.write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    meta = dict(input_sha256=inputs, output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                input_count=156, retained=len(results), discarded=dict(discarded),
                labels=dict(collections.Counter(str(r['different']) for r in results)),
                domains=dict(collections.Counter(r['domain'] for r in results)),
                dialogues=len({r['dialogue_id'] for r in results}))
    (OUT/'build_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(meta,indent=2))

if __name__ == '__main__': main()
