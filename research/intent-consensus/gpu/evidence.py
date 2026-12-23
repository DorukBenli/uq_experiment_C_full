"""Judge whether the given conversation establishes the reader's leading intent."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import platform
import time

MODELS = {
    'qwen': ('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28'),
    'llama': ('unsloth/Meta-Llama-3.1-8B-Instruct', 'a2856192dd7c25b842431f39c179a6c2c2f627d1')
}
RECORD_SHA = '7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'


def visible(row, turn):
    assert turn in (2, 3)
    return dict(request=row['request'], dialogue=[(row[f'q{i}'], row[f'a{i}']) for i in range(1, turn)],
                goals=[v['text'] for v in row['options']])


def prompt(context, index, rev):
    assert set(context) == {'request', 'dialogue', 'goals'}
    goals = context['goals']
    assert 0 <= index < len(goals)
    conversation = 'User: ' + context['request']
    for question, answer in context['dialogue']:
        conversation += '\nAssistant: ' + question + '\nUser: ' + answer
    menu = '\n'.join('- ' + g for g in (goals[::-1] if rev else goals))
    actions = ['Sufficient', 'Insufficient']
    if rev:
        actions.reverse()
    text = (
        'Decide whether the user has given enough evidence to distinguish the proposed goal from all the other possible goals. '
        'The proposal is a hypothesis and may be wrong. An assistant question alone is not evidence of what the user wants. '
        'Use Sufficient only if the user’s words, including replies in context, identify the proposed goal over the alternatives. '
        'Use Insufficient if the user favors another goal, or if multiple goals are still plausible. '
        'Reply with the letter of your judgment only.\n\n'
        + conversation + '\n\nPossible goals:\n' + menu + '\n\nProposed goal: ' + goals[index]
        + f'\n\nA. {actions[0]}\nB. {actions[1]}\n\nJudgment:'
    )
    return text, actions.index('Insufficient')


def examples(rows, selectors, model, pilot):
    for turn in (2, 3):
        eligible = [r for r in rows if turn == 2 or (r['q3'].strip() and r['a3'].strip())]
        indices = selectors[model+str(turn)]
        assert len(indices) == len(eligible) == (450 if turn == 2 else 449)
        for r, idx in zip(eligible[:3] if pilot else eligible, indices):
            for rev in (False, True):
                msg, action = prompt(visible(r, turn), int(idx), rev)
                yield {'id':r['id'], 'turn':turn, 'reverse':rev, 'choice':int(idx), 'i':action,
                       'prompt_hash':sha256(msg.encode()).hexdigest()}, msg


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=MODELS, required=True)
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--choices', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    assert not a.out.exists()
    raw = a.records.read_bytes()
    assert sha256(raw).hexdigest() == RECORD_SHA
    rows = list(map(json.loads, raw.splitlines()))
    indices = a.choices.read_bytes()
    jobs = list(examples(rows, json.loads(indices), a.model, a.pilot))
    assert len(jobs) == (12 if a.pilot else 1798)
    name, rev = MODELS[a.model]
    start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(name, revision=rev, padding_side='left')
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, torch_dtype=torch.bfloat16,
                                                 device_map={'':'cuda'}).eval()
    ids = [sorted({v[0] for v in (tok.encode(s, add_special_tokens=False) for s in (k,' '+k)) if len(v)==1})
           for k in ('A','B')]
    assert all(ids) and set(ids[0]).isdisjoint(ids[1])
    meta = dict(model=name, checkpoint=rev, pilot=a.pilot, python=platform.python_version(),
                torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0), batch=64, dtype=str(next(model.parameters()).dtype),
                ids=ids, records=RECORD_SHA, choices=sha256(indices).hexdigest(),
                script=sha256(Path(__file__).read_bytes()).hexdigest())
    print(json.dumps(meta), flush=True)
    with a.out.open('x', encoding='utf8', newline='\n') as f, torch.inference_mode():
        for pos in range(0,len(jobs),64):
            group = jobs[pos:pos+64]
            chats = [tok.apply_chat_template([{'role':'user','content':s}], tokenize=False, add_generation_prompt=True)
                     for r,s in group]
            enc = tok(chats, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
            last = model.model(**enc,use_cache=False).last_hidden_state[:,-1]
            logits = model.get_output_embeddings()(last).float()
            score = torch.stack([torch.logsumexp(logits[:,ix], dim=-1) for ix in ids],dim=1)
            mass = torch.logsumexp(score, dim=1)-torch.logsumexp(logits, dim=1)
            for (row,_), ab, lm in zip(group,score.tolist(),mass.tolist()):
                f.write(json.dumps(dict(row,ab=ab,logmass=lm),allow_nan=False)+'\n')
            print(pos+len(group),round(time.monotonic()-start,3),flush=True)
    print('Peak allocated GiB', torch.cuda.max_memory_allocated()/2**30, flush=True)


if __name__ == '__main__':
    main()
