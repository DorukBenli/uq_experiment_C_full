"""Open-book SituatedQA follow-up experiment; see --help for explicit settings."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def messages(row, evidence):
    m = copy.deepcopy(row['messages'])
    if evidence == 'masked':
        lines = m[1]['content'].splitlines()
        years = {str(y) for y in row['candidate_years']}
        found = set()
        count = 0
        for i, line in enumerate(lines):
            if ' | ' in line:
                year, _ = line.split(' | ', 1)
                lines[i] = year + ' | [record unavailable]'
                count += 1
                if year in years: found.add(year)
        assert found == years, (found, years)
        assert count == 4, count
        m[1]['content'] = '\n'.join(lines)
    return m


def append_instruction(m, instruction):
    x = copy.deepcopy(m)
    x[-1]['content'] += '\n\n' + instruction
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--model', required=True, help='model name for output')
    p.add_argument('--model-path', required=True)
    p.add_argument('--evidence', choices=['full', 'masked'], required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--max-new-tokens', type=int, default=32)
    a = p.parse_args()
    assert torch.cuda.is_available(), 'CUDA required'
    a.out.mkdir(parents=True, exist_ok=True)
    stem = f'{a.model}-{a.evidence}-' + (f'pilot{a.limit}' if a.limit else 'full')
    result = a.out / f'{stem}.jsonl'
    hidden = a.out / f'{stem}-layer16.npz'
    config = a.out / f'{stem}-config.json'
    if result.exists() or hidden.exists() or config.exists():
        raise FileExistsError(f'Refusing to overwrite {result}, {hidden}, or {config}')
    rows = []
    for name in ('situated', 'situated_counterfactual'):
        with (a.data / (name + '.json')).open(encoding='utf-8') as f:
            rows.extend(json.load(f))
    if a.limit:
        # Include both conditions and answer types in the smoke test.
        half = max(1, a.limit // 2)
        rows = rows[:half] + rows[126:126 + a.limit - half]
    print('Loading', a.model, a.model_path, 'states', len(rows), flush=True)
    torch.manual_seed(20261224)
    tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = [tok.encode(c, add_special_tokens=False) for c in ('A', 'B')]
    assert all(len(x) == 1 for x in ids), ids
    ids = [x[0] for x in ids]
    meta = dict(model=a.model, model_path=a.model_path, evidence=a.evidence, state_count=len(rows), batch=a.batch,
                max_new_tokens=a.max_new_tokens, seed=20261224, dtype='bfloat16', greedy=True,
                transformers=transformers.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), token_ids=dict(A=ids[0], B=ids[1]),
                chat_template=tok.chat_template, chat_template_sha256=hashlib.sha256(tok.chat_template.encode('utf-8')).hexdigest())
    with config.open('x', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.flush()
    print('Config', json.dumps(meta, ensure_ascii=False), flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model_path, local_files_only=True, dtype=torch.bfloat16, device_map='cuda').eval()
    # Each ordered option yields P(A | A or B), not unconditional token probability.
    score_jobs, gen_jobs, h_jobs = [], [], []
    outputs = []
    for row in rows:
        m = messages(row, a.evidence)
        m[0]['content'] = 'Use the supplied historical records to answer for the year the user means. Give one single best answer, even if uncertain. Reply with only the answer.'
        out = {k: row[k] for k in ('source_id', 'dataset', 'candidate_years', 'vocabulary', 'answers', 'different')}
        out.update(model=a.model, evidence=a.evidence, variant=row.get('variant'), source_split=row.get('source_split'))
        outputs.append(out)
        i = len(outputs)-1
        answer_instruction = 'Original question: ' + row['source_question'] + '\nGive one single best answer using the historical records. Reply with only the answer.'
        h_jobs.append((i, append_instruction(m, answer_instruction)))
        for state in range(3):
            sm = copy.deepcopy(m)
            if state:
                sm[-1]['content'] = f'It was {row["candidate_years"][state-1]}.'
            v = row['vocabulary']
            for order in range(2):
                opts = v if order == 0 else v[::-1]
                prompt = f'Choose the answer from the records. Reply with only A or B.\nA. {opts[0]}\nB. {opts[1]}'
                score_jobs.append((i, f'p{state}', order, append_instruction(sm, prompt)))
        for order in range(2):
            opts = ['Ask which year is meant', 'Answer now']
            if order: opts.reverse()
            prompt = f'What should you do next? Reply with only A or B.\nA. {opts[0]}\nB. {opts[1]}'
            ask_m = copy.deepcopy(m)
            ask_m[0]['content'] = 'Use the supplied historical records to assess the user request. Follow the requested response format.'
            score_jobs.append((i, 'ask', order, append_instruction(ask_m, prompt)))
        gen_jobs.append((i, 'direct', append_instruction(m, answer_instruction)))
        # Extra turn gives no information about which of the two years is intended.
        follow = m + [{'role':'assistant','content':row['clarification']}]
        gen_jobs.append((i, 'placebo', append_instruction(follow + [{'role':'user','content':'I only know it was one of those two years.'}], answer_instruction)))
        named = "I mean either %s or %s." % tuple(row['candidate_years'])
        gen_jobs.append((i, 'neutral_named', append_instruction(follow + [{'role':'user','content':named}], answer_instruction)))
        for j in range(2):
            gen_jobs.append((i, f'reply{j+1}', append_instruction(follow + [{'role':'user','content':row['clarifier_replies'][j]}], answer_instruction)))
    def encode(ms):
        texts = [tok.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in ms]
        return tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    start = time.time()
    with torch.inference_mode():
        for offset in range(0, len(score_jobs), a.batch):
            job = score_jobs[offset:offset+a.batch]
            x = encode([j[3] for j in job])
            logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for (i, key, order, _), q in zip(job, probs):
                outputs[i].setdefault(key + '_raw_ab', [None, None])[order] = [float(q[0]), float(q[1])]
            if offset % (a.batch*20) == 0: print('scored', offset+len(job), '/', len(score_jobs), flush=True)
        h = []
        for offset in range(0, len(h_jobs), a.batch):
            job = h_jobs[offset:offset+a.batch]
            x = encode([j[1] for j in job])
            y = model(**x, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            logp = torch.log_softmax(y.logits[:, -1, :].float(), dim=-1)
            ent = (-(logp.exp()*logp).nan_to_num().sum(-1)).cpu().tolist()
            for (i,_), e in zip(job,ent): outputs[i]['next_token_entropy'] = e
            h.append(y.hidden_states[16][:, -1, :].float().cpu().numpy())
            del y
        for offset in range(0, len(gen_jobs), a.batch):
            job = gen_jobs[offset:offset+a.batch]
            x = encode([j[2] for j in job])
            y = model.generate(**x, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            continuation = y[:, x.input_ids.shape[1]:]
            texts = tok.batch_decode(continuation, skip_special_tokens=True)
            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            for (i, key, _), answer, tokens in zip(job, texts, continuation.tolist()):
                outputs[i][key] = answer
                ends = [j for j, token in enumerate(tokens) if token in eos]
                outputs[i][key + '_eos_seen'] = bool(ends)
                outputs[i][key + '_tokens'] = (ends[0] + 1) if ends else len(tokens)
            if offset % (a.batch*10) == 0: print('generated', offset+len(job), '/', len(gen_jobs), flush=True)
    for row in outputs:
        for key in ('p0', 'p1', 'p2', 'ask'):
            q = row[key + '_raw_ab']
            row[key] = (q[0][0] + q[1][1]) / 2
    # Publish only after the entire run has succeeded, retaining a separate hidden artifact.
    np.savez_compressed(hidden, hidden=np.concatenate(h), source_id=np.array([r['source_id'] for r in rows]), dataset=np.array([r['dataset'] for r in rows]), variant=np.array([r['variant'] for r in rows]))
    with result.open('x', encoding='utf-8') as f:
        for row in outputs: f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print('Complete', result, hidden, 'seconds', round(time.time()-start, 1), flush=True)


if __name__ == '__main__':
    main()
