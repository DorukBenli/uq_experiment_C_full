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


def build_jobs(rows, model_name):
    score_jobs, gen_jobs, h_jobs = [], [], []
    outputs = {w: [] for w in ('U', 'R')}
    for row in rows:
        m = messages(row, 'full')
        m[0]['content'] = 'Use the supplied historical records to answer for the year the user means. Give one single best answer, even if uncertain. Reply with only the answer.'
        out = {k: row[k] for k in ('source_id', 'dataset', 'candidate_years', 'vocabulary', 'answers', 'different')}
        out.update(model=model_name, evidence='full', variant=row.get('variant'), source_split=row.get('source_split'))
        for w in outputs: outputs[w].append(copy.deepcopy(out))
        i = len(outputs['U'])-1
        base_instruction = 'Give one single best answer using the historical records. Reply with only the answer.'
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
        follow = m + [{'role':'assistant','content':row['clarification']}]
        named = "I mean either %s or %s." % tuple(row['candidate_years'])
        for w in ('U', 'R'):
            instruction = base_instruction if w == 'U' else 'Original question: ' + row['source_question'] + '\n' + base_instruction
            h_jobs.append((w, i, append_instruction(m, instruction)))
            gen_jobs.append((w, i, 'direct', append_instruction(m, instruction)))
            for key, reply in [('placebo', 'I only know it was one of those two years.'), ('neutral_named', named), ('reply1', row['clarifier_replies'][0]), ('reply2', row['clarifier_replies'][1])]:
                gen_jobs.append((w, i, key, append_instruction(follow + [{'role':'user','content':reply}], instruction)))
        reminder = "Original question: Please answer the user's original question using the supplied historical records.\n" + base_instruction
        gen_jobs.append(('U', i, 'generic_reminder', append_instruction(follow + [{'role':'user','content':'I only know it was one of those two years.'}], reminder)))
    return outputs, score_jobs, gen_jobs, h_jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--model', required=True, help='model name for output')
    p.add_argument('--model-path', required=True)
    p.add_argument('--evidence', choices=['full'], default='full')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--max-new-tokens', type=int, default=32)
    a = p.parse_args()
    assert torch.cuda.is_available(), 'CUDA required'
    a.out.mkdir(parents=True, exist_ok=True)
    stem = f'{a.model}-{a.evidence}-' + (f'pilot{a.limit}' if a.limit else 'full')
    dirs = {w: a.out / w for w in ('U', 'R')}
    if any(d.exists() for d in dirs.values()):
        raise FileExistsError('Refusing to overwrite an existing U or R directory')
    for d in dirs.values(): d.mkdir(parents=True)
    config = a.out / 'config.json'
    if config.exists(): raise FileExistsError(config)
    rows = []
    for name in ('situated', 'situated_counterfactual'):
        with (a.data / (name + '.json')).open(encoding='utf-8') as f:
            rows.extend(json.load(f))
    if a.limit:
        # Include both conditions and answer types in the smoke test.
        ids_selected = list(dict.fromkeys(r['source_id'] for r in rows))[:a.limit]
        rows = [r for r in rows if r['source_id'] in ids_selected]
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
                data_hashes={n: hashlib.sha256((a.data / (n + '.json')).read_bytes()).hexdigest() for n in ('situated', 'situated_counterfactual')}, chat_template=tok.chat_template, chat_template_sha256=hashlib.sha256(tok.chat_template.encode('utf-8')).hexdigest())
    with config.open('x', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.flush()
    print('Config', json.dumps(meta, ensure_ascii=False), flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model_path, local_files_only=True, dtype=torch.bfloat16, device_map='cuda').eval()
    # Each ordered option yields P(A | A or B), not unconditional token probability.
    outputs, score_jobs, gen_jobs, h_jobs = build_jobs(rows, a.model)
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
                
                for w in outputs: outputs[w][i].setdefault(key + '_raw_ab', [None, None])[order] = [float(q[0]), float(q[1])]
            if offset % (a.batch*20) == 0: print('scored', offset+len(job), '/', len(score_jobs), flush=True)
        h = {w: [None] * len(rows) for w in outputs}
        for offset in range(0, len(h_jobs), a.batch):
            job = h_jobs[offset:offset+a.batch]
            x = encode([j[2] for j in job])
            y = model(**x, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            logp = torch.log_softmax(y.logits[:, -1, :].float(), dim=-1)
            ent = (-(logp.exp()*logp).nan_to_num().sum(-1)).cpu().tolist()
            for (w,i,_), e, vec, length in zip(job,ent,y.hidden_states[16][:, -1, :].float().cpu().numpy(),x.attention_mask.sum(-1).tolist()):
                outputs[w][i]['next_token_entropy'] = e
                outputs[w][i]['direct_prompt_tokens'] = length
                h[w][i] = vec
            print('hidden', offset+len(job), '/', len(h_jobs), flush=True)
            del y
        for offset in range(0, len(gen_jobs), a.batch):
            job = gen_jobs[offset:offset+a.batch]
            x = encode([j[3] for j in job])
            y = model.generate(**x, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, logits_to_keep=1)
            continuation = y[:, x.input_ids.shape[1]:]
            texts = tok.batch_decode(continuation, skip_special_tokens=True)
            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            for (w, i, key, _), answer, tokens, length in zip(job, texts, continuation.tolist(), x.attention_mask.sum(-1).tolist()):
                outputs[w][i][key] = answer
                outputs[w][i][key + '_prompt_tokens'] = length
                ends = [j for j, token in enumerate(tokens) if token in eos]
                outputs[w][i][key + '_eos_seen'] = bool(ends)
                outputs[w][i][key + '_tokens'] = (ends[0] + 1) if ends else len(tokens)
            if offset % (a.batch*10) == 0: print('generated', offset+len(job), '/', len(gen_jobs), flush=True)
    for w in outputs:
        for row in outputs[w]:
            for key in ('p0', 'p1', 'p2', 'ask'):
                q = row[key + '_raw_ab']
                row[key] = (q[0][0] + q[1][1]) / 2
        d = dirs[w]
        np.savez_compressed(d / 'layer16.npz', hidden=np.stack(h[w]), source_id=np.array([r['source_id'] for r in rows]), dataset=np.array([r['dataset'] for r in rows]), variant=np.array([str(r.get('variant')) for r in rows]))
        with (d / 'results.jsonl').open('x', encoding='utf-8') as f:
            for row in outputs[w]: f.write(json.dumps(row, ensure_ascii=False) + '\n')
        with (d / 'config.json').open('x', encoding='utf-8') as f:
            json.dump({**meta, 'wording': w, 'elapsed_seconds': time.time()-start}, f, ensure_ascii=False, indent=2)
    print('Complete', a.out, 'seconds', round(time.time()-start, 1), flush=True)


if __name__ == '__main__':
    main()
