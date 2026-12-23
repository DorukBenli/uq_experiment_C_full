"""Frozen hypothetical-intent reply channel; JSONL inputs contain only pre-reply fields."""
import argparse, hashlib, json, platform, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
MODELS = {'qwen': ('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28'), 'llama': ('unsloth/Meta-Llama-3.1-8B-Instruct', 'a2856192dd7c25b842431f39c179a6c2c2f627d1')}
CATEGORIES = {'yes': 'Yes or an affirmative reply', 'no': 'No or a negative reply', 'other': 'Another contentful, nonbinary reply'}
def prompt(row, option, reverse):
    order = list(CATEGORIES)
    if reverse: order.reverse()
    choices = '\n'.join(f'{letter}. {CATEGORIES[key]}' for letter, key in zip('ABC', order))
    text = ('Imagine the user has the following specific information need. Predict what kind of reply they would give to the next clarification question. Choose the single best category and respond with only its letter.\n\n'
            f"User request: {row['request']}\nPrevious clarification question: {row['q1']}\nUser reply: {row['a1']}\nNext clarification question: {row['q2']}\nHypothetical specific information need: {option['text']}\n\nReply categories:\n{choices}\n\nAnswer:")
    return text, order

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--output', required=True); ap.add_argument('--model', required=True, choices=MODELS); ap.add_argument('--limit', type=int); ap.add_argument('--batch-size', type=int, default=8); args=ap.parse_args()
    raw=open(args.input,'rb').read(); rows=[json.loads(x) for x in raw.splitlines() if x.strip()]
    if args.limit is not None: rows=rows[:args.limit]
    assert len({str(x['id']) for x in rows}) == len(rows)
    for r in rows:
        assert set(r) <= {'id','request','q1','a1','q2','options'}, 'Input must be sanitized'
        assert len({str(o['id']) for o in r['options']}) == len(r['options'])
    repo,rev=MODELS[args.model]; start=time.time()
    tok=AutoTokenizer.from_pretrained(repo,revision=rev,padding_side='left'); tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(repo,revision=rev,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval()
    ids={c:sorted({x[0] for s in (c,' '+c) if len(x:=tok.encode(s,add_special_tokens=False))==1}) for c in 'ABC'}
    assert all(ids.values()) and len(set(sum(ids.values(),[]))) == sum(map(len,ids.values()))
    meta={'model':repo,'revision':rev,'input_sha256':hashlib.sha256(raw).hexdigest(),'script_sha256':hashlib.sha256(open(__file__,'rb').read()).hexdigest(),'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','letter_token_ids':ids,'batch_size':args.batch_size}
    jobs=[]
    for row in rows:
        for o in row['options']:
            for revflag in (False,True):
                p,order=prompt(row,o,revflag); jobs.append((str(row['id']),str(o['id']),revflag,p,order))
    output=[]
    for n in range(0,len(jobs),args.batch_size):
        batch=jobs[n:n+args.batch_size]; messages=[[{'role':'user','content':j[3]}] for j in batch]
        texts=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
        enc=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            h=model.model(**enc,use_cache=False).last_hidden_state[:,-1]; logits=model.get_output_embeddings()(h).float()
            group=torch.stack([torch.logsumexp(logits[:,ids[c]],dim=-1) for c in 'ABC'],dim=-1); probs=group.softmax(-1).cpu().tolist(); scores=group.cpu().tolist()
            masses=(group.logsumexp(-1)-logits.logsumexp(-1)).exp().cpu().tolist()
            assert all(0 < v <= 1.00001 for v in masses)
        for j,ps,ls,mass in zip(batch,probs,scores,masses):
            output.append({'menu_mass':mass,'id':j[0],'option_id':j[1],'orientation':'reverse' if j[2] else 'forward','order':j[4],'probabilities':dict(zip(j[4],ps)),'group_logits':dict(zip(j[4],ls)),'prompt_sha256':hashlib.sha256(j[3].encode()).hexdigest(),'meta':meta})
        print(f'{min(n+len(batch),len(jobs))}/{len(jobs)} elapsed={time.time()-start:.1f}',flush=True)
    with open(args.output,'x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print('menu mass min/mean',min(r['menu_mass'] for r in output),sum(r['menu_mass'] for r in output)/len(output))
    print('complete',len(output),'elapsed',time.time()-start,flush=True)
if __name__=='__main__': main()
