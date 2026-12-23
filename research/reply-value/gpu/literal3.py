"""Third-turn facet reader evaluated on literal hypothetical Yes/No answers."""
import argparse, hashlib, json, platform, string, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
MODELS={'qwen':('Qwen/Qwen2.5-7B-Instruct','a09a35458c702b33eeacc393d103063234e8bc28'),'llama':('unsloth/Meta-Llama-3.1-8B-Instruct','a2856192dd7c25b842431f39c179a6c2c2f627d1')}
def facet(row, answer, reverse):
    options=list(row['options'])
    if reverse: options.reverse()
    if not 2 <= len(options) <= 26: raise ValueError('Invalid option count')
    letters=list(string.ascii_uppercase[:len(options)])
    listing='\n'.join(f"{letter}. {o['text']}" for letter,o in zip(letters,options))
    history=(f"User request: {row['request']}\nPrevious clarification question: {row['q1']}\nUser reply: {row['a1']}"
             f"\nNext clarification question: {row['q2']}\nUser reply to next question: {row['a2']}"
             f"\nNext clarification question: {row['q3']}\nUser reply to next question: {answer}")
    prompt=('Select the option that best matches what the user is looking for, using only the information shown. '
            'Respond with only the option letter.\n\n'+history+'\n\nOptions:\n'+listing+'\n\nAnswer:')
    return prompt,letters,[str(o['id']) for o in options]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--model',required=True,choices=MODELS); p.add_argument('--limit',type=int); p.add_argument('--batch-size',type=int,default=64); args=p.parse_args()
    raw=open(args.input,'rb').read(); rows=[json.loads(x) for x in raw.splitlines() if x.strip()]
    rows=[r for r in rows if isinstance(r.get('q3'),str) and r['q3'].strip() and isinstance(r.get('a3'),str) and r['a3'].strip()]
    if args.limit is not None: rows=rows[:args.limit]
    assert len({str(r['id']) for r in rows})==len(rows)
    for r in rows:
        assert 2 <= len(r['options']) <= 26
        assert len({str(o['id']) for o in r['options']})==len(r['options'])
    repo,revision=MODELS[args.model]; start=time.time()
    tok=AutoTokenizer.from_pretrained(repo,revision=revision,padding_side='left'); tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(repo,revision=revision,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval()
    ids={}
    for letter in string.ascii_uppercase:
        variants=[tok.encode(v,add_special_tokens=False) for v in (letter,' '+letter)]
        ids[letter]=sorted({v[0] for v in variants if len(v)==1})
    assert all(ids.values()) and len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
    meta={'model':repo,'revision':revision,'input_sha256':hashlib.sha256(raw).hexdigest(),'script_sha256':hashlib.sha256(open(__file__,'rb').read()).hexdigest(),'device':str(next(model.parameters()).device),'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','torch':torch.__version__,'transformers':transformers.__version__,'python':platform.python_version(),'cuda':torch.version.cuda,'batch_size':args.batch_size,'letter_token_ids':ids}
    jobs=[(str(r['id']),answer,reverse,*facet(r,answer,reverse)) for r in rows for answer in ('Yes','No') for reverse in (False,True)]
    scored={}
    for start_idx in range(0,len(jobs),args.batch_size):
        batch=jobs[start_idx:start_idx+args.batch_size]
        texts=[tok.apply_chat_template([{'role':'user','content':j[3]}],tokenize=False,add_generation_prompt=True) for j in batch]
        enc=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to(next(model.parameters()).device)
        with torch.inference_mode():
            h=model.model(**enc,use_cache=False).last_hidden_state[:,-1]; logits=model.get_output_embeddings()(h).float()
            grouped=torch.stack([torch.logsumexp(logits[:,ids[c]],1) for c in string.ascii_uppercase],1)
            for i,j in enumerate(batch):
                probs=grouped[i,:len(j[4])].softmax(-1).cpu().tolist()
                scored[(j[0],j[1],j[2])]=dict(zip(j[5],probs))
        print(f'{min(start_idx+len(batch),len(jobs))}/{len(jobs)} elapsed={time.time()-start:.1f}',flush=True)
    with open(args.output,'x',encoding='utf-8',newline='\n') as out:
        for r in rows:
            rid=str(r['id']); record={'id':rid,'meta':meta}
            for answer in ('Yes','No'):
                f=scored[(rid,answer,False)]; rev=scored[(rid,answer,True)]
                record[answer.lower()]={'forward':f,'reverse':rev,'mean_probs':{str(o['id']):(f[str(o['id'])]+rev[str(o['id'])])/2 for o in r['options']},'prompt_sha256':{'forward':hashlib.sha256(facet(r,answer,False)[0].encode('utf-8')).hexdigest(),'reverse':hashlib.sha256(facet(r,answer,True)[0].encode('utf-8')).hexdigest()}}
            out.write(json.dumps(record,ensure_ascii=False)+'\n')
if __name__=='__main__': main()
