"""Third-exchange channel and observed endpoint; no hypothetical endpoint reader."""
import argparse, hashlib, json, platform, string, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
MODELS={'qwen':('Qwen/Qwen2.5-7B-Instruct','a09a35458c702b33eeacc393d103063234e8bc28'),'llama':('unsloth/Meta-Llama-3.1-8B-Instruct','a2856192dd7c25b842431f39c179a6c2c2f627d1')}
CATEGORIES={'yes':'Yes or an affirmative reply','no':'No or a negative reply','other':'Another contentful, nonbinary reply'}
def redacted(row):
    return {k:row[k] for k in ('request','q1','a1','q2','a2','q3')}
def history(r):
    return (f"User request: {r['request']}\nPrevious clarification question: {r['q1']}\nUser reply: {r['a1']}"
            f"\nNext clarification question: {r['q2']}\nUser reply to next question: {r['a2']}\nNext clarification question: {r['q3']}")
def channel_prompt(context, option_text, reverse):
    order=list(CATEGORIES)
    if reverse: order.reverse()
    choices='\n'.join(f'{letter}. {CATEGORIES[key]}' for letter,key in zip('ABC',order))
    text=('Imagine the user has the following specific information need. Predict what kind of reply they would give to the next clarification question. Choose the single best category and respond with only its letter.\n\n'
          +history(context)+f'\nHypothetical specific information need: {option_text}\n\nReply categories:\n{choices}\n\nAnswer:')
    return text,order
def post_prompt(context, answer, options, reverse):
    opts=list(options)
    if reverse: opts.reverse()
    letters=list(string.ascii_uppercase[:len(opts)])
    listing='\n'.join(f"{letter}. {o['text']}" for letter,o in zip(letters,opts))
    text=('Select the option that best matches what the user is looking for, using only the information shown. '
          'Respond with only the option letter.\n\n'+history(context)+f'\nUser reply to next question: {answer}\n\nOptions:\n{listing}\n\nAnswer:')
    return text,[str(o['id']) for o in opts]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--model',required=True,choices=MODELS); p.add_argument('--limit',type=int); p.add_argument('--batch-size',type=int,default=64); args=p.parse_args()
    raw=open(args.input,'rb').read(); allrows=[json.loads(x) for x in raw.splitlines() if x.strip()]
    rows=[r for r in allrows if isinstance(r.get('q3'),str) and r['q3'].strip() and isinstance(r.get('a3'),str) and r['a3'].strip()]
    if args.limit is not None: rows=rows[:args.limit]
    assert rows and len({str(r['id']) for r in rows})==len(rows)
    for r in rows:
        assert 2<=len(r['options'])<=26 and len({str(o['id']) for o in r['options']})==len(r['options'])
    repo,revision=MODELS[args.model]; start=time.time()
    tok=AutoTokenizer.from_pretrained(repo,revision=revision,padding_side='left'); tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(repo,revision=revision,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval()
    ids={}
    for c in string.ascii_uppercase:
        variants=[tok.encode(v,add_special_tokens=False) for v in (c,' '+c)]
        ids[c]=sorted({v[0] for v in variants if len(v)==1})
    assert all(ids.values()) and len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
    meta={'model':repo,'revision':revision,'input_sha256':hashlib.sha256(raw).hexdigest(),'script_sha256':hashlib.sha256(open(__file__,'rb').read()).hexdigest(),'device':str(next(model.parameters()).device),'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,'batch_size':args.batch_size,'letter_token_ids':ids,'input_rows':len(allrows),'eligible_rows':sum(bool(isinstance(r.get('q3'),str) and r['q3'].strip() and isinstance(r.get('a3'),str) and r['a3'].strip()) for r in allrows)}
    jobs=[]
    for r in rows:
        ctx=redacted(r)
        for index,o in enumerate(r['options']):
            for rev in (False,True):
                prompt,order=channel_prompt(ctx,o['text'],rev); jobs.append((str(r['id']),'channel',index,rev,prompt,order))
        for rev in (False,True):
            prompt,order=post_prompt(ctx,r['a3'],r['options'],rev); jobs.append((str(r['id']),'post',None,rev,prompt,order))
    prompt_hashes={str(r['id']):hashlib.sha256() for r in rows}
    for j in jobs:
        prompt_hashes[j[0]].update(j[4].encode()+b'\0')
    scored={}
    for n in range(0,len(jobs),args.batch_size):
        batch=jobs[n:n+args.batch_size]; texts=[tok.apply_chat_template([{'role':'user','content':j[4]}],tokenize=False,add_generation_prompt=True) for j in batch]
        enc=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to(next(model.parameters()).device)
        with torch.inference_mode():
            h=model.model(**enc,use_cache=False).last_hidden_state[:,-1]; logits=model.get_output_embeddings()(h).float()
            grouped=torch.stack([torch.logsumexp(logits[:,ids[c]],1) for c in string.ascii_uppercase],1)
            for i,j in enumerate(batch):
                probs=grouped[i,:len(j[5])].softmax(-1).cpu().tolist(); scored[j[:4]]=dict(zip(j[5],probs))
        print(f'{min(n+len(batch),len(jobs))}/{len(jobs)} elapsed={time.time()-start:.1f}',flush=True)
    with open(args.output,'x',encoding='utf-8',newline='\n') as out:
        for r in rows:
            rid=str(r['id']); channel=[]
            for i in range(len(r['options'])):
                channel.append([[scored[(rid,'channel',i,rev)][c] for c in ('yes','no','other')] for rev in (False,True)])
            f=scored[(rid,'post',None,False)]; rev=scored[(rid,'post',None,True)]
            post={'forward':f,'reverse':rev,'mean_probs':{str(o['id']):(f[str(o['id'])]+rev[str(o['id'])])/2 for o in r['options']}}
            out.write(json.dumps({'id':rid,'channel':channel,'post':post,'meta':meta,'prompts_sha256':prompt_hashes[rid].hexdigest()},ensure_ascii=False)+'\n')
if __name__=='__main__': main()
