"""Batched local-checkpoint facet and hypothetical reply-channel inference."""
import argparse
import hashlib
import json
import math
import platform
import string
from pathlib import Path

CATS={'yes':'Yes or an affirmative reply','no':'No or a negative reply','other':'Another contentful, nonbinary reply'}
ARMS=('D_U','D_R','D_C','T_U','T_R','T_C','Y','N','Q')

def validate(rows):
    ids=set()
    for r in rows:
        if set(r)!={'id','request','q1','a1','q2','a2','options'}: raise ValueError('unexpected input fields')
        if not all(isinstance(r[k],str) and r[k].strip() for k in ('id','request','q1','a1','q2','a2')): raise ValueError('invalid text')
        if r['id'] in ids: raise ValueError('duplicate id')
        ids.add(r['id'])
        o=r['options']
        if not isinstance(o,list) or not 2<=len(o)<=26: raise ValueError('invalid options')
        if any(set(x)!={'id','text'} or not isinstance(x['id'],str) or not x['id'] or not isinstance(x['text'],str) or not x['text'].strip() for x in o): raise ValueError('invalid option')
        if len({x['id'] for x in o})!=len(o): raise ValueError('duplicate option id')
    if not rows: raise ValueError('empty input')

def facet(row, arm, reverse=False):
    opts=row['options'][::-1] if reverse else row['options']
    listing='\n'.join(f'{c}. {o["text"]}' for c,o in zip(string.ascii_uppercase,opts))
    history=f"User request: {row['request']}\nPrevious clarification question: {row['q1']}\nUser reply: {row['a1']}"
    if arm[0]=='T' or arm in ('Y','N'):
        answer={'Y':'Yes','N':'No'}.get(arm,row['a2'])
        history+=f"\nNext clarification question: {row['q2']}\nUser reply to next question: {answer}"
    if arm=='Q': history+=f"\nNext clarification question: {row['q2']}"
    suffix=''
    if arm.endswith('_R'): suffix='\nOriginal request: '+row['request']
    if arm.endswith('_C'): suffix='\nOriginal request: Please use the information in this conversation.'
    return ('Select the option that best matches what the user is looking for, using only the information shown. '
            'Respond with only the option letter.\n\n'+history+'\n\nOptions:\n'+listing+suffix+'\n\nAnswer:')

def channel(row,option,reverse=False):
    order=list(CATS)
    if reverse: order.reverse()
    choices='\n'.join(f'{c}. {CATS[k]}' for c,k in zip('ABC',order))
    return ('Imagine the user has the following specific information need. Predict what kind of reply they would give to the next clarification question. Choose the single best category and respond with only its letter.\n\n'
            f"User request: {row['request']}\nPrevious clarification question: {row['q1']}\nUser reply: {row['a1']}\nNext clarification question: {row['q2']}\nHypothetical specific information need: {option['text']}\n\nReply categories:\n{choices}\n\nAnswer:")

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--model-path',required=True); p.add_argument('--input',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--batch',type=int,default=96); a=p.parse_args()
    if a.batch<1: raise ValueError('batch must be positive')
    raw=a.input.read_bytes(); rows=[json.loads(x) for x in raw.splitlines() if x.strip()]; validate(rows)
    a.out.mkdir(parents=True,exist_ok=False)
    import torch, transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.manual_seed(20261224)
    tok=AutoTokenizer.from_pretrained(a.model_path,local_files_only=True,padding_side='left')
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    ids={}
    for c in string.ascii_uppercase:
        ids[c]=sorted({v[0] for s in (c,' '+c) if len(v:=tok.encode(s,add_special_tokens=False))==1})
    if not all(ids.values()) or len(set(sum(ids.values(),[])))!=sum(map(len,ids.values())): raise ValueError('letter token collision or missing letter')
    meta=dict(seed=20261224,model=a.model,model_path=a.model_path,input_sha256=hashlib.sha256(raw).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),n=len(rows),batch=a.batch,torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),python=platform.python_version(),dtype='bfloat16',letter_token_ids=ids,chat_template=tok.chat_template,enable_thinking=False)
    (a.out/'config.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    model=AutoModelForCausalLM.from_pretrained(a.model_path,local_files_only=True,dtype=torch.bfloat16,device_map='cuda').eval()
    output=[dict(id=r['id'],option_ids=[o['id'] for o in r['options']],arms={k:{} for k in ARMS},channel=[{} for _ in r['options']]) for r in rows]
    jobs=[]
    for i,r in enumerate(rows):
        for arm in ARMS:
            for rev in (False,True): jobs.append((i,arm,None,rev,facet(r,arm,rev),len(r['options'])))
        for j,o in enumerate(r['options']):
            for rev in (False,True): jobs.append((i,'channel',j,rev,channel(r,o,rev),3))
    encoded=[]
    for j in jobs:
        text=tok.apply_chat_template([{'role':'user','content':j[4]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        encoded.append(tok(text,add_special_tokens=False)['input_ids'])
    order=sorted(range(len(jobs)),key=lambda i:(jobs[i][1]!='D_U',len(encoded[i])))
    import numpy as np
    layer_index=len(model.model.layers)//2
    meta['hidden_layer_zero_based']=layer_index
    (a.out/'config.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    hidden={}
    prefix=string.ascii_uppercase[:max(3,max(len(r['options']) for r in rows))]
    with torch.inference_mode():
        direct=[i for i in order if jobs[i][1]=='D_U']
        question=[i for i in order if jobs[i][1]=='Q']
        others=[i for i in order if jobs[i][1] not in ('D_U','Q')]
        groups=sum(([group[k:k+a.batch] for k in range(0,len(group),a.batch)] for group in (direct,question,others)),[])
        for bi,indices in enumerate(groups):
            batch=tok.pad([{'input_ids':encoded[i]} for i in indices],padding=True,return_tensors='pt').to('cuda')
            capture=[]
            def hook(_module,_args,out):
                h=out[0] if isinstance(out,tuple) else out
                capture.append(h[:,-1,:].float().cpu().numpy())
            handle=model.model.layers[layer_index].register_forward_hook(hook) if jobs[indices[0]][1] in ('D_U','Q') else None
            try: logits=model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
            finally:
                if handle: handle.remove()
            if handle:
                for k,idx in enumerate(indices): hidden[(jobs[idx][0],jobs[idx][1],jobs[idx][3])]=capture[0][k]
            v=torch.stack([torch.logsumexp(logits[:,ids[c]],1) for c in prefix],dim=1)
            sizes=torch.as_tensor([jobs[idx][-1] for idx in indices],device=logits.device)
            v.masked_fill_(torch.arange(len(prefix),device=logits.device)[None,:]>=sizes[:,None],-torch.inf)
            ps=torch.softmax(v,1).cpu().tolist()
            masses=(torch.logsumexp(v,1)-torch.logsumexp(logits,1)).exp().clamp(max=1.).cpu().tolist()
            for k,idx in enumerate(indices):
                i,arm,j,rev,_,n=jobs[idx]
                probs=ps[k][:n]; mass=masses[k]
                if rev: probs.reverse()
                if not all(math.isfinite(x) and 0<=x<=1 for x in probs+[mass]) or abs(sum(probs)-1)>1e-5: raise ValueError('invalid probabilities')
                target=output[i]['channel'][j] if arm=='channel' else output[i]['arms'][arm]
                key='r' if rev else 'f'; target[key]=probs; target['mass_'+key]=mass
                target['tokens_'+key]=len(encoded[idx])
            if bi%10==0: print('batch',bi+1,'/',len(groups),flush=True)
    h=np.stack([(hidden[(i,'D_U',False)]+hidden[(i,'D_U',True)])/2 for i in range(len(rows))]).astype(np.float16)
    hq=np.stack([(hidden[(i,'Q',False)]+hidden[(i,'Q',True)])/2 for i in range(len(rows))]).astype(np.float16)
    np.savez_compressed(a.out/'hidden.npz',hidden=h,hidden_q=hq,ids=np.array([r['id'] for r in rows]))
    with (a.out/'results.jsonl').open('x',encoding='utf-8',newline='\n') as f:
        for r in output: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    print('complete',len(output),flush=True)

if __name__=='__main__': main()
