"""Third-exchange question audit. Omit the complete user reply line in the question-only view."""
import argparse, hashlib, json, math, platform, string
from pathlib import Path

def validate(rows):
    seen=set()
    for r in rows:
        if set(r)!={'id','request','q1','a1','q2','a2','q3','a3','options'}: raise ValueError('unexpected input fields')
        if not all(isinstance(r[k],str) and r[k].strip() for k in ('id','request','q1','a1','q2','a2','q3','a3')): raise ValueError('invalid text')
        if r['id'] in seen: raise ValueError('duplicate id')
        seen.add(r['id']); o=r['options']
        if not isinstance(o,list) or not 2<=len(o)<=26: raise ValueError('invalid options')
        if any(set(x)!={'id','text'} or not isinstance(x['id'],str) or not x['id'] or not isinstance(x['text'],str) or not x['text'].strip() for x in o): raise ValueError('invalid option')
        if len({x['id'] for x in o})!=len(o): raise ValueError('duplicate option id')
    if not rows: raise ValueError('empty input')

def prompt(row, reverse=False):
    opts=row['options'][::-1] if reverse else row['options']
    listing='\n'.join(f'{letter}. {o["text"]}' for letter,o in zip(string.ascii_uppercase,opts))
    history=(f"User request: {row['request']}\nPrevious clarification question: {row['q1']}\nUser reply: {row['a1']}"
             f"\nNext clarification question: {row['q2']}\nUser reply to next question: {row['a2']}"
             f"\nNext clarification question: {row['q3']}")
    if row['id'].split('|')[0] in ('repeat','alternate'):
        history+=f"\nUser reply to next question: {row['a3']}"
    elif row['id'].split('|')[0] not in ('question','alternateQ') or row['a3']!='[withheld]':raise ValueError('unmasked Q3 row')
    return ('Select the option that best matches what the user is looking for, using only the information shown. '
            'Respond with only the option letter.\n\n'+history+'\n\nOptions:\n'+listing+'\n\nAnswer:')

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
    ids={c:sorted({v[0] for s in (c,' '+c) if len(v:=tok.encode(s,add_special_tokens=False))==1}) for c in string.ascii_uppercase}
    if not all(ids.values()) or len(set(sum(ids.values(),[])))!=sum(map(len,ids.values())): raise ValueError('letter token collision or missing letter')
    meta=dict(seed=20261224,model=a.model,model_path=a.model_path,input_sha256=hashlib.sha256(raw).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),n=len(rows),batch=a.batch,torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),python=platform.python_version(),dtype='bfloat16',letter_token_ids=ids,chat_template=tok.chat_template,enable_thinking=False)
    (a.out/'config.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    model=AutoModelForCausalLM.from_pretrained(a.model_path,local_files_only=True,dtype=torch.bfloat16,device_map='cuda').eval()
    output=[dict(id=r['id'],option_ids=[o['id'] for o in r['options']],arms={'T3':{}}) for r in rows]
    jobs=[(i,rev,prompt(r,rev),len(r['options'])) for i,r in enumerate(rows) for rev in (False,True)]
    enc=[]
    for _,_,text,_ in jobs:
        rendered=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc.append(tok(rendered,add_special_tokens=False)['input_ids'])
    order=sorted(range(len(jobs)),key=lambda i:len(enc[i])); prefix=string.ascii_uppercase[:max(len(r['options']) for r in rows)]
    with torch.inference_mode():
        for start in range(0,len(order),a.batch):
            ix=order[start:start+a.batch]
            batch=tok.pad([{'input_ids':enc[i]} for i in ix],padding=True,return_tensors='pt').to('cuda')
            logits=model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
            v=torch.stack([torch.logsumexp(logits[:,ids[c]],1) for c in prefix],dim=1)
            sizes=torch.as_tensor([jobs[i][-1] for i in ix],device=logits.device)
            v.masked_fill_(torch.arange(len(prefix),device=logits.device)[None,:]>=sizes[:,None],-torch.inf)
            probs=torch.softmax(v,1).cpu().tolist(); masses=(torch.logsumexp(v,1)-torch.logsumexp(logits,1)).exp().clamp(max=1.).cpu().tolist()
            for k,j in enumerate(ix):
                i,rev,_,n=jobs[j]; ps=probs[k][:n]; mass=masses[k]
                if rev: ps.reverse()
                if not all(math.isfinite(x) and 0<=x<=1 for x in ps+[mass]) or abs(sum(ps)-1)>1e-5: raise ValueError('invalid probabilities')
                key='r' if rev else 'f'; output[i]['arms']['T3'].update({key:ps,'mass_'+key:mass,'tokens_'+key:len(enc[j])})
            if start%(a.batch*10)==0: print('scored',min(start+len(ix),len(order)),'/',len(order),flush=True)
    with (a.out/'results.jsonl').open('x',encoding='utf-8',newline='\n') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    print('complete',len(output),flush=True)

if __name__=='__main__': main()
