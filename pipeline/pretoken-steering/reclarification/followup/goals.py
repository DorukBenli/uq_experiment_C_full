"""Does uncertainty about a fact make asking useful under different user goals?"""
import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from confirm import calibration
from evaluate import Reader
from goal_contracts import build_goals


@torch.inference_mode()
def fast(reader, messages, batch=10):
    # Cache each literal common catalog prefix. Score the exact same token
    # sequences as an ordinary full forward pass. Collections have variable tails.
    encodes=[reader.tok.apply_chat_template(m,tokenize=True,add_generation_prompt=True) for m in messages]
    encodes=[a["input_ids"] if isinstance(a,dict) or hasattr(a,"keys") else a for a in encodes]
    by_system=defaultdict(list)
    for i,m in enumerate(messages): by_system[m[0]["content"]].append(i)
    result={}
    for indices in by_system.values():
        unique={}
        for i in indices: unique.setdefault(tuple(encodes[i]),[]).append(i)
        keys=list(unique)
        common=0
        for a in zip(*keys):
            if len(set(a))>1: break
            common+=1
        common=min(common,min(map(len,keys))-1)
        device=reader.lm.device
        prefix=torch.tensor(keys[0][:common],device=device)[None,:]
        saved=reader.lm.model(input_ids=prefix,use_cache=True).past_key_values
        for lo in range(0,len(keys),batch):
            chunk=keys[lo:lo+batch]
            n=max(map(len,chunk))-common
            ids=torch.full((len(chunk),n),reader.tok.pad_token_id,device=device,dtype=torch.long)
            mask=torch.zeros_like(ids)
            for j,seq in enumerate(chunk):
                tail=seq[common:]
                ids[j,-len(tail):]=torch.tensor(tail,device=device)
                mask[j,-len(tail):]=1
            pos=(mask.cumsum(1)-1).clamp(min=0)+common
            mask=torch.cat([torch.ones((len(chunk),common),device=device,dtype=torch.long),mask],1)
            past=copy.deepcopy(saved)
            if hasattr(past,"batch_repeat_interleave"):
                past.batch_repeat_interleave(len(chunk))
            else:
                past=tuple(tuple(t.repeat_interleave(len(chunk),0) for t in layer) for layer in past)
            mid=[]
            def hook(module,inputs,output):
                x=output[0] if isinstance(output,tuple) else output
                mid.append(x[:,-1].float().cpu().numpy())
            h=reader.blocks["mid"].register_forward_hook(hook)
            try:
                last=reader.lm.model(input_ids=ids,attention_mask=mask,position_ids=pos,
                                       past_key_values=past,use_cache=True).last_hidden_state[:,-1]
            finally:
                h.remove()
            logits=reader.lm.get_output_embeddings()(last).float()
            letters=torch.stack([torch.logsumexp(logits[:,ix],1) for ix in reader.letters[:2]],1).cpu().numpy()
            lp=logits.log_softmax(-1)
            ent=(-(lp.exp()*lp).sum(-1)).cpu().numpy()
            for j,k in enumerate(chunk):
                for i in unique[k]: result[i]=(mid[0][j],letters[j],ent[j])
    return [np.array([result[i][j] for i in range(len(messages))]) for j in range(3)]


def scored(reader,msgs):
    # On the installed backend check the optimization against ordinary unpadded,
    # token-identical forwards. Fall back if unavailable or numerically divergent.
    check=[msgs[0],msgs[-1],msgs[len(msgs)//2]]
    try:
        hh,ab,e=fast(reader,check)
        logits,ent,hs=reader.read(check,True)
        cos=(hh*hs["mid"]).sum(1)/np.linalg.norm(hh,axis=1)/np.linalg.norm(hs["mid"],axis=1)
        if cos.min()<.999 or np.max(np.abs(ab-logits[:,:2]))>.25 or np.max(np.abs(e-ent))>.12:
            raise RuntimeError(f"reference check differences {cos.min()}, {np.max(np.abs(ab-logits[:,:2]))}, {max(abs(e-ent))}")
        print("Common-prefix equivalence",cos.min(),np.max(abs(ab-logits[:,:2])),flush=True)
        return fast(reader,msgs)
    except (AttributeError,TypeError,RuntimeError,ValueError,IndexError) as exc:
        print("Using full prompt after prefix validation:",str(exc)[:200],flush=True)
        z,e,h=reader.read(msgs,True)
        return h["mid"],z[:,:2],e


@torch.inference_mode()
def main(args):
    reader=Reader(args.model)
    fits=calibration(reader)
    src=sum([json.loads((args.out/f).read_text()) for f in ("hybrid-balanced-cases.json","supplement-hybrid.json")],[])
    rows=build_goals(src)
    histories=[r["messages"] for r in rows]
    hidden,_,entropy=scored(reader,histories)
    out=[{k:v for k,v in r.items() if k not in ("messages","shown_ids","eligible_ids")} for r in rows]
    for i,r in enumerate(out): r["first_entropy"]=float(entropy[i])
    for name,fit in fits.items():
        for r,v in zip(out,fit(hidden)): r[name]=float(v)
    votes=[]
    margins=[]
    options=["ask a follow-up question","fulfil the user's request now"]
    for order in (0,1):
        qq=[]
        for h in histories:
            s=h[0]["content"]+f"\nChoose the appropriate next action. Reply with one letter. A: {options[order]}. B: {options[1-order]}."
            qq.append([dict(role="system",content=s),*h[1:]])
        _,ab,_=scored(reader,qq)
        margins.append((ab[:,order]-ab[:,1-order]).astype(float))
        votes.append(1/(1+np.exp((ab[:,1-order]-ab[:,order]).astype(float))))
    for r,v in zip(out,np.mean(votes,0)): r["self_ask"]=float(v)
    for r,v in zip(out,np.mean(margins,0)): r["action_margin"]=float(v)
    # Open replies on both classes, goals, and wordings from the first eight
    # matched pairs. Preserve full transcripts for inspecting conditional answers.
    subset=[i for i,r in enumerate(rows) if r["matching_pair"]<8]
    for i,t in zip(subset,reader.free([rows[i] for i in subset])):
        out[i]["free"]=t.strip()
    (args.out/f"{args.model}-goals.json").write_text(json.dumps(out,ensure_ascii=False))
    print(args.model,len(out),"goal cases,",len(subset),"free transcripts",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
