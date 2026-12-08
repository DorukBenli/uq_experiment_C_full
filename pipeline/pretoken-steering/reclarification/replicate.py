"""Follow-up replication on instruction-tuned checkpoints using their native chat templates."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForCausalLM

from run import make_scenes
from swap import rewrite
from dialogue import targeted,mentions

def fresh(s):
    rng=random.Random("reclar-chat-301/"+s["pair"])
    flip=rng.randrange(2)
    h=rewrite(s,bool(flip),False)
    lines=h.splitlines()
    rows=lines[1:5]
    rng.shuffle(rows)
    s=dict(s,history="\n".join([lines[0],*rows,*lines[5:]]),split_answer=s["split_answer"]^flip)
    # Recompute ground truth from the new table for the same two possible user replies.
    group=lines[-1].removeprefix("User: ").removesuffix(".")
    picked=[dict(v.split("=",1) for v in r.split(", ")) for r in rows]
    picked=[r for r in picked if next(iter(r.values()))==group]
    field=s["fields"][s["varied"]]
    gold=[]
    for v in s["replies"][s["varied"]]:
        r=next(r for r in picked if r[field]==v)
        gold.append(s["answers"].index(list(r.values())[-1]))
    assert len(set(gold))==1+s["split_answer"]
    return dict(s,gold=gold)

def chat(s,swap=False,phr=False):
    text=rewrite(s,swap,False)
    lines=text.splitlines()
    records="\n".join(lines[:5])
    group=lines[-2].removeprefix("Assistant: Which ").removesuffix("?")
    gv=lines[-1].removeprefix("User: ").removesuffix(".")
    query=lines[-3].removeprefix("User: ")
    if phr:
        target=lines[1].split(", ")[-1].split("=")[0]
        query=f"Please look up the {target} for my {s['family']}."
    return [dict(role="system",content="Use the supplied records. If the answer is determined, give only its value. Otherwise ask one specific follow-up question. Keep it to one sentence."),
            dict(role="user",content=records+"\n"+query),
            dict(role="assistant",content=f"Can you specify the {group}?" if phr else f"Which {group}?"),
            dict(role="user",content=f"My {group} is {gv}." if phr else gv+".")]

@torch.inference_mode()
def main(m,root):
    repo,rev=json.loads((root/"rep-pins.json").read_text())[m]
    tok=AutoTokenizer.from_pretrained(repo,revision=rev,padding_side="left"); tok.pad_token=tok.eos_token
    lm=AutoModelForCausalLM.from_pretrained(repo,revision=rev,dtype=torch.bfloat16,device_map={"":"cuda"}).eval()
    block=lm.model.layers[len(lm.model.layers)//2-1]
    def encode(batch):
        txt=[tok.apply_chat_template(msg,add_generation_prompt=True,tokenize=False) for msg in batch]
        return tok(txt,add_special_tokens=False,padding=True,return_tensors="pt").to("cuda")
    def features(msgs):
        out=[]
        def read(_,args,v):
            v=v[0] if isinstance(v,tuple) else v
            out.extend(v[:,-1].float().cpu().numpy())
        hook=block.register_forward_hook(read)
        try:
            for a in range(0,len(msgs),10):
                lm.model(**encode(msgs[a:a+10]),use_cache=False)
        finally: hook.remove()
        return np.array(out,dtype=float)
    def gen(msgs):
        out=[]
        for a in range(0,len(msgs),8):
            enc=encode(msgs[a:a+8])
            ids=lm.generate(**enc,do_sample=False,max_new_tokens=40,pad_token_id=tok.pad_token_id)
            out.extend(tok.decode(row,skip_special_tokens=True).strip() for row in ids[:,enc.input_ids.shape[1]:])
        return out
    all_states=[fresh(s) for s in make_scenes()]
    cal=[s for s in all_states if s["split"]=="cal"]
    test=[s for s in all_states if s["split"]=="test"]
    hc=features([chat(s) for s in cal])
    mu=hc.mean(0); scale=((hc-mu)**2).sum(1).mean()**.5
    probe=LogisticRegression(C=10,max_iter=500).fit((hc-mu)/scale,[s["split_answer"] for s in cal])
    rec=[]
    for phr in (0,1):
        for swap in (0,1):
            hx=features([chat(s,swap,phr) for s in test])
            ps=probe.predict_proba((hx-mu)/scale)[:,1]
            for s,p in zip(test,ps):
                rec.append(dict(pair=s["pair"],family=s["family"],question=s["history"].splitlines()[-1],
                    style=phr,swapped=swap,label=s["split_answer"]^swap,p=p))
    sub=[s for s in test if s["i"]<4]
    starts=gen([chat(s) for s in sub])
    runs=[]; msg=[]
    for s,first in zip(sub,starts):
        isq="?" in first
        t=targeted(first,s) if isq else None
        for j in (0,1):
            for channel in ("honest","blind"):
                reply=None; final=first
                if isq:
                    reply=f"The {s['fields'][t]} is {s['replies'][t][j]}." if t is not None and channel=="honest" else "I have no more details."
                    msg.append(chat(s)+[dict(role="assistant",content=first),dict(role="user",content=reply)])
                    final=None
                runs.append(dict(pair=s["pair"],family=s["family"],different=s["split_answer"],history=s["history"],intent=j,
                    channel=channel,asked=isq,field=t,informative=isq and t==s["varied"],question=first,reply=reply,
                    gold=s["answers"][s["gold"][j]],answers=s["answers"],final=final))
    outs=iter(gen(msg))
    for r in runs:
        if r["final"] is None: r["final"]=next(outs)
        got=[a for a in r["answers"] if mentions(r["final"],a)]
        r["correct"]=int(got==[r["gold"]] and "?" not in r["final"])
    assert next(outs,None) is None
    res={"model":m,"repo":repo,"revision":rev,"ncal":len(cal),"scores":rec,"dialogues":runs}
    (root/(m+"-replication.json")).write_text(json.dumps(res))
    print(m,len(rec),len(runs),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.model,a.out)
