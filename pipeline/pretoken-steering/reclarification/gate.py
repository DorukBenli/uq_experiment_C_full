"""Does using the pre-answer probability to route a real extra question improve net accuracy?"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from run import make_scenes
from replicate import fresh,chat
from dialogue import targeted,mentions

@torch.inference_mode()
def main(m,root):
    z=json.loads((root/(m+"-replication.json")).read_text())
    lookup={(r["pair"],r["question"]):r["p"] for r in z["scores"] if not r["style"] and not r["swapped"]}
    tok=AutoTokenizer.from_pretrained(z["repo"],revision=z["revision"],padding_side="left");tok.pad_token=tok.eos_token
    lm=AutoModelForCausalLM.from_pretrained(z["repo"],revision=z["revision"],dtype=torch.bfloat16,device_map={"":"cuda"}).eval()
    def gen(msgs):
        texts=[tok.apply_chat_template(a,add_generation_prompt=True,tokenize=False) for a in msgs]
        result={}
        unique=list(dict.fromkeys(texts))
        for i in range(0,len(unique),12):
            part=unique[i:i+12]
            enc=tok(part,add_special_tokens=False,padding=True,return_tensors="pt").to("cuda")
            ids=lm.generate(**enc,do_sample=False,max_new_tokens=32,pad_token_id=tok.pad_token_id)
            for tx,row in zip(part,ids[:,enc.input_ids.shape[1]:]):
                result[tx]=tok.decode(row,skip_special_tokens=True).strip()
        return [result[x] for x in texts]
    def role(s,sys):
        h=chat(s)
        h[0]=dict(role="system",content=sys)
        return h
    stopsys="Use the supplied records and all details the user has provided. Give only the final requested value. Do not ask another question."
    asksys="Ask the user exactly one short follow-up question about a record field that distinguishes the remaining possible records. The user knows which record they mean. Do not ask for the requested answer itself."
    states=[fresh(s) for s in make_scenes() if s["split"]=="test" and 4<=s["i"]<12]
    asktext=gen([role(s,asksys) for s in states])
    direct=gen([role(s,stopsys) for s in states])
    rows=[]; pending=[]
    for i,s in enumerate(states):
        q=asktext[i]; t=targeted(q,s) if "?" in q else None
        for j in (0,1):
            for ch in ("honest","blind"):
                reply=(f"The {s['fields'][t]} is {s['replies'][t][j]}." if t is not None and ch=="honest"
                       else "I have no more details.")
                msgs=role(s,stopsys)+[dict(role="assistant",content=q),dict(role="user",content=reply)]
                pending.append(msgs)
                rows.append(dict(pair=s["pair"],family=s["family"],history=s["history"],different=s["split_answer"],
                    p=lookup[(s["pair"],s["history"].splitlines()[-1])],intent=j,channel=ch,gold=s["answers"][s["gold"][j]],
                    answers=s["answers"],direct=direct[i],request=q,asked_field=t,targets_slot=t==s["varied"],reply=reply))
    final=gen(pending)
    for rr,tx in zip(rows,final):
        rr["after"]=tx
        for field in ("direct","after"):
            present=[v for v in rr["answers"] if mentions(rr[field],v)]
            rr[field+"_correct"]=int(present==[rr["gold"]] and "?" not in rr[field])
    (root/(m+"-gate.json")).write_text(json.dumps(rows))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.model,a.out)
