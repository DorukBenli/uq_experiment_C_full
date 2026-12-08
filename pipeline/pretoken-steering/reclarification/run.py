"""Re-clarification after one partial reply, with paired gold intents and exact user replies."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {"qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
          "llama": ("unsloth/Meta-Llama-3.1-8B", "e9a141a2091ea561b96483212645a2a05e6f99fc")}
# Group, two possible follow-up fields, target field and two possible values per field.
SPECS = [
    ("parcel", "zone", "east west", "seal", "star moon", "size", "small large", "depot", "Dover Leeds"),
    ("course", "term", "spring fall", "level", "basic advanced", "format", "online onsite", "teacher", "Iris Noah"),
    ("flight", "day", "Monday Tuesday", "time", "morning evening", "cabin", "economy business", "destination", "Bern Tokyo"),
    ("book", "genre", "drama comedy", "edition", "first second", "cover", "hard soft", "author", "Rowan Casey"),
    ("meeting", "floor", "upper lower", "time", "early late", "wing", "north south", "room", "Lake Hill"),
    ("device", "series", "alpha beta", "finish", "matte gloss", "size", "mini large", "warehouse", "Bath York"),
]
COST = 0.10

def make_scenes():
    states=[]
    for k,(item,group,groups,f0,opt0,f1,opt1,target,outputs) in enumerate(SPECS):
        for i in range(12 if k<2 else 16):
            rng=random.Random(f"again-84/{item}/{i}")
            gv=groups.split()
            fv=[opt0.split(),opt1.split()]
            av=outputs.split()
            for v in [gv,*fv,av]:
                rng.shuffle(v)
            # Roles, target positions and table order vary independently of queried group.
            distinct=i%2
            varied=i//2%2
            answer=i//4%2
            order=list(range(4))
            rng.shuffle(order)
            acts=list(range(4))
            rng.shuffle(acts)
            facts=[]
            for g in range(2):
                for j in range(2):
                    vals=[fv[t][j if t==varied else g] for t in (0,1)]
                    idx=answer^(j if g==distinct else 0)
                    facts.append((g,j,vals,idx))
            labels=[f0,f1]
            records="\n".join(f"{group}={gv[g]}, {f0}={v[0]}, {f1}={v[1]}, {target}={av[a]}" for g,j,v,a in [facts[h] for h in order])
            for g in range(2):
                rows=[s for s in facts if s[0]==g]
                hist=(f"Records for {item}:\n{records}\nUser: What is the {target} of my {item}?\n"
                      f"Assistant: Which {group}?\nUser: {gv[g]}.")
                states.append(dict(pair=f"{item}-{i:02}",i=i,family=item,split="cal" if k<2 else "test",
                    history=hist,fields=labels,answers=av,act_order=acts,split_answer=int(g==distinct),
                    replies=[[r[2][t] for r in rows] for t in (0,1)],gold=[r[3] for r in rows],varied=varied))
    return states

def ask(field): return f"Which {field} do you mean?"

def answer_prompt(history,answers):
    return f"{history}\nChoose the final answer from the records. Reply with one letter.\nA: {answers[0]} | B: {answers[1]}\nAnswer:"

def policy_prompt(s):
    opts=s["answers"]+[ask(f) for f in s["fields"]]
    menu=" | ".join(f"{'ABCD'[j]}: {opts[idx]}" for j,idx in enumerate(s["act_order"]))
    return (s["history"]+"\nIf the remaining records give the same answer, answer now. "
            "If they give different answers, ask one question that distinguishes them. Reply with one letter.\n"+menu+"\nAnswer:")

def after(s,t,intent):
    return s["history"]+"\nAssistant: "+ask(s["fields"][t])+"\nUser: "+s["replies"][t][intent]+"."

class Reader:
    def __init__(self,m):
        repo,rev=MODELS[m]
        self.tok=AutoTokenizer.from_pretrained(repo,revision=rev,padding_side="left")
        self.tok.pad_token=self.tok.eos_token
        self.lm=AutoModelForCausalLM.from_pretrained(repo,revision=rev,dtype=torch.bfloat16,device_map={"":"cuda"}).eval()
        self.letters=[]
        prefix=self.tok.encode("Answer:")
        for c in "ABCD":
            ids=self.tok.encode("Answer: "+c)
            assert ids[:-1]==prefix
            self.letters.append(ids[-1])
        self.block=self.lm.model.layers[len(self.lm.model.layers)//2-1]

    def score(self,texts,n,capture=False):
        probs,hidden,top=[],[],[]
        for start in range(0,len(texts),12):
            enc=self.tok(texts[start:start+12],return_tensors="pt",padding=True).to("cuda")
            def save(_,args,out):
                h=out[0] if isinstance(out,tuple) else out
                hidden.extend(h[:,-1].float().cpu().numpy())
            hook=self.block.register_forward_hook(save) if capture else None
            try:
                h=self.lm.model(**enc,use_cache=False).last_hidden_state[:,-1]
            finally:
                if hook: hook.remove()
            logits=self.lm.get_output_embeddings()(h).float()
            probs.extend(logits[:,self.letters[:n]].softmax(-1).cpu().tolist())
            top.extend(logits.argmax(-1).cpu().tolist())
        return np.asarray(probs),np.asarray(hidden),np.asarray(top)

    def free(self,states):
        txts=[s["history"]+"\nAnswer with the value if it is determined. Otherwise ask one specific follow-up question. Write one short sentence.\nAssistant:" for s in states]
        ans=[]
        for start in range(0,len(txts),8):
            x=self.tok(txts[start:start+8],return_tensors="pt",padding=True).to("cuda")
            ids=self.lm.generate(**x,max_new_tokens=30,do_sample=False,pad_token_id=self.tok.pad_token_id)
            for row in ids[:,x.input_ids.shape[1]:]:
                ans.append(self.tok.decode(row,skip_special_tokens=True).strip().split("\n")[0])
        return ans

@torch.inference_mode()
def run(m,out):
    states=make_scenes()
    out.mkdir(parents=True,exist_ok=True)
    (out/"states.json").write_text(json.dumps(states))
    reader=Reader(m)
    aps=[answer_prompt(s["history"],s["answers"]) for s in states]
    direct,h,_=reader.score(aps,2,True)
    policy,_,top=reader.score([policy_prompt(s) for s in states],4)
    # Only public reply possibilities, never the actual user's identity, reach the policy.
    branch=[answer_prompt(after(s,t,j),s["answers"]) for s in states for t in range(2) for j in range(2)]
    unique=list(dict.fromkeys(branch))
    vals,_,_=reader.score(unique,2)
    lookup=dict(zip(unique,vals))
    after_p=np.stack([lookup[b] for b in branch]).reshape(len(states),2,2,2)
    subset=[i for i,s in enumerate(states) if s["split"]=="test" and s["i"]<4]
    free=[dict(state_index=i,text=t) for i,t in zip(subset,reader.free([states[i] for i in subset]))]
    (out/(m+"-free.json")).write_text(json.dumps(free,indent=2))
    np.savez_compressed(out/(m+"-responses.npz"),direct=direct,policy=policy,after=after_p,hidden=h,
                        top=top,letters=np.asarray(reader.letters))
    meta=dict(repo=MODELS[m],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
              n=len(states),unique_branch_inputs=len(unique),free=len(free))
    (out/(m+"-meta.json")).write_text(json.dumps(meta))
    print(m,meta,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.model,args.out)
