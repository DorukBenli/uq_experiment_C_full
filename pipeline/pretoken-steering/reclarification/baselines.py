"""Match the hidden gate's question budget with the same answering model's output scores."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from replicate import fresh,chat
from run import make_scenes

@torch.inference_mode()
def score(model,root):
    z=json.loads((root/(model+"-replication.json")).read_text())
    tok=AutoTokenizer.from_pretrained(z["repo"],revision=z["revision"],padding_side="left")
    tok.pad_token=tok.eos_token
    lm=AutoModelForCausalLM.from_pretrained(z["repo"],revision=z["revision"],dtype=torch.bfloat16,device_map={"":"cuda"}).eval()
    letters=[]
    for c in "AB":
        ids={tok.encode(v,add_special_tokens=False)[0] for v in (c," "+c) if len(tok.encode(v,add_special_tokens=False))==1}
        assert ids
        letters.append(sorted(ids))
    assert not set(letters[0]).intersection(letters[1])
    def calc(msgs):
        ents=[];aps=[]
        for i in range(0,len(msgs),12):
            text=[tok.apply_chat_template(x,tokenize=False,add_generation_prompt=True) for x in msgs[i:i+12]]
            enc=tok(text,add_special_tokens=False,padding=True,return_tensors="pt").to("cuda")
            last=lm.model(**enc,use_cache=False).last_hidden_state[:,-1]
            logits=lm.get_output_embeddings()(last).float()
            logp=logits.log_softmax(-1)
            ents.extend((-(logp.exp()*logp).sum(-1)).cpu().tolist())
            two=torch.stack([torch.logsumexp(logits[:,t],dim=1) for t in letters],dim=1).softmax(-1)
            aps.extend(two[:,0].cpu().tolist())
        return np.array(ents),np.array(aps)
    states=[fresh(s) for s in make_scenes() if s["split"]=="test" and 4<=s["i"]<12]
    full,_=calc([chat(s) for s in states])
    result={}
    for task in ("content","ask"):
        first=[]
        for order in (0,1):
            batch=[]
            for s in states:
                h=chat(s)
                v=s["answers"] if task=="content" else ["ask one more clarifying question","give the final answer now"]
                desc="Give your best estimate of the requested value." if task=="content" else "Decide how to respond to the user's most recent message. Ask only if the final value is not determined by the records."
                h[0]=dict(role="system",content=desc+f" Reply with a single letter. A: {v[order]}. B: {v[1-order]}.")
                batch.append(h)
            _,pa=calc(batch)
            first.append(pa if order==0 else 1-pa)
        p=np.mean(first,axis=0).clip(1e-12,1-1e-12)
        result[task]=-(p*np.log(p)+(1-p)*np.log1p(-p)) if task=="content" else p
    rows=[dict(pair=s["pair"],history=s["history"],first_entropy=full[i],content_entropy=result["content"][i],
               self_ask=result["ask"][i]) for i,s in enumerate(states)]
    (root/(model+"-output-scores.json")).write_text(json.dumps(rows))

def summary(root):
    res={}
    for m in ("llama_chat","qwen_chat"):
        d=pd.DataFrame(json.loads((root/(m+"-gate.json")).read_text()))
        a=d[d.channel=="honest"].groupby(["family","pair","history"]).agg(probe=("p","first"),
            direct=("direct_correct","mean"),after=("after_correct","mean")).reset_index()
        sig=pd.DataFrame(json.loads((root/(m+"-output-scores.json")).read_text()))
        a=a.merge(sig,on=["pair","history"],validate="one_to_one")
        hg=(a.probe>=.5).to_numpy()
        k=hg.sum()
        assert len(a)==64
        diff=(a.after-a.direct).to_numpy()
        by={}
        for name in ("first_entropy","content_entropy","self_ask"):
            s=a[name].to_numpy()
            # Fractional mass at the cutoff is the expected outcome of fair randomized tie breaking.
            bd=np.sort(s)[len(s)-k] if k else np.inf
            above=(s>bd).astype(float); eq=s==bd
            if eq.any(): above[eq]=(k-above.sum())/eq.sum()
            assert abs(above.sum()-k)<1e-7
            cmp=(hg-above)*diff
            tmp=a[["family","pair"]].assign(delta=cmp).groupby(["family","pair"]).delta.mean()
            rng=np.random.default_rng(8142)
            boots=np.column_stack([rng.choice(b.to_numpy(),(2000,len(b))) for _,b in tmp.groupby(level=0)]).mean(1)
            by[name]=dict(k=int(k),accuracy=float((a.direct+above*diff).mean()),vs_probe=float(-cmp.mean()),
                          probe_minus_baseline_ci=np.quantile(boots,[.025,.975]).tolist())
        res[m]=by
    (root/"output-controls.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("step");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();summary(a.out) if a.step=="summary" else score(a.step,a.out)
