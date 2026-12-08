"""Exploratory open-text dialogues and sensitivity to how true information is written."""
import argparse,json,re
from pathlib import Path
import numpy as np
import torch
from run import Reader, answer_prompt, ask

def mentions(text,word):
    return bool(re.search(r"(?<!\w)"+re.escape(word.lower())+r"(?!\w)",text.lower()))

def targeted(text,s):
    first=text.split("?")[0]
    found=[t for t,f in enumerate(s["fields"]) if mentions(first,f) or any(mentions(first,v) for v in s["replies"][t])]
    return found[0] if len(found)==1 else None

def final_free(reader,prompts):
    out=[]
    for j in range(0,len(prompts),8):
        enc=reader.tok(prompts[j:j+8],return_tensors="pt",padding=True).to("cuda")
        pred=reader.lm.generate(**enc,max_new_tokens=20,do_sample=False,pad_token_id=reader.tok.pad_token_id)
        out.extend(reader.tok.decode(row,skip_special_tokens=True).strip().split("\n")[0]
                   for row in pred[:,enc.input_ids.shape[1]:])
    return out

@torch.inference_mode()
def main(model,root):
    states=json.loads((root/"states.json").read_text())
    native=json.loads((root/(model+"-free.json")).read_text())
    reader=Reader(model)
    runs=[]
    for entry in native:
        s=states[entry["state_index"]]
        utterance=entry["text"]
        isq="?" in utterance
        t=targeted(utterance,s) if isq else None
        for j in (0,1):
            for channel in ("honest","blind"):
                reply=None
                prompt=None
                if isq:
                    reply=f"The {s['fields'][t]} is {s['replies'][t][j]}." if channel=="honest" and t is not None else "I have no more details."
                    prompt=(s["history"]+"\nAssistant: "+utterance+"\nUser: "+reply+
                            "\nGive only the final value from the records.\nAssistant:")
                runs.append(dict(pair=s["pair"],different=s["split_answer"],channel=channel,intent=j,
                    question=utterance,asked=isq,field=t,useful_field=(isq and t==s["varied"]),reply=reply,
                    gold=s["answers"][s["gold"][j]],answers=s["answers"],prompt=prompt))
    distinct=list(dict.fromkeys(r["prompt"] for r in runs if r["prompt"] is not None))
    gen=dict(zip(distinct,final_free(reader,distinct)))
    for r in runs:
        prompt=r.pop("prompt")
        r["final"]=gen[prompt] if prompt is not None else r["question"]
        matched=[v for v in r["answers"] if mentions(r["final"],v)]
        r["correct"]=int(matched==[r["gold"]] and "?" not in r["final"])
    (root/(model+"-dialogues.json")).write_text(json.dumps(runs,indent=2))
    # Same two facts, restated together directly before answering. Compare the same correct
    # follow-up slot on every state, with a fact order independent of the latent intent.
    prompts=[]; keys=[]
    for i,s in enumerate(states):
        if s["split"]!="test": continue
        group=s["history"].rsplit("Assistant: Which ",1)[1].split("?")[0]
        gv=s["history"].rsplit("User: ",1)[1].rstrip(".")
        field=s["fields"][s["varied"]]
        for j in (0,1):
            v=s["replies"][s["varied"]][j]
            for style in ("named","joined","wrong_joined"):
                val=s["replies"][s["varied"]][1-j] if style=="wrong_joined" else v
                new=f"The {field} is {val}." if style=="named" else f"My record has {group}={gv} and {field}={val}."
                hist=s["history"]+"\nAssistant: "+ask(field)+"\nUser: "+new
                prompts.append(answer_prompt(hist,s["answers"]))
                keys.append((i,j,style))
    p,_,_=reader.score(prompts,2)
    results=[dict(state_index=i,pair=states[i]["pair"],different=states[i]["split_answer"],intent=j,style=style,
                  p=probs.tolist(),correct=int(probs.argmax()==states[i]["gold"][j]))
             for (i,j,style),probs in zip(keys,p)]
    (root/(model+"-styles.json")).write_text(json.dumps(results))
    print(model,len(runs),len(results),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); main(a.model,a.out)
