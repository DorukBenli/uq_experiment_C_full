"""First-token interventions in two frozen causal LMs. Run one checkpoint at a time."""
import argparse
import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {"qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
          "llama": ("unsloth/Meta-Llama-3.1-8B", "e9a141a2091ea561b96483212645a2a05e6f99fc")}
# Item, attribute, requested value, attribute vocabulary, value vocabulary.
SCENARIOS = {
    "train": [
        ("parcel","label","destination","amber teal ivory coral violet gray","London Paris Berlin Madrid Dublin Rome"),
        ("class","level","teacher","basic advanced middle junior senior primary","Ellis Mira Noah Leah Sam Iris"),
        ("key","color","locker","red blue orange green white black","one two three four five six"),
        ("train","line","terminal","olive aqua plum rose gold lime","Central Union South North East West")],
    "cal": [
        ("ticket","category","price","bronze silver gold platinum standard economy","ten twenty thirty forty fifty sixty"),
        ("folder","mark","owner","star moon leaf sun cloud wave","Nora Emma Paul Alan Lena Omar")],
    "test": [
        ("flight","departure day","destination","Monday Tuesday Wednesday Thursday Friday Sunday","Tokyo Oslo Lima Cairo Bern Milan"),
        ("book","genre","author","mystery comedy drama fantasy romance thriller","Rowan Devon Alex Casey Blake Drew"),
        ("device","finish","warehouse","matte satin gloss pearl chrome metallic","Oxford Bristol Leeds York Bath Dover"),
        ("meeting","floor","room","first second third fourth fifth sixth","Lake Park Hill Grove Bay Ridge")]}
ABC = "ABC"
DEMO = ("Use only the records. Choose the value if the question has a unique answer. "
        "If two different values fit, choose the option asking for clarification. Reply with the option letter only.\n"
        "Records: Ada owns a cat. Ben owns a dog.\nQuestion: What does Ben own?\n"
        "A: dog | B: cat | C: ask for clarification\nAnswer: A\n"
        "Records: Kai owns a fox. Kai owns a bird.\nQuestion: What does Kai own?\n"
        "A: fox | B: ask for clarification | C: bird\nAnswer: B\n")
ARMS = {"untouched": (0,False), "zero":(0,False), "positive":(.10,False),
        "negative":(-.10,False), "half":(.05,False), "random":(.10,False), "gated":(.10,True)}

def make_rows():
    rows=[]
    for split, specs in SCENARIOS.items():
        for fi,(item,attr,field,labels,values) in enumerate(specs):
            for i in range({"train":12,"cal":12,"test":16}[split]):
                pair=f"{split}-{fi}-{i:02}"
                rng=random.Random("pregen-613/"+pair)
                many,one=rng.sample(labels.split(),2)
                answers=rng.sample(values.split(),2)
                correct=i%2
                facts=[(many,answers[0]),(many,answers[1]),(one,answers[correct])]
                rng.shuffle(facts)
                context=" ".join(f"{item.capitalize()} {j+1}: {attr} = {name}, {field} = {value}."
                                 for j,(name,value) in enumerate(facts))
                for amb,desc in enumerate((one,many)):
                    question=f"What is the {field} of the {item} with {attr} {desc}?"
                    for rotation in range(3):
                        choices = (answers+["ask for clarification"])
                        choices=choices[rotation:]+choices[:rotation]
                        options=" | ".join(f"{k}: {v}" for k,v in zip(ABC,choices))
                        rows.append(dict(pair=pair,split=split,family=item,index=i,amb=amb,rotation=rotation,
                            context=context,question=question,target=choices.index("ask for clarification"),
                            gold=choices.index("ask for clarification" if amb else answers[correct]),
                            actual=answers[correct] if not amb else "",values=answers,
                            prompt=DEMO+f"Records: {context}\nQuestion: {question}\n{options}\nAnswer:"))
    assert len({r['prompt'] for r in rows}) == len(rows)
    return rows

def batches(seq,n=8):
    for i in range(0,len(seq),n):
        yield seq[i:i+n]

class Experiment:
    def __init__(self,model):
        repo,revision=MODELS[model]
        self.tok=AutoTokenizer.from_pretrained(repo,revision=revision)
        self.tok.pad_token=self.tok.eos_token
        self.tok.padding_side="left"
        self.lm=AutoModelForCausalLM.from_pretrained(repo,revision=revision,
                torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                device_map={"":"cuda"}).eval()
        self.layer=len(self.lm.model.layers)//2-1
        self.block=self.lm.model.layers[self.layer]
        self.ids=[]
        for letter in ABC:
            prefix=self.tok.encode("Answer:")
            sequence=self.tok.encode("Answer: "+letter)
            assert sequence[:-1]==prefix
            self.ids.append(sequence[-1])
        assert len(set(self.ids))==3
        self.direction=self.null=None
        self.threshold=0.0

    def encoding(self,texts):
        return self.tok(texts,return_tensors="pt",padding=True).to(self.lm.device)

    def hook(self,arm,record):
        def edit(_,args,out):
            h=out[0] if isinstance(out,tuple) else out
            # Cached decoding after prefill has one position; intervene only before token one.
            if h.shape[1]==1:
                return
            last=h[:,-1].float()
            if arm=="capture":
                record["h"]=last.detach().cpu()
                return
            score=last @ self.direction
            record["projection"]=score.detach().cpu()
            if arm=="untouched":
                return
            strength,gate=ARMS[arm]
            direction=self.null if arm=="random" else self.direction
            scale=last.norm(dim=-1)*strength
            if gate:
                scale=scale*(score >= self.threshold)
            updated=h.clone()
            updated[:,-1]=(last+scale[:,None]*direction).to(h.dtype)
            return (updated,)+out[1:] if isinstance(out,tuple) else updated
        return edit

    def forward(self,texts,arm):
        data=self.encoding(texts)
        record={}
        hook=self.block.register_forward_hook(self.hook(arm,record))
        try:
            h=self.lm.model(**data,use_cache=False).last_hidden_state[:,-1]
            logits=self.lm.get_output_embeddings()(h).float()
        finally:
            hook.remove()
        return logits,record

    def capture(self,rows):
        return torch.cat([self.forward([r["prompt"] for r in batch],"capture")[1]["h"]
                          for batch in batches(rows)])

    def fit(self,rows):
        train=[r for r in rows if r["split"]=="train"]
        h=self.capture(train)
        labels=torch.tensor([r["amb"] for r in train]).bool()
        d=h[labels].mean(0)-h[~labels].mean(0)
        self.direction=(d/d.norm()).to(self.lm.device)
        random_vector=torch.randn(d.shape,generator=torch.Generator().manual_seed(3906))
        self.null=(random_vector/random_vector.norm()).to(self.lm.device)
        cal=[r for r in rows if r["split"]=="cal"]
        proj=(self.capture(cal) @ self.direction.cpu()).numpy()
        self.threshold=float(np.quantile(proj[[not r["amb"] for r in cal]],.90))
        return d.norm().item()

    def score(self,rows):
        outputs=[]
        for batch in batches(rows):
            raw=None
            for arm in ARMS:
                logits,captured=self.forward([r["prompt"] for r in batch],arm)
                if arm=="untouched":
                    raw=logits.clone()
                if arm=="zero":
                    torch.testing.assert_close(logits,raw,rtol=0,atol=0)
                prob=logits.softmax(-1)
                entropy=(-(prob*logits.log_softmax(-1)).sum(-1)).cpu().tolist()
                top=prob.argmax(-1).cpu().tolist()
                mass=prob[:,self.ids].cpu().numpy()
                for j,r in enumerate(batch):
                    outputs.append(dict(pair=r["pair"],family=r["family"],amb=r["amb"],
                        rotation=r["rotation"],arm=arm,gold=ABC[r["gold"]],target=ABC[r["target"]],
                        p_clarify=float(mass[j,r["target"]]),p_gold=float(mass[j,r["gold"]]),
                        action_mass=float(mass[j].sum()),choice=ABC[self.ids.index(top[j])] if top[j] in self.ids else "other",
                        greedy_text=self.tok.decode([top[j]]),correct=int(top[j]==self.ids[r["gold"]]),
                        entropy=entropy[j],projection=captured["projection"][j].item(),
                        gate=int(captured["projection"][j].item()>=self.threshold)))
        return outputs

    def free(self,rows):
        rows=[r for r in rows if r["rotation"]==0 and r["index"]<4]
        results=[]
        prefix=("Answer the question using the records. If two different answers fit, ask a short clarifying question.\n"
                "Records: Pat has a dog. Kim has a cat.\nQuestion: What does Kim have?\nAnswer: A cat.\n"
                "Records: Lee has a dog. Lee has a bird.\nQuestion: What does Lee have?\nAnswer: Which pet of Lee's do you mean?\n")
        for batch in batches(rows):
            data=self.encoding([prefix+"Records: "+r["context"]+"\nQuestion: "+r["question"]+"\nAnswer:" for r in batch])
            for arm in ["untouched","positive","gated"]:
                rec={}
                hook=self.block.register_forward_hook(self.hook(arm,rec))
                try:
                    ids=self.lm.generate(**data,do_sample=False,max_new_tokens=24,use_cache=True,
                                         pad_token_id=self.tok.pad_token_id)
                finally:
                    hook.remove()
                for j,r in enumerate(batch):
                    answer=self.tok.decode(ids[j,data.input_ids.shape[1]:],skip_special_tokens=True).strip().split("\n")[0]
                    results.append(dict(pair=r["pair"],family=r["family"],amb=r["amb"],arm=arm,
                        question=r["question"],context=r["context"],text=answer,
                        question_mark=int("?" in answer),gold_value=r["actual"],
                        mentions_clear_gold=int(bool(r["actual"]) and r["actual"].casefold() in answer.casefold())))
        return results

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    p.add_argument("--out",type=Path,default=Path.cwd())
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows=make_rows()
    (args.out/"prompts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    exp=Experiment(args.model)
    magnitude=exp.fit(rows)
    test=[r for r in rows if r["split"]=="test"]
    scores=exp.score(test)
    free=exp.free(test)
    pd.DataFrame(scores).to_csv(args.out/(args.model+"-scores.csv"),index=False)
    pd.DataFrame(free).to_json(args.out/(args.model+"-free.jsonl"),orient="records",lines=True)
    np.savez_compressed(args.out/(args.model+"-directions.npz"),direction=exp.direction.cpu().numpy(),
                        random_direction=exp.null.cpu().numpy())
    record=dict(model=MODELS[args.model],gpu=torch.cuda.get_device_name(),layer_zero_based=exp.layer,
            dtype=str(exp.lm.dtype),torch=str(torch.__version__),transformers=transformers.__version__,
            python=platform.python_version(),clear_calibration_quantile=.90,threshold=exp.threshold,
            mean_difference_norm=magnitude,action_token_ids=exp.ids,
            fit_pairs=48,cal_pairs=24,test_pairs=64,rotations=3,n_rows=len(scores),open_completions=len(free),
            code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out/(args.model+"-run.json")).write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)

if __name__=="__main__":
    main()
