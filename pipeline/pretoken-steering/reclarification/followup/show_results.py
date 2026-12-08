"""Display principal effects and comparator results from the saved summaries."""
import argparse
import json
from pathlib import Path


def short(x):
    if isinstance(x,dict): x=[x["estimate"],x["lo"],x["hi"]]
    return "/".join(f"{v:.3f}" for v in x)


def main(root):
    def load(name): return json.loads((root/name).read_bytes())
    transfer=load("transfer-summary.json")["runs"]
    for m,data in transfer.items():
        for k,block in data.items():
            ms=block["metrics"]
            print(m,k,"pairs",{met:short(s["different"]) for met,s in ms.items()})
            print(m,k,"single AUROC, budget",{met:(round(s["auc"]["estimate"],3),round(s["accuracy_at_half_budget"]["estimate"],3)) for met,s in ms.items()})
            if k=="factorial": print(m,k,"rare and different by stratum", {met:[short(s[i]) for i in ("rare_present","different_if_common_only","different_if_contains_rare")] for met,s in ms.items()})
        for k,v in load(m+"-causal.json")["summary"].items():
            print(m,k,"causal vs orth",{e:{f:short([r["projection_minus_orthogonal"]["mean"],*r["projection_minus_orthogonal"]["interval"]]) for f,r in fits.items()} for e,fits in v.items()})
    if not (root/"temporal-summary.json").is_file(): return
    for file,items in load("interact-summary.json")["runs"].items():
        for seed,x in items.items():
            print(file,seed,"interaction",{k:[short(v["difference_in_differences"]["positive_half_tie_fraction"]),
                         short(v["centered"]["different"])] for k,v in x["metrics"].items()})
    for m,r in load("temporal-summary.json").items():
        print(m,"temporal",{k:short(v["both_directions"]["concordance"]) for k,v in r["metrics"].items()})
    for m,test in load("external-summary.json").items():
        print(m,"external",{k:{q:short(v["auc"][q]) for q in ("original_mid","retrained_mid","self_ask","rare_present")} for k,v in test.items()})
    for m,test in load("goal-summary.json").items():
        print(m,"goal interaction",{k:short(v["both"]["interaction"]) for k,v in test["metrics"].items()})
        print(m,"private-minus-flexible",test["metrics"]["self_ask"]["both"]["private_minus_flexible"])
        print(m,"native",{k:(v["question_mark"],v["n"]) for k,v in test["native"]["by_arm"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    main(p.parse_args().root)
