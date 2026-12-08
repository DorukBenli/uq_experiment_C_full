"""Render the raw pre-answer readout across diagnostic controls and the human-goal test."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def point(ax,x,est,color,label=None):
    mean,lo,hi=np.asarray(est)*100
    ax.errorbar(x,mean,yerr=np.array([[mean-lo],[hi-mean]]),marker="o",ms=6,
                color=color,capsize=3,lw=1.7,label=label)


def render(root,path):
    load=lambda fn: json.loads((root/fn).read_text(encoding="utf-8"))
    transfer=load("transfer-summary.json")["runs"]
    interaction=load("interact-summary.json")["runs"]
    temporal=load("temporal-summary.json")
    goals=load("goal-summary.json")
    def triple(v): return [v["estimate"],v["lo"],v["hi"]]
    styles=[("llama","Llama-3.1-8B-Instruct","#145d81",-0.085),
            ("qwen","Qwen2.5-7B-Instruct","#b24e32",0.085)]
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.right":False,"axes.spines.top":False,
                         "axes.labelcolor":"#172938","xtick.color":"#263a48","ytick.color":"#263a48"})
    fig,axes=plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={"width_ratios":[1.4,1]})
    left,right=axes
    for name,label,color,offset in styles:
        original=1.0 if name=="llama" else 66/128
        left.scatter(offset,100*original,marker="D",s=32,color=color)
        for ix,ds in enumerate(["bridge","balanced","six","temporal"],1):
            if ds=="six":
                z=next(iter(interaction[name+"-six"].values()))
                out=triple(z["metrics"]["original_mid"]["raw"]["different"])
            elif ds=="temporal":
                out=temporal[name]["metrics"]["original_mid"]["both_directions"]["concordance"]
            else:
                out=triple(transfer[name][ds]["metrics"]["original_mid"]["different"])
            point(left,ix+offset,out,color,label if ix==1 else None)
        for ix,arm in enumerate(["unanimous","varying"]):
            d=goals[name]["metrics"]["self_ask"]["both"]["private_minus_flexible"][arm]
            point(right,ix+offset,d,color)
    left.set(ylim=(-4,105), xlim=(-.45,4.45), xticks=range(5),
             xticklabels=["Original\n4 records","Balanced\n4 records","Same facts\n8 records","New domains\n12 records","Historical\nbinding swap"],
             ylabel="Score moves toward the need for clarification (%)",
             title="Does the original hidden score follow the change?")
    left.axhline(50,color="#707a80",ls="--",lw=1,zorder=0)
    right.axhline(0,color="#707a80",ls="--",lw=1,zorder=0)
    right.set(xlim=(-.48,1.48),xticks=[0,1],xticklabels=["Matching hotels\nagree","Matching hotels\ndiffer"],
              ylabel="Private goal minus flexible goals (percentage points)",
              title="Does the user's goal change the ask decision?")
    for ax in axes:
        ax.grid(axis="y",alpha=.18); ax.set_axisbelow(True); ax.tick_params(axis="x",length=0,pad=8)
        ax.title.set_fontsize(12)
    handles,labels=left.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.5,.995))
    fig.text(.065,.016,"Points show observed estimates. Bars show 95% intervals over scenes or matched dialogue pairs. Diamonds reproduce the earlier pilot.",fontsize=9)
    fig.subplots_adjust(left=.072,right=.985,top=.82,bottom=.21,wspace=.32)
    fig.savefig(path,dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("path",type=Path)
    a=p.parse_args();render(a.root,a.path)
