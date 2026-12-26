"""Plot estimates from the finished analysis. Requires matplotlib, not model access."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DARK = "#122c40"
MUTED = "#526876"
GREEN = "#007668"
BLUE = "#1e55a4"
ORANGE = "#b64a18"


def plot_layers(root=ROOT):
    main = pd.read_csv(root/"tables/primary.csv")
    visible = pd.read_csv(root/"tables/layer-slices.csv")
    main = main[(main.estimate=="methods") & (main.cohort=="development") & (main.condition=="all")]
    visible = visible[(visible.outcome=="benefit") & (visible.cohort=="development")]
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.45),sharey=True)
    fig.subplots_adjust(top=.69,bottom=.19,left=.08,right=.971,wspace=.12)
    title="Does a prompt representation predict when clarification helps?"
    fig.text(.039,.926,title,color=DARK,size=16,weight="bold")
    fig.text(.04,.862,"Grouped validation on time questions. Each point uses the same held-out families.",
             color=MUTED,size=11.3)
    details=[("all","All evidence layouts",BLUE,"o"),("visible","Both records visible",GREEN,"s"),
             ("visible_source","Visible, original year assignments",ORANGE,"^")]
    annotation = []
    for axis,name,depth in zip(axes,("llama","qwen"),(32,28)):
        axis.set_axisbelow(True)
        axis.grid(axis="y",color="#e2e9ea",lw=.75)
        axis.axhline(.5,color="#8a9da7",lw=1,linestyle=(0,(4,3)))
        axis.set_ylim(.445,.963)
        axis.set_yticks([.5,.6,.7,.8,.9])
        axis.set_xlim(-.38,3.38)
        axis.set_xticks(range(4),["8","16","24",str(depth)])
        axis.tick_params(colors=MUTED,labelsize=10.5,length=0,pad=8)
        axis.set_title({"llama":"Llama 3.1 8B","qwen":"Qwen2.5 7B"}[name],color=DARK,
                       size=12.6,weight="bold",loc="left",pad=10)
        axis.set_xlabel("Transformer block",size=10.5,color=MUTED,labelpad=8)
        for side in ("left","top","right"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#d6e1e3")
        for i,(level,label,color,marker) in enumerate(details):
            if level=="all":
                data=main[main.reader==name]
                field="benefit_auc"
            else:
                data=visible[(visible.reader==name)&(visible.slice==level)]
                field="auc"
            rows=data.set_index("method").loc[["E3_L8","E3","E3_L24","E3_last"]]
            mu,lo,hi=[rows[field+suffix].to_numpy() for suffix in ("","_lo","_hi")]
            x=np.arange(4)+(i-1)*.085
            e=axis.errorbar(x,mu,yerr=[mu-lo,hi-mu],fmt=marker+"-",color=color,
                       elinewidth=1.1,capsize=3,markersize=6,lw=1.65,markeredgecolor="white",
                       markeredgewidth=.7,label=label)
            if name=="llama":
                annotation.append(e)
        if name=="qwen":
            axis.annotate("0.526", (1,.5261),xytext=(-4,-23),textcoords="offset points",
                          color=GREEN,ha="center",weight="bold",size=9.5)
            axis.annotate("0.804", (2,.8041),xytext=(4,-25),textcoords="offset points",
                          color=GREEN,ha="center",weight="bold",size=9.5)
    axes[0].set_ylabel("Benefit AUROC",color=MUTED,size=11,labelpad=12)
    fig.legend(annotation,[t[1] for t in details],loc="upper left",bbox_to_anchor=(.033,.823),
               ncol=3,frameon=False,fontsize=10.2,labelcolor=DARK,handletextpad=.6,columnspacing=1.6)
    fig.text(.04,.035,"95% intervals resample 184 families. Dashes indicate chance. Layer 16 was fixed in advance.",
             size=9.6,color=MUTED)
    fig.savefig(root/"tables/temporal-layers.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot_layers()
