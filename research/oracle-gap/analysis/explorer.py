"""Offline budget comparison from verified estimates. No conversation text or model outputs."""
from pathlib import Path
import sys,json
from display_results import names,read

TEMPLATE="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ClariQ | Comparing clarification budgets</title>
<style>
*{box-sizing:border-box}body{background:#f2f4f5;color:#173249;font:16px/1.5 system-ui,sans-serif;margin:0}
main{max-width:950px;margin:26px auto;padding:28px 40px 34px;background:white;border-radius:18px}h1{font-size:clamp(27px,4vw,39px);letter-spacing:-1.1px;line-height:1.15;margin:10px 0}
.tag{font-size:12px;font-weight:740;color:#00675d;letter-spacing:1.3px}p{max-width:800px;color:#45596b;margin:12px 0}section{display:flex;gap:16px;flex-wrap:wrap;align-items:center;margin:23px 0}select,button{background:white;border:1px solid #8aa0ad;color:#18364d;padding:8px 12px;font:inherit;border-radius:7px;cursor:pointer}button[aria-pressed=true]{color:white;background:#075e5c;border-color:#075e5c}button:focus-visible,select:focus-visible{outline:3px solid #edaa50}#budget{display:flex;gap:4px;flex-wrap:wrap}
h2{font-size:18px;margin:18px 0 10px}.overview{padding:14px 16px;border-left:4px solid #007a73;background:#eef7f6;font-size:17px}.row{display:grid;grid-template-columns:minmax(115px,1.45fr) minmax(84px,2.8fr) 66px 78px;align-items:center;min-height:36px;font-size:15px;gap:12px;font-variant-numeric:tabular-nums}
.row>span:nth-child(n+3){text-align:right}.track{height:11px;background:#f0f3f5;border-radius:5px}.track i{display:block;height:100%;background:#8aabc1;border-radius:5px}.oracle i{background:#293f54}.joint i{background:#077970}.alt i{background:#b4562d}.oracle,.joint{font-weight:650}.header{font-size:12px;font-weight:700;color:#45596b;border-bottom:1px solid #dae2e6}.note{font-size:14px;border-top:1px solid #dae2e6;padding-top:12px}.caption{font-size:13px} @media(max-width:650px){main{margin:0;padding:22px 15px}.row{font-size:12px;gap:5px;grid-template-columns:116px 1fr 51px 57px}.header{font-size:11px}button{padding:7px 10px}}
</style><main><div class="tag">CLARIQ &nbsp; / &nbsp; 450 EXCHANGES &nbsp; / &nbsp; 51 TOPICS</div>
<h1>How close can we get to hindsight?</h1>
<p>Choose a reader and the share of conversations that receive the second question. Everyone else gets the reader’s original direct answer. Accuracy measures whether the reader selected the assigned intent.</p>
<section><label>Reader &nbsp;<select id="model"></select></label><div role="group" aria-label="Question budget" id="budget"></div></section>
<div class="overview" id="summary" aria-live="polite"></div>
<h2>Accuracy at the selected budget</h2>
<div class="row header"><span>Ranking</span><span id="range"></span><span>Accuracy</span><span>Gap (pp)</span></div>
<div id="chart"></div>
<p class="caption">Gap is the difference from the episode oracle in percentage points. All rows use the same reader and recorded replies. Only the budget of 50% was primary.</p>
<p class="note"><b>How to read the ceilings.</b> The episode oracle knows which answers each reply fixes or harms. The history oracle must treat identical visible cases alike. Both require outcomes unavailable when deciding whether to ask.</p>
<p class="caption">The joint predictor uses scalar uncertainty features and hidden states, fitted on other topics. The training target is the signed change in correctness. Topic averages are equally weighted. These are descriptive point estimates, with paired uncertainty for the main comparisons in the accompanying analysis.</p>
</main>
<script>
const data=__DATA__, model=document.querySelector('#model'), budgets=[10,25,50,75,90];
const choices={oracle:'Episode oracle',history:'History oracle',joint:'Joint predictor',scalar:'Scalar probe',hidden:'Hidden probe',joint_risk:'Error-risk probe',H:'Entropy',error:'1 − max probability',ensemble_H:'Cue entropy',B:'Bayes gain',B_H:'Bayes, entropy ties',MI:'Mutual information',random:'Random selection'};
for(const key of Object.keys(data)){model.add(new Option(key,key))}
model.value='Qwen3 4B';let pct=50;
for(const b of budgets){let el=document.createElement('button');el.textContent=b+'%';el.onclick=()=>{pct=b;render()};document.querySelector('#budget').append(el)}
function render(){
 document.querySelectorAll('button').forEach((el,i)=>el.setAttribute('aria-pressed',String(budgets[i]===pct)));
 const v=data[model.value][String(pct/100)],keys=Object.keys(choices);
 const lo=Math.floor(Math.min(...keys.map(k=>v[k]))/5)*5-2,hi=100;
 document.querySelector('#range').textContent=lo+'% – 100%';
 let gain=v.joint-v.random;
 document.querySelector('#summary').textContent='The joint predictor scores '+v.joint.toFixed(2)+'%, '+Math.abs(gain).toFixed(2)+' points '+(gain>=0?'above':'below')+' random selection and '+(v.oracle-v.joint).toFixed(2)+' points below the episode oracle.';
 let rows='';
 for(const k of keys){let style=['oracle','history'].includes(k)?'oracle':k==='joint'?'joint':k==='H'?'alt':'';
 rows+='<div class="row '+style+'"><span>'+choices[k]+'</span><span class="track"><i style="width:'+((v[k]-lo)/(hi-lo)*100)+'%"></i></span><span>'+v[k].toFixed(2)+'%</span><span>'+(Math.max(0,v.oracle-v[k])).toFixed(2)+'</span></div>'}
 document.querySelector('#chart').innerHTML=rows;
}
model.onchange=render;render();
</script></html>"""
def export(folder,out):
    data={name:read(folder,key+'.json')['budget'] for key,name in names.items()}
    for d in data.values():
        assert set(d)=={'0.1','0.25','0.5','0.75','0.9'}
        for v in d.values():
            assert min(v.values())>=0 and max(v.values())<=v['oracle']+1.e-8
    with out.open('x',encoding='utf8') as f:f.write(TEMPLATE.replace('__DATA__',json.dumps(data,allow_nan=False)))
if __name__=='__main__':export(Path(sys.argv[1]),Path(sys.argv[2]))
