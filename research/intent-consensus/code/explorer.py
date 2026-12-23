"""Create an offline view of exact crossings and intervening constant allocations."""
from pathlib import Path
import csv, json
from fractions import Fraction as F
here=Path(__file__).resolve().parents[1]
folder=here/'experiments/results'
with (folder/'blend-curve.csv').open(encoding='utf8',newline='') as f:
    rows=list(csv.DictReader(f))
arms=['qwen-turn2','llama-turn2','qwen-turn3','llama-turn3']
stats=json.loads((folder/'blend.json').read_text(encoding='utf8'))
base=json.loads((folder/'evidence.json').read_text(encoding='utf8'))['arms']
points=[F(x['a_fraction']) for x in rows]
assert points[0]==0 and points[-1]==1 and points==sorted(set(points))
assert all(2*points[k]==points[k-1]+points[k+1] and rows[k]['type']=='midpoint' for k in range(1,len(points),2))
grid=[[float(a),str(a)]+[100*float(r[name]) for name in arms] for a,r in zip(points,rows)]
assert not any(all(v>0 for v in z[2:]) for z in grid)
lookup=[]
for j,k in enumerate(arms):
    result=stats['arms'][k]
    assert abs(max(v[j+2] for v in grid)-100*result['oracle_gain'])<1.e-10
    length=sum(points[i+1]-points[i-1] for i in range(1,len(points),2) if grid[i][j+2]>0)
    assert abs(float(length)-result['positive_interval_length'])<1.e-10
    v=result['crossfit_vs_H']
    record=base[k.replace('-','_')]['comparisons']['H']['accuracy']
    lookup.append([record['mean']*100,100*v['mean'],*[100*x for x in v['ci95']]])
html="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Can a second judgment improve on entropy?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f4ef;color:#152f3c;font:16px/1.48 system-ui,sans-serif}main{max-width:1040px;margin:auto;padding:32px 26px}h1{font:500 clamp(29px,4vw,46px)/1.12 Georgia,serif;margin:10px 0 15px;letter-spacing:-.02em}h2{font-size:20px;margin:0 0 8px}.kicker{font:bold 12px/1.3 system-ui;letter-spacing:.14em;color:#116660}p{max-width:82ch;margin:8px 0 12px}.panel,article{background:white;border:1px solid #d7dddc;border-radius:14px;padding:19px}.panel{margin:20px 0 14px}.row,.axis{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.axis,.caption,footer{color:#546876;font-size:14px}.big{font:600 26px/1.3 system-ui;font-variant-numeric:tabular-nums}input{width:100%;margin:12px 0 0;accent-color:#096c63}button{background:#fafbf9;color:inherit;font:inherit;font-size:14px;cursor:pointer;border-radius:7px;border:1px solid #9db0b5;padding:6px 10px}button:hover{background:#e9f3f1}svg{width:100%;display:block}svg text{fill:#536b77;font-size:12px}.tag{font-size:14px;font-weight:600;color:#146058}.result{font-variant-numeric:tabular-nums;font-size:14px}.callout{border-left:4px solid #32736e;padding:6px 14px;margin:22px 0 10px}footer{padding:12px 0 22px}a{color:#116660}
@media(max-width:710px){.grid{grid-template-columns:1fr}main{padding:20px 12px}.panel,article{padding:14px}.big{font-size:22px}}
</style></head>
<body><main>
<div class="kicker">CLARIQ &nbsp; / &nbsp; 51 TOPICS &nbsp; / &nbsp; 50% QUESTION BUDGET</div>
<h1>Can a second judgment improve on entropy?</h1>
<p>Rank each conversation twice. First, measure how spread out the model’s probabilities are. Then ask the model whether the user’s words support its current choice over the alternatives. Mix the two ranks and ask in the highest-ranked half of each topic.</p>
<section class="panel">
<div class="row"><label for="a"><b>Weight on insufficient evidence</b></label><output id="weight" class="big"></output></div>
<input id="a" type="range" min="0" max="1000" step="1" value="500">
<div class="axis"><span>0% · Entropy only</span><span>100% · Evidence only</span></div>
<div class="row" style="margin-top:13px"><div><button id="prev" aria-label="Previous exact case">←</button> <button id="center">Equal weights</button> <button id="next" aria-label="Next exact case">→</button></div><span class="tag" id="position"></span></div>
<div class="caption" style="margin-top:8px">Use the arrows to visit each exact crossing and interval. At a tied cutoff, the remaining questions are shared equally.</div>
</section>
<h2>Accuracy difference from entropy</h2>
<p class="caption">The horizontal axis is the evidence weight. The vertical axis shows percentage points. A positive difference favors the blend. Dots mark exact boundary values when they differ from nearby intervals.</p>
<div class="grid" id="charts"></div>
<div class="callout"><b>No shared weight improved all four results.</b> On Qwen’s second exchange even the best choice in hindsight only matched entropy. Llama’s second exchange showed a gain at equal weights, driven by seven topics. The evidence for a general improvement remains weak.</div>
<footer>The curves use observed outcomes for every fixed weight. Each held-out comparison chooses the weight on the other 50 topics. Brackets give 95% paired topic bootstrap intervals conditional on those fits. The two readers share the same 450 second and 449 third exchanges. These are exploratory results on assigned goals. <a href="amendment.md">Method</a> · <a href="experiments/results/blend-curve.csv">Data</a></footer>
</main><script>
const g=GRID_HERE, stats=STATS_HERE, $=id=>document.getElementById(id);
const x=a=>42+375*a,y=v=>111-103*v, fmt=v=>(v>0?'+':'')+v.toFixed(2), line=(a,b,c,d,s,w=1)=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+s+'" stroke-width="'+w+'"/>';
let idx=0;
['Qwen · Turn 2','Llama · Turn 2','Qwen · Turn 3','Llama · Turn 3'].forEach((label,j)=>{
 const col=j%2?'#994621':'#006d65', z=j+2;
 let pic='';
 for(const v of [-.5,0,.5,1]) pic+=line(42,y(v),417,y(v),v===0?'#81949a':'#dfe6e7')+'<text x="34" y="'+(y(v)+4)+'" text-anchor="end">'+(v>0?'+':'')+v+'</text>';
 for(const t of [0,.25,.5,.75,1])pic+='<text x="'+x(t)+'" y="188" text-anchor="middle">'+(100*t)+'%</text>';
 for(let i=1;i<g.length;i+=2){
  pic+=line(x(g[i-1][0]),y(g[i][z]),x(g[i+1][0]),y(g[i][z]),col,2.6);
  if(i>1)pic+=line(x(g[i-1][0]),y(g[i-2][z]),x(g[i-1][0]),y(g[i][z]),col,.6);
 }
 for(let i=0;i<g.length;i+=2){
  if(i===0||i===g.length-1||g[i][z]!==g[i-1][z]||g[i][z]!==g[i+1][z])pic+='<circle cx="'+x(g[i][0])+'" cy="'+y(g[i][z])+'" r="2.2" stroke="'+col+'" fill="white"/>';
 }
 const b=stats[j];
 $('charts').insertAdjacentHTML('beforeend','<article><div class="row"><b>'+label+'</b><span class="big" style="color:'+col+'" id="v'+j+'"></span></div><div class="caption" id="note'+j+'"></div><svg viewBox="0 0 446 200" aria-label="'+label+' accuracy change by weight" role="img">'+pic+'<g id="mark'+j+'"></g></svg><div class="result">Held-out change &nbsp; <b>'+fmt(b[1])+'</b> ['+fmt(b[2])+', '+fmt(b[3])+']</div></article>');
});
function show(i,a=g[i][0]){
 idx=i;
 $('weight').textContent=(100*a).toFixed(2)+'%';
 $('position').textContent=i%2?'Between '+g[i-1][1]+' and '+g[i+1][1]:'Exact weight '+g[i][1];
 $('a').value=Math.round(a*1000);
 for(let j=0;j<4;j++){
  let gain=g[i][2+j],base=stats[j][0];
  $('v'+j).textContent=fmt(gain)+' pp';
  $('note'+j).textContent='Entropy '+base.toFixed(2)+'%   ·   Blend '+(base+gain).toFixed(2)+'%';
  $('mark'+j).innerHTML=line(x(a),6,x(a),168,'#6e8191',1.2)+'<circle cx="'+x(a)+'" cy="'+y(gain)+'" r="5.6" fill="#162d43" stroke="white" stroke-width="2"/>';
 }
}
function select(a){
 let i=0;while(i<g.length-1&&g[i][0]<a-1e-12)i+=2;
 show(Math.abs(a-g[i][0])<1e-12?i:i-1,a);
}
$('a').oninput=e=>select(Number(e.target.value)/1000);
$('prev').onclick=()=>show(Math.max(0,idx-1)); $('next').onclick=()=>show(Math.min(g.length-1,idx+1));
$('center').onclick=()=>select(.5);select(.5);
</script></body></html>"""
(here/'weight-explorer.html').write_text(html.replace('GRID_HERE',json.dumps(grid)).replace('STATS_HERE',json.dumps(lookup)),encoding='utf8')
print('Verified',len(grid),'crossing and interval cases.')
