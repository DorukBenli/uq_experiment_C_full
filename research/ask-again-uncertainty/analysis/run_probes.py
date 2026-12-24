from probes import run,load_arm
import json
from pathlib import Path

if __name__=='__main__':
    base=Path(__file__).resolve().parents[1]
    results=base/'experiments/results'
    data=base.parents[1]/'pipeline/pretoken-steering/reclarification/followup_situated'
    for evidence in ['full','masked','reminder']:
        pattern='repeat-{}-full-study-*' if evidence=='reminder' else '{}-'+evidence+'-study-*'
        arms={model:load_arm(next(results.glob(pattern.format(model)))) for model in ['llama','qwen']}
        for model,(rows,h) in arms.items():
            other=arms['llama' if model=='qwen' else 'qwen'][0]
            tables,predictions=run(rows,other,h,data)
            path=base/'analysis'/f'corrected-probe-{model}-{evidence}.json'
            with path.open('x',encoding='utf8') as f:
                json.dump(dict(tables=tables,predictions=predictions),f,allow_nan=False)
            print(model,evidence,'random',tables['random'],{k:round(v[0],4) for k,v in tables['mean_prediction'].items()})
