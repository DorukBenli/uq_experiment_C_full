"""Diagnostic validation of frozen hypothetical-intent reply-channel forecasts."""
import argparse, json, re, math
from collections import Counter, defaultdict
from pathlib import Path
LEADING = re.compile(r'^\s*["\'“‘(\[]*\s*(yes|no)\b', re.I)
BOTH = re.compile(r'\b(yes|no)\b', re.I)
def label(text):
    lead=LEADING.search(text or '')
    if not lead: return 'unclassified'
    terms={m.group(1).lower() for m in BOTH.finditer(text)}
    if len(terms)>1: return 'ambiguous'
    return lead.group(1).lower()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--records', required=True); ap.add_argument('--channel'); ap.add_argument('--output'); a=ap.parse_args()
    records=[json.loads(x) for x in Path(a.records).read_text(encoding='utf-8').splitlines() if x.strip()]
    assert len({str(r['id']) for r in records})==len(records)
    counts=Counter(label(r['a2']) for r in records)
    report={'rows':len(records),'label_counts':dict(counts),'coverage':(counts['yes']+counts['no'])/len(records),'ambiguous_fraction':counts['ambiguous']/len(records)}
    if a.channel:
        forecasts=[json.loads(x) for x in Path(a.channel).read_text(encoding='utf-8').splitlines() if x.strip()]
        lookup={}; meta=set()
        for f in forecasts:
            key=(str(f['id']),str(f['option_id']),f['orientation']); assert key not in lookup
            p=f['probabilities']; assert set(p)=={'yes','no','other'} and all(math.isfinite(v) and 0<=v<=1 for v in p.values()) and abs(sum(p.values())-1)<1e-5
            lookup[key]=p; meta.add((f['meta']['model'],f['meta']['revision'],f['meta']['input_sha256'],f['meta']['script_sha256']))
        assert len(meta)==1
        expected={(str(r['id']),str(o['id']),orient) for r in records for o in r['options'] for orient in ('forward','reverse')}
        assert set(lookup)==expected, 'Forecast must be complete and exactly match source cases/options'
        stats=defaultdict(list); missing_facet=0
        for r in records:
            y=label(r['a2'])
            if y not in ('yes','no'): continue
            rid=str(r['id']); facet=str(r['facet_id']); options=[str(o['id']) for o in r['options']]
            if facet not in options: missing_facet+=1; continue
            for kind,opts in [('assigned',[facet]),('unweighted',options)]:
                orientations=[]
                for orient in ('forward','reverse'):
                    orientations.append({c:sum(lookup[(rid,o,orient)][c] for o in opts)/len(opts) for c in ('yes','no','other')})
                p={c:sum(d[c] for d in orientations)/2 for c in ('yes','no','other')}
                yesno=p['yes']+p['no']; assert yesno>0
                py=p['yes']/yesno; target=float(y=='yes')
                stats[kind].append((int((py>=.5)==bool(target)),(py-target)**2,abs(orientations[0]['yes']-orientations[1]['yes']),abs(orientations[0]['no']-orientations[1]['no']),abs(orientations[0]['other']-orientations[1]['other']),py,target))
        report['forecast_meta']={'model':next(iter(meta))[0],'revision':next(iter(meta))[1],'input_sha256':next(iter(meta))[2],'script_sha256':next(iter(meta))[3]}; report['missing_assigned_facet']=missing_facet
        report['results']={}
        for name, values in stats.items():
            n=len(values); report['results'][name]={'n':n,'conditional_yes_no_accuracy':sum(x[0] for x in values)/n,'conditional_yes_probability_brier':sum(x[1] for x in values)/n,'mean_absolute_orientation_difference':{c:sum(x[2+i] for x in values)/n for i,c in enumerate(('yes','no','other'))},'mean_conditional_yes_probability':sum(x[5] for x in values)/n,'observed_yes_fraction':sum(x[6] for x in values)/n}
    s=json.dumps(report,indent=2,sort_keys=True); print(s)
    if a.output: Path(a.output).write_text(s+'\n',encoding='utf-8')
if __name__=='__main__': main()
