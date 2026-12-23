"""Attribute the first blend interval and the equal blend to changes at the cutoff."""
import csv, json
from fractions import Fraction as F
from blend import OUT, ranks, weights, crossings, candidates, dump
from collections import Counter
from sensitivity import at
def diagnostic(name):
    def read(s):
        with (OUT/(name+s)).open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    c=read('-cases.csv')
    d=read('-D.csv')
    assert [x['id'] for x in c]==[x['id'] for x in d]
    groups=[]
    for t in sorted(set(x['topic'] for x in c)):
        ix=[j for j,row in enumerate(c) if row['topic']==t]
        h=ranks([float(c[j]['H']) for j in ix])
        u=ranks([float(d[j]['D']) for j in ix])
        y=[int(float(c[j]['post'])-float(c[j]['pre'])) for j in ix]
        groups.append((t,ix,h,u,y))
    first=min(set().union(*(crossings(h,u) for t,ix,h,u,y in groups))|{F(1)})
    result={'first_crossing':str(first)}
    for key,a in [('right_limit',first/2),('equal',F(1,2))]:
        repairs=harms=F(0)
        changed=0
        moves=[]
        details={}
        for t,ix,h,u,y in groups:
            old=weights(h,u,F(0))
            new=weights(h,u,a)
            local=F(0)
            for i,j in enumerate(ix):
                shift=new[i]-old[i]
                if not shift: continue
                changed+=1
                others=[ix[l] for l,k in enumerate(h) if h[i]==k]
                equal_input=len(set(c[k]['history_group'] for k in others))==1
                if key=='right_limit':
                    assert len(others)>1 and 0<old[i]<1
                if not y[i]: continue
                term=shift*y[i]/len(ix)
                local+=term
                if y[i]>0: repairs+=term
                else: harms+=term
                moves.append(dict(id=c[j]['id'],topic=t,change=y[i],shift=float(shift),
                                  tied=len(others),one_visible_input=equal_input))
            if local:details[t]=float(local)
            assert local==at(h,u,y,a)
        result[key]=dict(repair_contribution=float(repairs/51),harm_avoidance=float(harms/51),
                         delta=float((repairs+harms)/51),allocations_changed=changed,
                         flips_affected=len(moves),all_flips_in_tied_repeats=bool(moves) and all(
                             x['tied']>1 and x['one_visible_input'] for x in moves),
                         contributing_topics=details,transitions=moves)
    return result

if __name__=='__main__':
    arms=json.loads((OUT/'blend.json').read_text(encoding='utf8'))['arms']
    a={k:diagnostic(k) for k in arms}
    for k,v in a.items():
        assert abs(v['equal']['delta']-arms[k]['half_vs_H']['mean'])<1.e-12
        print(k,v['first_crossing'],v['right_limit']['delta'],v['right_limit']['all_flips_in_tied_repeats'],
              v['equal']['repair_contribution'],v['equal']['harm_avoidance'])
    dump(OUT/'cutoff.json',a)
