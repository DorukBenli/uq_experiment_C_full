import json,hashlib,collections,pathlib
p=pathlib.Path(__file__).resolve().parents[2]/'reply-value/local-data/records.jsonl'
raw=p.read_bytes(); rows=[json.loads(x) for x in raw.splitlines() if x.strip()]
assert hashlib.sha256(raw).hexdigest()=='7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'
assert len(rows)==450 and len({r['topic_id'] for r in rows})==51 and len({r['id'] for r in rows})==450
menus={}
for r in rows:
 assert all(isinstance(r[k],str) and r[k].strip() for k in ('id','topic_id','facet_id','request','q1','a1','q2','a2'))
 opts=r['options']; ids=[o['id'] for o in opts]
 assert 2<=len(opts)<=8 and len(ids)==len(set(ids)) and r['facet_id'] in ids
 assert all(o['text'].strip() for o in opts)
 assert ids==sorted(ids,key=lambda f:hashlib.sha256(f"ask-again/option/{r['topic_id']}/{f}".encode()).hexdigest())
 menu=tuple((o['id'],o['text']) for o in opts)
 assert menus.setdefault(r['topic_id'],menu)==menu
hist=collections.Counter((r['topic_id'],r['request'],r['q1'],r['a1'],r['q2'],tuple((o['id'],o['text']) for o in r['options'])) for r in rows)
requests=collections.defaultdict(set)
for r in rows: requests[r['request']].add(r['topic_id'])
cross={k:sorted(v) for k,v in requests.items() if len(v)>1}
print(json.dumps({'sha256':hashlib.sha256(raw).hexdigest(),'rows':len(rows),'topics':len(menus),'options_total':sum(len(r['options']) for r in rows),'menu_sizes':dict(sorted(collections.Counter(len(v) for v in menus.values()).items())),'visible_histories':len(hist),'repeated_history_groups':sum(v>1 for v in hist.values()),'episodes_in_repeats':sum(v for v in hist.values() if v>1),'repeat_multiplicities':dict(sorted(collections.Counter(v for v in hist.values() if v>1).items())),'cross_topic_exact_requests':cross,'q3_a3_nonempty':sum(bool(r['q3'].strip() and r['a3'].strip()) for r in rows)},indent=2,ensure_ascii=False))
