"""Check the original reader and new forecasts, then build the aligned score arrays."""
import ast
from pathlib import Path
import hashlib
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scores import unit, H, js, gain, decision

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
ORIGINAL = HERE/'local-data'
RECORDS = ORIGINAL/'records.jsonl'
if not RECORDS.exists():
    RECORDS = ROOT.parent/'tmp/ask-again-clariq/records.jsonl'
if not (ORIGINAL/'qwen.jsonl').exists():
    ORIGINAL = ROOT.parent/'research/ask-again-continuation/experiments/results'
GPU = HERE/'gpu'
OUT = HERE/'experiments/results'
CATS = ('yes','no','other')
ARCHIVE = dict(qwen='08c429c5a01b94f141f1ef6898ca781cb13f0c792a2842edb90a9860be5c8c6d',
               llama='0512f01b1e1a80676fb446e9c31d0170e7f60a1328ec87a59cbb490a4adadf77')
BLIND = '81fc8b75e6c14334675fdddc0cb3b5b757217a806ec094c6e42a0c783fbe131a'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False, indent=2, default=lambda x:x.item())+'\n',encoding='utf8')


def prompt_fn():
    # Use the exact prompt builder without importing the GPU framework.
    tree = ast.parse((GPU/'channel_v2.py').read_text(encoding='utf8'))
    tree.body = [n for n in tree.body if isinstance(n,ast.Assign) or getattr(n,'name',None)=='prompt']
    scope = {}
    exec(compile(tree, 'channel_v2.py','exec'),scope)
    return scope['prompt'], scope['MODELS']


def load_data(model):
    src = ORIGINAL/f'{model}.jsonl'
    assert digest(src)==ARCHIVE[model]
    assert digest(RECORDS)=='7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'
    raw = load(RECORDS)
    prior = load(src)
    blind = [{k:r[k] for k in ('id','request','q1','a1','q2','options')} for r in raw]
    payload = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in blind)
    assert hashlib.sha256(payload.encode()).hexdigest()==BLIND
    key = lambda r:r['id']
    assert len(set(map(key,raw)))==len(raw)==len(prior)==450
    channel = load(GPU/f'{model}-full-01.jsonl')
    reader = load(GPU/f'{model}-reader-full-01.jsonl')
    make, pins = prompt_fn()
    for data,script in ((channel,'channel_v2.py'),(reader,'reader.py')):
        meta = data[0]['meta']
        assert all(m['meta']==meta for m in data)
        assert (meta['model'],meta['revision'])==pins[model]
        assert meta['input_sha256']==BLIND
        assert meta['script_sha256']==hashlib.sha256((GPU/script).read_text(encoding='utf8').encode()).hexdigest()
    assert list(map(key,raw))==list(map(key,prior))==list(map(key,reader))
    assert len(channel)==4932
    it = iter(channel)
    for x,r,s in zip(blind,prior,reader):
        assert r['meta']['revision']==pins[model][1] and r['meta']['input_sha256']==digest(RECORDS)
        ids = [o['id'] for o in x['options']]
        c = []
        for o in x['options']:
            both = []
            for reverse in (False,True):
                row = next(it)
                prompt,order = make(x,o,reverse)
                assert row['prompt_sha256']==hashlib.sha256(prompt.encode()).hexdigest()
                assert row['id']==x['id'] and row['option_id']==o['id'] and row['order']==order
                assert row['orientation']==('reverse' if reverse else 'forward')
                assert 0 < row['menu_mass'] < 1.00002
                z = np.array([row['group_logits'][j] for j in CATS])
                p = np.array([row['probabilities'][j] for j in CATS])
                assert abs(p.sum()-1)<1.e-6 and np.allclose(unit(np.exp(z-z.max())),p,atol=1.e-7)
                both.append(unit(p))
            c.append(both)
        for a in CATS[:2]:
            f,rev,m = (s[a][j] for j in ('forward','reverse','mean_probs'))
            assert list(f)==list(rev)[::-1]==list(m)==ids
            assert all(abs(sum(v.values())-1)<1.e-6 and min(v.values())>=0 for v in (f,rev,m))
            assert all(abs(m[i]-(f[i]+rev[i])/2)<1.e-12 for i in ids)
        x['prior'] = r['stages']['pre']
        x['qonly'] = r['stages']['question_only']
        x['probe'] = r['probe_balanced_mid']
        x['ask'] = r['ask']['mean_ask_probability']
        x['reader'] = {a:s[a]['mean_probs'] for a in CATS[:2]}
        x['channel'] = np.asarray(c)
    assert next(it,None) is None
    return blind, raw, prior


def top(probs):
    return min(probs, key=lambda k:(-probs[k],k))


def features(x):
    # This function never receives gold, post, or reply text.
    assert set(x)==set('id request q1 a1 q2 options prior qonly probe ask reader channel'.split())
    ids = [o['id'] for o in x['options']]
    pre = x['prior']
    assert list(pre['mean_probs'])==ids
    prob = lambda stage:unit([stage['mean_probs'][j] for j in ids])
    p,q = prob(pre),prob(x['qonly'])
    fwd,rev = (unit(pre[k]['probs']) for k in ('forward','reverse'))
    assert pre['forward']['option_ids']==ids==pre['reverse']['option_ids'][::-1]
    assert np.allclose((fwd+rev[::-1])/2,p)
    c = x['channel'].mean(axis=1)
    k = ids.index(top(pre['mean_probs']))
    acts = [ids.index(top(x['reader'][a])) for a in CATS[:2]] + [k]
    scores = decision(p,c,acts)
    vec = TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,strip_accents='unicode')
    mat = vec.fit_transform([o['text'] for o in x['options']])
    lex = np.sort((mat@vec.transform([' '.join(x[k] for k in ('request','q1','a1'))]).T).toarray().ravel())
    wh = x['q2'].lower().split()[0] in 'what why which how when where who whom whose'.split()
    scores.update(order_js=js(fwd,rev[::-1]), words=-len(x['a1'].split()),
                  next_token=np.mean([pre[k]['full_vocab_entropy_nats'] for k in ('forward','reverse')]),
                  ask=x['ask'], probe=x['probe'], lexical=lex[-2]-lex[-1],
                  margin=np.sort(p)[-2]-p.max(), q_entropy=H(q), q_shift=np.abs(p-q).sum()/2,
                  B_forward=gain(p,x['channel'][:,0]),B_reverse=gain(p,x['channel'][:,1]),
                  B_wh_null=0. if wh else scores['B'],null=0.)
    return scores,p,c,wh
