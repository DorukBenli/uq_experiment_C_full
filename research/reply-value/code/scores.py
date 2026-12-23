"""Decision scores for a fixed prior, hypothetical reply channel and optional reader."""
import numpy as np


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    z = x.sum(axis=-1, keepdims=True)
    if not (np.isfinite(x).all() and (x >= 0).all() and (z > 0).all()):
        raise ValueError("invalid probability mass")
    return x / z


def H(x):
    return -(x * np.log(np.maximum(1e-300, x))).sum(axis=-1)


def js(a, b):
    return max(0., H((a+b)/2) - (H(a)+H(b))/2)


def clean(s):
    if s < -1.e-10:
        raise ValueError("negative information")
    return 0. if s < 1.e-12 else float(s)


def gain(p, c):
    return clean((p[:, None]*c).max(axis=0).sum()-p.max())


def decision(p, c, reader=None):
    """The last column is the coarsened 'other' reply, in canonical order."""
    p, c = unit(p), unit(c)
    if c.ndim != 2 or p.shape != (len(c),):
        raise ValueError("unaligned candidate sets")
    joint = p[:, None]*c
    m = joint.sum(axis=0)
    best = joint.max(axis=0)
    b = gain(p, c)
    u = 1-p.max()
    extra = m[-1]-best[-1]
    assert b <= b+extra+1.e-12 <= u+2.e-12
    out = dict(B=b, MI=clean(H(m)-p@H(c)), U=u, entropy=H(p),
               refine_half=b+.5*extra, refine_all_other=b+extra,
               reveal_half=.5*(b+u), weak=gain(p, (c+m)/2),
               tempered=gain(unit(np.sqrt(p)), c))
    if reader is not None:
        rows = np.asarray(reader)
        assert rows.shape == m.shape and min(rows) >= 0 and max(rows) < len(p)
        chosen = joint[rows, np.arange(len(m))]
        regret = (best-chosen).sum()
        g = float(chosen.sum()-p.max())
        out['G'] = 0. if abs(g)<1e-12 else g
        assert abs((b-g) - regret) < 2.e-12 and g <= b+1.e-12
    return out


def allocation(s, groups, rate=.5):
    """Fractional cutoff ties, with exactly rate*N draws in expectation per group."""
    s = np.asarray(s)
    assert np.isfinite(s).all() and 0 <= rate <= 1
    w = np.zeros(len(s))
    for ix in groups:
        k = len(ix)*rate
        if k == 0: continue
        z = s[ix]
        cut = np.sort(z)[-int(np.ceil(k))]
        above = z > cut
        eq = z == cut
        w[ix] = above + eq*((k-above.sum())/eq.sum())
        assert abs(w[ix].sum()-k) < 1e-9
    return w
