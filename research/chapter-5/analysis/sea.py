"""Pre-reply uncertainty calculations for one prompt and one sampling seed.

SEA uses dense cross-scores. Hou's empirical MI and the three frequency
entropies use counts. Every logarithm is natural. The functions here consume
no task labels, realized replies, reference answers or correctness signals.
See ../sea-methods.md for the estimands, sampling units and worked examples.
"""
from numbers import Integral

import numpy as np


def _ids(values, ndim, name):
    x = np.asarray(values)
    if x.ndim != ndim or not x.size or x.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty rank-{ndim} integer array")
    if x.min() < 0 or int(x.max()) > np.iinfo(np.intp).max:
        raise ValueError(f"{name} must contain valid nonnegative IDs")
    return x.astype(np.intp, copy=False)


def _numbers(values, ndim, name):
    x = np.asarray(values)
    if x.ndim != ndim or not x.size or x.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a nonempty rank-{ndim} real array")
    return x.astype(np.float64, copy=False)


def _check_pool(draws, size):
    if draws.max() >= size or np.unique(draws).size != size:
        raise ValueError("Candidate IDs must cover exactly the pooled strings 0..K-1")


def _inputs(draws, log_prob, clusters):
    d = _ids(draws, 3, "draws")
    lp = _numbers(log_prob, 3, "log_prob")
    labels = _ids(clusters, 1, "clusters")
    if lp.shape != (*d.shape[:2], len(labels)):
        raise ValueError("Expected [M,Z,N] draws, [M,Z,K] log_prob and [K] clusters")
    _check_pool(d, len(labels))
    if np.isnan(lp).any() or np.any(lp > 0):
        raise ValueError("Log probabilities cannot contain NaNs or positive values")
    # A true structural zero may occur in another branch of a finite model.
    # It is impossible for that branch to have drawn the zero-probability item.
    if not np.isfinite(np.take_along_axis(lp, d, axis=2)).all():
        raise ValueError("An observed answer has zero probability at its origin")
    return d, lp, labels


def _log_mean(logs, axis):
    """Log of an arithmetic probability mean, including all-zero columns."""
    shift = np.max(logs, axis=axis, keepdims=True)
    shift = np.where(np.isneginf(shift), 0.0, shift)
    with np.errstate(divide="ignore", under="ignore"):
        mean = np.mean(np.exp(logs - shift), axis=axis, keepdims=True)
        return np.squeeze(shift + np.log(mean), axis=axis)


def _class_masses(logs, codes, count):
    """Each unique string contributes exactly once, regardless of draw count."""
    masses = np.full((*logs.shape[:-1], count), -np.inf)
    for k, c in enumerate(codes):
        masses[..., c] = np.logaddexp(masses[..., c], logs[..., k])
    return masses


def estimate(draws, log_prob, clusters):
    """Vashurin et al. v1, Eqs. 10–15, evaluated on one shared answer pool.

    draws[m,z,n] indexes a unique cleaned string. log_prob[m,z,k] is its
    teacher-forced summed token log probability, including cross-scores for
    strings absent from that branch. clusters[k] is its shared semantic ID.
    Equal weights apply to members, clarification draws and answer draws.
    The returned per-member terms use the full pool. See estimate_member for
    the distinct Appendix I calculation restricted to one member's support.
    """
    d, lp, labels = _inputs(draws, log_prob, clusters)
    m, z, n = d.shape
    classes, codes = np.unique(labels, return_inverse=True)
    observed = codes[d]
    # Summing strings into classes commutes with both probability averages.
    branch = _class_masses(lp, codes, len(classes))
    member = _log_mean(branch, axis=1)
    ensemble = _log_mean(member, axis=0)

    # Evaluate all three mixtures on the SAME draws and retain multiplicity.
    # Paired log ratios are differences of the corresponding Eq. 15 means.
    at_branch = np.take_along_axis(branch, observed, axis=2)
    at_member = np.take_along_axis(member[:, None, :], observed, axis=2)
    at_ensemble = ensemble[observed]
    residual_m = -at_branch.mean(axis=(1, 2))
    total_m = -at_member.mean(axis=(1, 2))
    specification_m = (at_branch - at_member).mean(axis=(1, 2))
    terms = {
        "residual": float(residual_m.mean()),
        "specification": float(specification_m.mean()),
        "epistemic": float((at_member - at_ensemble).mean()),
        "total": float(-at_ensemble.mean()),
    }
    if not np.isfinite(list(terms.values())).all():
        raise ValueError("Non-finite entropy estimate. Check score range and tokenization.")
    error = terms["total"] - sum(terms[k] for k in ("residual", "specification", "epistemic"))
    counts = np.bincount(d.ravel(), minlength=len(labels))
    log_mass = np.logaddexp.reduce(lp, axis=2)
    return {
        **terms,
        "per_member_specification": specification_m.tolist(),
        "per_member_residual": residual_m.tolist(),
        "per_member_total": total_m.tolist(),
        "conditional_entropy": (-at_branch.mean(axis=2)).tolist(),
        "partition": {
            "clusters": labels.tolist(),
            "class_ids": classes.tolist(),
            "strings_per_class": np.bincount(codes).tolist(),
            "draws_per_class": np.bincount(observed.ravel()).tolist(),
        },
        "audit": {
            "members": m, "clarifications": z, "draws_per_branch": n,
            "unique_strings": len(labels), "draws_per_string": counts.tolist(),
            "duplicate_draws": int(d.size - len(labels)),
            "within_branch_duplicates": [[n - len(np.unique(row)) for row in member_d]
                                         for member_d in d],
            "zero_cross_scores": int(np.isneginf(lp).sum()),
            "log_pool_mass": log_mass.tolist(),
            "branches_over_unit_mass": int((log_mass > 1e-12).sum()),
            "classes_over_unit_mass": int((branch > 1e-12).sum()),
            "negative_components": [key for key, value in terms.items() if value < 0],
            "negative_member_specification": np.flatnonzero(specification_m < 0).tolist(),
            "additivity_error": float(error),
        },
    }


def estimate_member(draws, log_prob, clusters, member):
    """Appendix I. Keep the shared labels but remove other members' contributions."""
    d, lp, labels = _inputs(draws, log_prob, clusters)
    if isinstance(member, bool) or not isinstance(member, Integral) or not 0 <= member < len(d):
        raise ValueError("Invalid member index")
    member = int(member)  # NumPy 1.x can promote uint64 + 1 to a float slice bound.
    selected = d[member:member + 1]
    ids = np.unique(selected)
    result = estimate(np.searchsorted(ids, selected), lp[member:member + 1, :, ids], labels[ids])
    result["audit"].update(parent_member=member, parent_candidate_ids=ids.tolist())
    return result


def _assigned(ids, clusters):
    if clusters is None:
        return ids
    assignment = _ids(clusters, 1, "clusters")
    if ids.max() >= len(assignment):
        raise ValueError("An answer ID has no cluster assignment")
    return assignment[ids]


def _counts(row, keep):
    classes, index = np.unique(row[keep], return_inverse=True)
    table = np.zeros((len(row), len(classes)), dtype=np.float64)
    np.add.at(table, (np.nonzero(keep)[0], index), 1)
    return table


def _count_mi(table, n):
    # I(C;Z) = sum_{z,c} n_zc/(ZN) * log(Z n_zc / n_c), omitting zeros.
    z = len(table)
    i, j = np.nonzero(table)
    joint = table[i, j]
    return float((joint * np.log(z * joint / table.sum(axis=0)[j])).sum() / (z * n))


def empirical_mi(draws, clusters=None):
    """Hou Eq. 3 using raw conditional sample frequencies, one MI per member.

    draws is [M,Z,N]. Entries are integer labels, or candidate IDs when
    clusters is supplied. Repeated clarifications and answers keep their weight.
    """
    assignments = _assigned(_ids(draws, 3, "draws"), clusters)
    keep = np.ones(assignments.shape[1:], dtype=bool)
    return [_count_mi(_counts(row, keep), row.shape[1]) for row in assignments]


def hou(draws, clusters=None, *, unknown=None):
    """Hou Appendix A.6 sensitivity to refusals. Never modify SEA or raw MI.

    Supply an optional Boolean [M,Z,N] refusal mask from model text alone.
    For each member distribute a refusal's unit count equally over its known
    answer classes. The paper drops all-refusal branches. The released QA
    evaluator checks this condition globally. Report both policies in nats.
    """
    labels = _assigned(_ids(draws, 3, "draws"), clusters)
    refused = np.zeros_like(labels, dtype=bool) if unknown is None else np.asarray(unknown)
    if refused.shape != labels.shape or refused.dtype.kind != "b":
        raise ValueError("unknown must be a Boolean mask with the same shape as draws")
    paper, released, audit = [], [], []
    for row, mask in zip(labels, refused):
        counts = _counts(row, ~mask)
        n, size = row.shape[1], counts.shape[1]
        usable = ~mask.all(axis=1)
        audit.append({
            "known_classes": size, "unknown_draws": int(mask.sum()),
            "all_unknown_clarifications": np.flatnonzero(~usable).tolist(),
        })
        if size == 0:
            paper.append(None)  # No conditional distribution remains.
            released.append(0.0)  # Released evaluator's ambiguity fallback.
            continue
        counts += mask.sum(axis=1, keepdims=True) / size
        paper.append(_count_mi(counts[usable], n))
        released.append(_count_mi(counts, n))
    return {"per_member_mi": paper, "released_drop_rule_mi": released, "audit": audit}


def pairwise_disagreement(greedy, clusters=None):
    """Fraction of differing greedy answers across unordered intent pairs per member.

    Supply [M,Z] IDs, one greedy answer for each member and clarification.
    A single branch has no possible disagreement and returns zero.
    """
    labels = _assigned(_ids(greedy, 2, "greedy"), clusters)
    if labels.shape[1] == 1:
        return [0.0] * len(labels)
    i, j = np.triu_indices(labels.shape[1], k=1)
    return (labels[:, i] != labels[:, j]).mean(axis=1).tolist()


def _entropy(p):
    active = p[p > 0]
    return float(-np.dot(active, np.log(active)))


def menu_probabilities(forward_logits, reverse_logits):
    """Reproduce followup/evaluate.py for a pre-existing public 2–6 value menu."""
    a = _numbers(forward_logits, 1, "forward_logits")
    b = _numbers(reverse_logits, 1, "reverse_logits")
    if a.shape != b.shape or not 2 <= len(a) <= 6 or not np.isfinite([a, b]).all():
        raise ValueError("Expected two finite logit vectors for the same 2–6 options")

    def softmax(scores):
        weights = np.exp(scores - scores.max())
        return weights / weights.sum()

    return ((softmax(a) + softmax(b)[::-1]) / 2).tolist()


def branch_js(a, b):
    """Two-branch Jensen–Shannon divergence over aligned, normalized menu probabilities."""
    a = _numbers(a, 1, "a")
    b = _numbers(b, 1, "b")
    if a.shape != b.shape:
        raise ValueError("Align the two distributions to a common vocabulary")
    for p in (a, b):
        if np.any((p < 0) | (p > 1)) or not np.isclose(p.sum(), 1.0, atol=1e-6, rtol=0):
            raise ValueError("Expected a normalized probability vector")
    return _entropy((a + b) / 2) - (_entropy(a) + _entropy(b)) / 2


def semantic_entropy(draws, clusters=None):
    """Frequency entropy of one vector of direct-answer draws, in nats."""
    labels = _assigned(_ids(draws, 1, "draws"), clusters)
    counts = np.unique(labels, return_counts=True)[1]
    return _entropy(counts / counts.sum())


def _entailment(entails):
    mat = np.asarray(entails)
    if mat.ndim != 2 or not mat.size or len(mat) != mat.shape[1] or mat.dtype.kind != "b":
        raise ValueError("Expected a nonempty square Boolean entailment matrix")
    return mat


def representative_partition(entails):
    """SEA Appendix F. First-seen representatives, mutual entailment, first match."""
    mat = _entailment(entails)
    representatives = []
    labels = []
    for i in range(len(mat)):
        for c, r in enumerate(representatives):
            if mat[i, r] and mat[r, i]:
                labels.append(c)
                break
        else:
            labels.append(len(representatives))
            representatives.append(i)
    return labels


def intent_partition(entails):
    """INTENT-SIM. Either direction supplies an edge, then take connected components."""
    mat = _entailment(entails)
    edges = mat | mat.T
    labels = [-1] * len(edges)
    c = 0
    for root in range(len(edges)):
        if labels[root] != -1:
            continue
        labels[root] = c
        stack = [root]
        while stack:
            for j in np.flatnonzero(edges[stack.pop()]):
                if labels[j] == -1:
                    labels[j] = c
                    stack.append(int(j))
        c += 1
    return labels


def intent_sim(entails, draws=None):
    """Response-component frequency entropy. For a unique-string matrix supply draws."""
    labels = intent_partition(entails)
    if draws is None:
        return semantic_entropy(labels)
    d = _ids(draws, 1, "draws")
    _check_pool(d, len(labels))
    return semantic_entropy(d, labels)


def co_sement(categories):
    """CO-SemEnt frequency entropy of the LLM's categories, one per clarification."""
    if isinstance(categories, (str, bytes)):
        raise ValueError("Expected one category per clarification")
    values = np.asarray(categories, dtype=object)
    if values.ndim != 1 or not values.size:
        raise ValueError("Expected at least one assigned interpretation")
    if all(isinstance(v, str) and v.strip() for v in values):
        labels = np.unique(values.astype(str), return_inverse=True)[1]
    elif all(isinstance(v, Integral) and not isinstance(v, bool) and v >= 0 for v in values):
        labels = _ids(categories, 1, "categories")
    else:
        raise ValueError("Categories must be nonempty strings or nonnegative integer labels")
    return semantic_entropy(labels)
