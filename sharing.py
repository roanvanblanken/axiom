from functools import lru_cache
from itertools import combinations, product
from random import Random
from time import perf_counter
import posterior as p
import numpy as np

REGIMES = (
    "independent",
    "global",
    "piecewise",
    "alternating",
    "composition",
    "unavailable",
)
EPS = 0.02


def expressions(f):
    terms = [1 - f[:, :, j] for j in range(4)]
    for i, j in combinations(range(4), 2):
        a, b = f[:, :, i], f[:, :, j]
        terms.extend((a * b, np.maximum(a, b), abs(a - b)))
    return np.stack(terms, axis=2)


def generate(family, n, seed):
    rng = Random(seed + 980511)
    regime = REGIMES[seed % 6]
    code = rng.choices(range(4), weights=(3, 3, 3, 1), k=n)
    if regime == "global":
        code = [rng.randrange(4)] * n
    if regime == "piecewise":
        cuts = sorted(rng.sample(range(1, n), 4 if family == "mixed" else 3))
        ops = rng.sample(range(4), 4)
        ops.append(ops[0])
        code = [ops[sum(j >= c for c in cuts)] for j in range(n)]
    if regime == "alternating":
        a, b = rng.sample(range(4), 2)
        code = [a if j % 2 else b for j in range(n)]
    if regime == "unavailable":
        code = [4] * n
    u, v = rng.sample(range(4), 2)
    connective = rng.randrange(3)
    rng = Random(851602 + seed)
    data = []
    labels = []
    kinds = [
        ("sequence" if i % 2 else "tree") if family == "mixed" else family
        for i in range(n)
    ]
    for _ in range(32):
        fields = [
            tuple(rng.choices(range(4), k=rng.randint(3, 10)))
            if kind == "sequence"
            else p.tree(rng, 3)
            for kind in kinds
        ]
        data.append([p.predicates(kind, x)[:4] for kind, x in zip(kinds, fields)])
        if regime == "composition":

            def evaluate(kind, x):
                a, b = bool(p.reference(kind, x, u)), bool(p.reference(kind, x, v))
                return (a and b, a or b, a != b)[connective]

            labels.append(sum(map(evaluate, kinds, fields)))
        else:
            labels.append(
                sum(p.reference(kind, x, o) for kind, x, o in zip(kinds, fields, code))
            )
    f = np.array(data, np.int64)
    y = np.array(labels)
    if regime == "composition":
        assert any(np.array_equal(a, y) for a in expressions(f).sum(1).T)
    elif regime != "unavailable":
        assert np.array_equal(f[:, np.arange(n), code].sum(1), y)
    return f, y, regime


@lru_cache(12)
def templates(n):
    return [
        np.array(
            [
                (*cuts, *ops)
                for cuts in combinations(range(1, n), k - 1)
                for ops in product(range(4), repeat=k)
                if all(i != j for i, j in zip(ops, ops[1:]))
            ]
        )
        for k in (2, 3)
    ]


def library(f, y):

    m = len(y)
    prefix = np.pad(f.cumsum(1), ((0, 0), (1, 0), (0, 0)))

    def fits(a):
        return (a[:, :m] == y).all(1)

    def pack(a):
        ok = fits(a)
        return (len(a), a[ok, m:])

    result = {"global": pack(f.sum(1).T)}
    even, odd = f[:, ::2].sum(1), f[:, 1::2].sum(1)
    result["periodic"] = pack(
        np.array(
            [even[:, i] + odd[:, j] for i, j in product(range(4), repeat=2) if i != j]
        )
    )
    for k, t in enumerate(templates(f.shape[1]), 2):

        def total(data, rows):
            value = data[:, -1, rows[:, -1]].T.copy()
            for j in range(k - 1):
                value += (
                    data[:, rows[:, j], rows[:, k - 1 + j]]
                    - data[:, rows[:, j], rows[:, k + j]]
                ).T
            return value

        ok = (total(prefix[:m], t) == y).all(1)
        result["regions" + str(k)] = (len(t), total(prefix[m:], t[ok]))
    result["composed"] = pack(expressions(f).sum(1).T)
    return result


def four_regions(f, y):

    m, n = len(y), f.shape[1]
    tab, target = p.signatures(f[:m], y)
    prefix = np.pad(tab.cumsum(0), ((1, 0), (0, 0)))
    test = np.pad(f[m:].cumsum(1), ((0, 0), (1, 0), (0, 0)))
    answers = []
    pairs = list((u, v) for u, v in product(range(4), repeat=2) if u != v)
    for middle in range(2, n - 1):
        left = {}
        for u, v in pairs:
            sig = prefix[1:middle, u] - prefix[1:middle, v] + prefix[middle, v]
            for cut, s in enumerate(sig, 1):
                left.setdefault(s, []).append((cut, u, v))
        for r, t in pairs:
            needed = (
                target
                - prefix[n, t]
                + prefix[middle, r]
                + prefix[middle + 1 : n, t]
                - prefix[middle + 1 : n, r]
            )
            for last, s in enumerate(needed, middle + 1):
                for cut, u, v in left.get(s, ()):
                    if v != r:
                        answers.append(
                            test[:, cut, u]
                            - test[:, cut, v]
                            + test[:, middle, v]
                            - test[:, middle, r]
                            + test[:, last, r]
                            - test[:, last, t]
                            + test[:, n, t]
                        )
    from math import comb

    return 108 * comb(n - 1, 3), np.asarray(answers).reshape(-1, len(f) - m)


def upper(f, y):

    tab, _ = p.signatures(f, y)

    which = sorted(range(len(tab)), key=lambda i: -len(set(tab[i])))[:7]
    codes = p.grid(len(which), 4)
    totals = tab[which][np.arange(len(which)), codes].sum(1)
    weight = (3 ** (codes != 3).sum(1)).astype(np.int64)
    groups = np.unique(totals, return_inverse=True)[1].ravel()
    atom = int(np.bincount(groups, weights=weight).max())
    denom = 10 ** len(which)

    for row, target in zip(f, y):
        if not 0 <= target <= len(row):
            return 0, 1
        counts = [1]
        for prob in row @ np.array([3, 3, 3, 1]):
            z = int(prob)
            counts = [a * (10 - z) + b * z for a, b in zip(counts + [0], [0] + counts)]
        if counts[int(target)] * denom < atom * 10 ** len(row):
            atom, denom = counts[int(target)], 10 ** len(row)
    return atom, denom


def partial(components):
    from fractions import Fraction

    total = Fraction(0)
    pred = None
    for size, vals in components.values():
        if len(vals):
            total += Fraction(len(vals), size)
            pred = (0 if pred is None else pred) + vals.sum(0) / size
    return total, pred


def evaluate(f, labels, seed, replicates=5):
    m = 8
    n = f.shape[1]
    obs = labels[:m]
    test = labels[m:]

    def score(a):
        return float(np.mean((test - a) ** 2) / n)

    begin = perf_counter()
    fallback = p.gaussian(f[:m], obs, f[m:])
    gaussian_ms = 1000 * (perf_counter() - begin)
    begin = perf_counter()
    comps = library(f, obs)
    shallow, initial = partial(comps)
    shallow_ms = 1000 * (perf_counter() - begin)
    comps["regions4"] = four_regions(f, obs)
    weight, numerator = partial(comps)
    w = float(weight)
    pooled = numerator / w if w else fallback
    first = next((v.mean(0) for size, v in comps.values() if len(v)), fallback)
    library_ms = 1000 * (perf_counter() - begin)
    bound = 1.0
    begin = perf_counter()
    skip = False
    if w:
        a, b = upper(f[:m], obs)

        skip = 49 * a * weight.denominator <= b * weight.numerator
        bound = a / (a + b * w)
    audit_ms = 1000 * (perf_counter() - begin)

    def combine(draw):
        if draw["pred"] is None:
            return pooled
        if not w:
            return np.array(draw["pred"])
        z = np.exp(draw["log_evidence"])
        return (numerator + z * np.array(draw["pred"])) / (w + z)

    exact = None
    if n <= 16:
        item = p.solve(f[:m], obs, f[m:], "exact", seed)["curve"][0]
        exact = combine(item)
        assert np.max(abs(pooled - exact)) <= n * bound + 1e-8
        if item["pred"] is not None and w:
            assert np.exp(item["log_evidence"]) <= a / b + 1e-10
    scores = {}

    def add(name, pred, ms):
        elapsed = ms + gaussian_ms
        loss = score(pred)
        scores.setdefault(name, []).append(
            [
                loss,
                elapsed,
                loss if elapsed <= 50 else score(fallback),
                float(elapsed > 50),
            ]
        )

    add("gaussian", fallback, 0)
    add("first", first, library_ms)
    add("library", pooled, library_ms)
    add("shallow", initial / float(shallow) if shallow else fallback, shallow_ms)
    add(
        "expand_empty",
        initial / float(shallow) if shallow else pooled,
        shallow_ms if shallow else library_ms,
    )
    if exact is not None:
        add("full_exact", exact, library_ms + item["ms"])
        add(
            "independent_exact",
            np.asarray(item["pred"]) if item["pred"] is not None else fallback,
            item["ms"],
        )
        add(
            "bounded_exact",
            pooled if skip else exact,
            library_ms + audit_ms + (0 if skip else item["ms"]),
        )
    draws = (1024, 4096) if n == 12 else (4096, 16384, 65536)
    for r in range(replicates):
        curve = p.solve(f[:m], obs, f[m:], "tilt", seed * 71 + r, cap=10, draws=draws)[
            "curve"
        ]
        last = next((d for d in reversed(curve) if d["pred"] is not None), curve[-1])
        used = curve[-1]["ms"]
        pred = combine(last)
        add(
            "independent",
            np.array(last["pred"]) if last["pred"] is not None else fallback,
            used,
        )
        add("mixture", pred, library_ms + used)
        add(
            "bounded",
            pooled if skip else pred,
            library_ms + audit_ms + (0 if skip else used),
        )
        add("first_fit", pooled if w else pred, library_ms + (0 if w else used))

        for mode, delay in (("anytime", 0), ("certified", audit_ms)):
            candidate = pooled
            elapsed = library_ms + delay
            if not (mode == "certified" and skip):
                for draw in curve:
                    if library_ms + delay + draw["ms"] + gaussian_ms > 50:
                        break
                    if draw["pred"] is not None:
                        candidate = combine(draw)
                        elapsed = library_ms + delay + draw["ms"]
            add(mode, candidate, elapsed)
    return dict(
        bound=bound,
        skip=skip,
        library_ms=library_ms,
        audit_ms=audit_ms,
        components={k: [size, len(v)] for k, (size, v) in comps.items()},
        scores={k: np.mean(v, axis=0).tolist() for k, v in scores.items()},
    )


def check():
    for fam in ("sequence", "tree"):
        for i in range(12):
            f, y, _ = generate(fam, 8, 710000 + i)
            comps = library(f, y[:8])
            comps["regions4"] = four_regions(f, y[:8])
            for k in (2, 3, 4):
                matches = []
                for cuts in combinations(range(1, 8), k - 1):
                    for ops in product(range(4), repeat=k):
                        if any(a == b for a, b in zip(ops, ops[1:])):
                            continue
                        code = [ops[sum(j >= c for c in cuts)] for j in range(8)]
                        val = f[:, np.arange(8), code].sum(1)
                        if (val[:8] == y[:8]).all():
                            matches.append(tuple(val[8:]))
                assert sorted(matches) == sorted(
                    map(tuple, comps["regions" + str(k)][1])
                )
            evaluate(f, y, 820000 + i, 1)
    print("Explicit segmentation and exact posterior bound checks passed", flush=True)
