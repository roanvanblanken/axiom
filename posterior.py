import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
from functools import lru_cache
from itertools import product
from random import Random
from time import perf_counter
import numpy as np

PRIOR = np.array([0.3, 0.3, 0.3, 0.1])
METHODS = ("exact", "sample", "tilt", "adaptive", "fixed", "direct")
CAPS = (0.010, 0.050, 0.200)
DRAW = (256, 1024, 4096, 16384, 65536)


def tree(rng, depth):
    if not depth or (depth < 3 and rng.random() < 0.30):
        return rng.randrange(4)
    return (tree(rng, depth - 1), tree(rng, depth - 1))


def flatten(t):
    return [t] if isinstance(t, int) else flatten(t[0]) + flatten(t[1])


def height(t):
    return 0 if isinstance(t, int) else 1 + max(map(height, t))


def predicates(family, x):
    if family == "sequence":
        return (
            x[0] == x[-1],
            any(a == b for a, b in zip(x, x[1:])),
            sum(x) % 2,
            x.count(0) >= 2,
            max(x) == 3,
        )
    if family == "tree":
        a, b = x
        return (
            height(a) > height(b),
            len(flatten(a)) == len(flatten(b)),
            min(flatten(a)) < min(flatten(b)),
            sum(flatten(a)) > sum(flatten(b)),
            flatten(a)[-1] == flatten(b)[0],
        )
    raise ValueError(family)


def reference(family, x, op):
    if family == "sequence":
        if op == 0:
            return x[-1] == x[0]
        if op == 1:
            return max(len(list(g)) for _, g in __import__("itertools").groupby(x)) >= 2
        if op == 2:
            return sum(v in (1, 3) for v in x) % 2
        if op == 3:
            return len([v for v in x if not v]) > 1
        return 3 in x

    def scan(branch):
        stack = [(branch, 0)]
        result = []
        while stack:
            t, d = stack.pop()
            if isinstance(t, tuple):
                stack.extend([(t[1], d + 1), (t[0], d + 1)])
            else:
                result.append((t, d))
        return list(zip(*result))

    (a, da), (b, db) = map(scan, x)
    return (
        max(da) > max(db),
        len(a) == len(b),
        sorted(a)[0] < sorted(b)[0],
        sum(a) > sum(b),
        a[-1] == b[0],
    )[op]


def case(family, n, seed):

    rng = Random(seed + 471093)
    code = [rng.randrange(3) for _ in range(n)]
    regime = seed % 4
    for i in rng.sample(range(n), (0, 1, max(2, n // 4), 1)[regime]):
        code[i] = 4 if regime == 3 else 3
    rng = Random(seed + 191117)
    features = []
    labels = []
    for j in range(32):
        fields = [
            tuple(rng.choices(range(4), k=rng.randint(3, 10)))
            if family == "sequence"
            else tree(rng, 3)
            for i in range(n)
        ]
        row = [predicates(family, x) for x in fields]
        y = sum(reference(family, x, o) for x, o in zip(fields, code))
        assert y == sum(v[o] for v, o in zip(row, code))
        features.append(row)
        labels.append(y)

    return np.array(features, dtype=np.int64)[:, :, :4], np.array(labels), regime


def tilt(x, y, prior, normalizer=False):

    theta = np.zeros(len(y))
    logp = np.log(prior)
    for _ in range(12):
        used = theta.copy()
        t = np.einsum("m,mij->ij", theta, x) + logp
        q = np.exp(t - t.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        mu = np.einsum("mij,ij->mi", x, q)
        error = y - mu.sum(1)
        if max(abs(error)) < 1e-5:
            break
        delta = x - mu[:, :, None]
        h = np.einsum("mij,nij,ij->mn", delta, delta, q)
        step = np.linalg.solve(h + 0.08 * np.eye(len(y)), error)
        theta += step / max(1.0, np.max(abs(step)) / 2)
    if normalizer:
        return q, float(np.logaddexp.reduce(t, axis=1).sum() - used @ y)
    return q, theta


def outside(x, y):

    m = len(y)
    _, theta = tilt(x, y, np.full(x.shape[2], 1 / x.shape[2]))
    eye = np.eye(m, dtype=np.int64)
    tests = np.vstack(
        (
            np.rint(theta * 10000).astype(np.int64),
            eye,
            -eye,
            (eye[:, None, :] - eye[None, :, :]).reshape(-1, m),
        )
    )
    slack = tests @ y - (tests @ x.reshape(m, -1)).reshape(
        len(tests), x.shape[1], -1
    ).max(2).sum(1)
    return tests[slack.argmax()].tolist() if slack.max() > 0 else None


@lru_cache(6)
def grid(n, k):
    return np.indices((k,) * n, dtype=np.uint8).reshape(n, -1).T.copy()


def draw(rng, q, size):
    return (
        (rng.random((size, len(q), 1)) > q.cumsum(1)[None, :, :-1])
        .sum(2)
        .astype(np.uint8)
    )


def signatures(x, y):

    m, n, _ = x.shape
    assert (n + 1) ** m < 2**62
    digits = (n + 1) ** np.arange(m, dtype=np.int64)
    return np.einsum("m,mij->ij", digits, x), int(digits @ y)


def partition(code, table, q, exact):
    sig = np.zeros(len(code), np.int64)
    weight = np.ones(len(code)) if exact else None
    for i, col in enumerate(code.T):
        sig += table[i, col]
        if exact:
            weight *= q[i, col]
    unique, idx = np.unique(sig, return_inverse=True)
    idx = idx.ravel()
    mass = np.bincount(idx, weights=weight)
    return unique, idx, mass, weight


def marginal(side, codes, other, k):
    _, idx, _, weight = side
    w = other[idx]
    if weight is not None:
        w = w * weight
    w = w / w.sum()
    return np.array([np.bincount(c, weights=w, minlength=k) for c in codes.T]), 1 / (
        w @ w
    )


def join(table, target, q, left, right, exact):
    a = partition(left, table[: len(left[0])], q[: left.shape[1]], exact)
    b = partition(right, table[left.shape[1] :], q[left.shape[1] :], exact)
    _, i, j = np.intersect1d(
        a[0], target - b[0], assume_unique=True, return_indices=True
    )
    if not len(i):
        return None
    wa = np.zeros_like(a[2], dtype=float)
    wb = np.zeros_like(b[2], dtype=float)
    wa[i] = b[2][j]
    wb[j] = a[2][i]
    ma, ea = marginal(a, left, wa, q.shape[1])
    mb, eb = marginal(b, right, wb, q.shape[1])
    return np.vstack((ma, mb)), dict(
        groups=[len(a[0]), len(b[0])],
        matches=len(i),
        min_half_ess=float(min(ea, eb)),
        mass=float(a[2][i] @ b[2][j]),
    )


def solve(x, y, test, name, seed, cap=CAPS[-1], draws=DRAW):
    start = perf_counter()
    n = x.shape[1]
    cert = outside(x[:, :, :3], y) if name == "adaptive" else None
    k = 3 if name == "fixed" or (name == "adaptive" and cert is None) else 4
    prior = PRIOR[:k] / PRIOR[:k].sum()
    evidence = x[:, :, :k]
    table, target = signatures(evidence, y)
    q = np.tile(prior, (n, 1))
    correction = 0.0
    if name in ("tilt", "adaptive", "fixed"):
        q, correction = tilt(evidence, y, prior, True)
    rng = np.random.default_rng(seed)
    mid = n // 2
    exact = name == "exact"
    sizes = (k ** max(mid, n - mid),) if exact else draws
    trials = []
    for size in sizes:
        if exact:
            if size > 262144:
                raise ValueError(
                    "Exact support exceeds the preregistered materialization cap"
                )
            a, b = grid(mid, k), grid(n - mid, k)
        else:
            a, b = draw(rng, q[:mid], size), draw(rng, q[mid:], size)
        if name == "direct":
            full = np.column_stack((a, b))
            mask = table[np.arange(n), full].sum(1) == target
            out = None
            if mask.any():
                out = (
                    np.array([np.bincount(c, minlength=k) for c in full[mask].T])
                    / mask.sum(),
                    dict(matches=int(mask.sum())),
                )
        else:
            out = join(table, target, q, a, b, exact)
        if out is None:
            pred = None
            info = dict(matches=0)
        else:
            posterior, info = out
            pred = np.einsum("tij,ij->t", test[:, :, :k], posterior)
            if "mass" in info:
                info["log_evidence"] = float(
                    np.log(info["mass"])
                    + correction
                    - (0 if exact else 2 * np.log(size))
                )
        elapsed = perf_counter() - start
        trials.append(
            dict(
                size=size,
                ms=elapsed * 1000,
                pred=None if pred is None else pred.tolist(),
                **info,
            )
        )
        if elapsed >= cap:
            break
    return dict(certificate=cert, k=k, curve=trials)


def gaussian(x, y, test):

    m = len(y)
    all_x = np.concatenate((x, test))
    mu = all_x @ PRIOR
    centered = all_x - mu[:, :, None]
    cov = np.einsum("mij,nij,j->mn", centered, centered[:m], PRIOR)
    pred = mu[m:].sum(1) + cov[m:] @ np.linalg.solve(
        cov[:m] + 1e-6 * np.eye(m), y - mu[:m].sum(1)
    )
    return pred.clip(0, x.shape[1])


def run(features, y, seed, m, repeats=5, exact_limit=18):

    x, test = features[:m], features[8:]
    start = perf_counter()
    fallback = gaussian(x, y, test).tolist()
    overhead = (perf_counter() - start) * 1000
    start = perf_counter()
    relaxed, _ = tilt(x, y, PRIOR)
    relaxation = np.einsum("tij,ij->t", test, relaxed).tolist()
    relax_ms = (perf_counter() - start) * 1000
    n = x.shape[1]
    start = perf_counter()
    certificate = outside(x[:, :, :3], y)
    audit_ms = (perf_counter() - start) * 1000
    rows = []
    methods = ["sample", "tilt", "direct", "fixed"]

    draws = tuple(v for v in DRAW if v <= max(4096, 4 ** ((n + 1) // 2)))
    if n <= exact_limit:
        exact = solve(x, y, test, "exact", seed)["curve"]
        base_table, target = signatures(x[:, :, :3], y)
        mid = n // 2
        base = join(
            base_table,
            target,
            np.full((n, 3), 1 / 3),
            grid(mid, 3),
            grid(n - mid, 3),
            True,
        )
        assert not certificate or base is None
    for r in range(repeats):
        rng = Random(311 * seed + r)
        rng.shuffle(methods)
        paths = {}
        for mode in methods:
            path = solve(x, y, test, mode, seed * 71 + r, draws=draws)["curve"]
            paths[mode] = path
        if n <= exact_limit:
            paths["exact"] = exact
        rows.append(paths)
    return dict(
        fallback=fallback,
        overhead=overhead,
        relaxation=relaxation,
        relax_ms=relax_ms,
        certificate=certificate,
        audit_ms=audit_ms,
        base_empty=None if n > exact_limit else base is None,
        rows=rows,
    )


def score(raw, truth, n):

    def loss(p):
        return float(np.mean((truth - p) ** 2) / n)

    fallback = raw["fallback"]
    records = []
    for paths in raw["rows"]:
        methods = dict(paths)

        delay = raw["audit_ms"]
        start = [] if raw["certificate"] else paths["fixed"][:2]
        if start and any(row["matches"] for row in start):
            adaptive = paths["fixed"]
        else:
            spent = start[-1]["ms"] if start else 0
            adaptive = start + [
                dict(row, ms=spent + row["ms"]) for row in paths["tilt"]
            ]
        methods["adaptive"] = [dict(row, ms=delay + row["ms"]) for row in adaptive]
        methods["relaxed"] = [dict(ms=raw["relax_ms"], pred=raw["relaxation"])]

        blend = []
        if raw["certificate"]:
            blend = [dict(row, ms=delay + row["ms"]) for row in paths["tilt"]]
        else:
            for base, large in zip(paths["fixed"], paths["tilt"]):
                begin = perf_counter()
                active = [v for v in (base, large) if v["pred"] is not None]
                pred = None
                if active:
                    z = np.array([v["log_evidence"] for v in active])
                    pred = np.average(
                        [v["pred"] for v in active], axis=0, weights=np.exp(z - z.max())
                    ).tolist()
                delay += (perf_counter() - begin) * 1000
                blend.append(dict(ms=delay + base["ms"] + large["ms"], pred=pred))
        methods["mixture"] = blend
        stats = {}
        for mode, curve in methods.items():
            values = []
            for cap in CAPS:
                feasible = [
                    v
                    for v in curve
                    if v["ms"] + raw["overhead"] <= 1000 * cap and v["pred"] is not None
                ]
                chosen = feasible[-1] if feasible else None
                p = chosen["pred"] if chosen else fallback
                values.append([loss(p), int(chosen is None)])
            stats[mode] = values
        records.append(stats)
    return dict(
        fallback_loss=loss(fallback),
        metrics={
            k: np.mean([s[k] for s in records], axis=0).tolist() for k in records[0]
        },
    )


def verify():
    from itertools import combinations

    for family in ("sequence", "tree"):
        for i in range(12):
            x, y, regime = case(family, 6, 82000 + i)
            raw = solve(x[:5], y[:5], x[8:], "exact", 0)["curve"][0]
            choices = np.array(list(product(range(4), repeat=6)))
            counts = x[:, np.arange(6), choices].sum(2)
            mask = (counts[:5] == y[:5, None]).all(0)
            assert bool(mask.any()) == (raw["pred"] is not None)
            if mask.any():
                w = PRIOR[choices[mask]].prod(1)
                assert np.allclose(
                    raw["pred"], np.average(counts[8:, mask], weights=w, axis=1)
                )
                assert np.isclose(np.exp(raw["log_evidence"]), w.sum())
                q, _ = tilt(x[:5], y[:5], PRIOR)
                ratio = q[np.arange(6), choices[mask]].prod(1) / w
                assert np.allclose(ratio, ratio[0], rtol=1e-8, atol=0.0)
                _, adjust = tilt(x[:5], y[:5], PRIOR, True)
                assert np.allclose(np.log(ratio) + adjust, 0)
            if outside(x[:5, :, :3], y[:5]) is not None:
                assert not (mask & (choices.max(1) < 3)).any()

        rng = Random(87)
        items = [
            tuple(rng.choices(range(4), k=6)) if family == "sequence" else tree(rng, 3)
            for _ in range(160)
        ]
        for a, b in combinations(range(5), 2):
            assert (
                len(
                    {
                        int(predicates(family, t)[a]) - int(predicates(family, t)[b])
                        for t in items
                    }
                )
                > 1
            )
    print(
        "Brute-force posterior, support, tilting and semantic checks passed", flush=True
    )
