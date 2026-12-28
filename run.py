import argparse
from sharing import generate, evaluate, check
import numpy as np


def benchmark(count):
    for width, start in ((12, 810000), (16, 811200)):
        rows = []
        for seed in range(start, start + count):
            features, labels, _ = generate("sequence", width, seed)
            rows.append(evaluate(features, labels, seed, replicates=0))
        print(f"width {width}: {sum(r['skip'] for r in rows)}/{count} certified skips")
        for method in ("full_exact", "bounded_exact", "first_fit"):

            def result(r):
                key = method
                if method == "first_fit":
                    hit = any(matches for _, matches in r["components"].values())
                    key = "library" if hit else "full_exact"
                return r["scores"][key][:2]

            loss, ms = np.mean([result(r) for r in rows], axis=0)
            print(
                f"{method:15} loss {loss:.7f}    component time {ms:.3f} ms", flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    check()
    benchmark(6 if args.quick else 384)
