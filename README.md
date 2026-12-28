# axiom

**Bounding the cost of incomplete program search**

Can a learner tell when searching a larger family of programs would barely change its prediction? This research project studies that question on synthetic tasks where a hidden rule maps several input sequences to a single count.

## Method

![A shared-rule search supplies an evidence bound. If the bound is too large, the solver also searches independent rules.](assets/architecture.svg)

The learner sees eight labeled examples. It first tests programs that share rules across input fields. It then bounds the posterior probability of an unexplored family where each field can use its own rule.

If that probability is at most 2%, the learner can skip the independent search. For a count between zero and *n*, the corresponding change in posterior mean is at most 0.02 × *n*. This bounds the change in prediction, not the error against the true count.

## Results

Each width uses 384 synthetic tasks and 24 held-out inputs per task. Loss is mean squared count error divided by the number of fields. Times are estimates from measured component costs.

| Fields | Certified skips | Full search | Bounded search | First fit | Full / bounded loss |
|---|---:|---:|---:|---:|---:|
| 12 | 188 of 384 | 2.94 ms | 4.05 ms | 2.21 ms | 0.106312 / 0.106312 |
| 16 | 186 of 384 | 13.32 ms | 8.79 ms | 5.57 ms | 0.114914 / 0.114914 |

**Conclusion.** At 16 fields, the bound saved about a third of the estimated computation relative to full search. At 12 fields, checking it cost more than it saved. A simple first-fit rule that accepts any matching shared family was faster at both widths and achieved similar loss.

## Reproduce

Use Python 3.14 in a virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python run.py --quick
python run.py
```

The quick run checks the implementation and evaluates six tasks per width. The full command regenerates both fixed seed sets and prints the skip counts, losses and estimated times. The benchmark computes the full answer for comparison even when the bound permits skipping it.
