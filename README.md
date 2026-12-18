# rag-whatif

I keep tuning RAG pipelines the way everyone does: change the chunk size,
eyeball the eval, change top-k, eyeball again, declare victory. A paper
that landed this week — *Optimizing RAG Performance through
Regime-Dependent Causal Modeling* ([arXiv:2612.26285](https://arxiv.org/abs/2612.26285),
Dec 16) — argues that's the wrong frame. The discrete choices (chunking,
retrieval, reranker, generator) define a *regime*, the continuous knobs
only mean something inside a regime, and what you actually want is a
counterfactual: "from *this* config, which single change helps most?"
They fit an interaction-aware GAM on 315 configs evaluated on COVID-QA
and ranked the top-7 one-knob alternatives per config.

I wanted to know how much that framing buys you over the two things
people actually do — reading marginal averages off past runs, and fitting
an additive model. Problem: on a real benchmark you never learn whether
the recommended change was truly the best one, because you didn't run
the alternatives. So I built a synthetic RAG pipeline where I know the
true score of every config, baked in the interactions I believe are real,
made the historical logs biased the way real logs are, and scored each
method's *advice* by regret against the oracle best one-knob change.

## what's in the synthetic truth

Quality minus cost, one utility number. The interactions are the point:

- a bigger generator is context-bound: +0.060 quality with hybrid
  retrieval and a large embedder, +0.005 with weak retrieval (it just
  hallucinates more fluently), and it costs 0.040 either way
- optimal chunk size depends on chunking: ~400 fixed, ~850 semantic,
  ~600 sliding. There is no global best chunk size to find
- a reranker flips sign with pool depth: quality −0.003 at top_k=3,
  +0.039 at top_k=16, −0.010 on sparse retrieval at any depth
- overlap rescues sliding windows and just duplicates context elsewhere
- alpha (hybrid weight) does literally nothing outside hybrid retrieval.
  The counterfactual menu respects that: no alpha tweaks are offered
  from a dense config, because that knob doesn't exist there

And the logs are confounded: hard workloads got the fancy configs
(large generator 75% of the time vs 30% on easy ones) and also score
0.12 lower no matter what. So the raw log average says the large
generator is worth **−0.052**, when its true effect with good context
is **+0.020**. That gap is the whole argument for adjusting instead of
leaderboarding.

## results

Trained on 315 logged runs (same count as the paper), advice scored
from 400 random starting configs:

| method | mean gain | regret vs oracle | picks oracle change | harmful advice |
|---|---|---|---|---|
| marginal leaderboard | 0.0246 | 0.0458 | 17.8% | 15.5% |
| additive ridge | 0.0593 | 0.0111 | 54.0% | 6.5% |
| regime-aware ridge | 0.0684 | 0.0020 | 73.8% | 0.0% |
| oracle | 0.0704 | — | — | — |

"Harmful" = following the advice makes utility worse by more than
0.005. The leaderboard method gives harmful advice one time in six,
which tracks with my experience of copying someone else's config.

The learning curve is the part I'd pin on the wall. Mean regret as
logged runs grow (5 seeds):

| n | marginal | additive | regime-aware |
|---|---|---|---|
| 150 | 0.0447 | 0.0113 | 0.0046 |
| 315 | 0.0400 | 0.0104 | 0.0023 |
| 1000 | 0.0442 | 0.0102 | 0.0015 |
| 3000 | 0.0450 | 0.0103 | 0.0013 |

More data does not rescue the marginal averages (confounding is bias,
not variance) and barely moves the additive model (it can't represent
"reranker good *only when* top_k is deep", so its error is structural).
Only the regime-aware model keeps improving. Held-out RMSE tells a
similar but weaker story (0.033 additive vs 0.016 regime-aware) — RMSE
doesn't tell you whether the *ranking of changes* is right, which is
the only thing you act on.

One honest wrinkle from the example config in the demo (fixed chunks
at 1100, small embedder, dense, top_k=16): the model's top pick,
switching to semantic chunking, is genuinely good (+0.085 true) but
not the best available — hybrid retrieval is +0.086 and ranked third.
Regret 0.001 on that one. Fine. That's what the 73.8% oracle-hit rate
means in practice: usually right, almost never badly wrong.

## run it

```
pip install -r requirements.txt
python demo.py        # ~30s, mostly the learning curve
python -m pytest tests/ -q
```

numpy only. `rag_whatif.py` has the ground truth, the biased log
sampler, the structurally-valid neighbour menu, and the three models;
`demo.py` runs the comparisons.

## rough edges / TODO

- I baked the interactions in, so of course an interaction model wins.
  The claim isn't "interactions exist in my simulator" — it's how big
  the regret gap is at realistic log sizes, and that the cheaper
  methods don't close it with more data. Still, a version where the
  truth has *weaker* interactions than I assumed would be a fairer
  stress test.
- Difficulty is observed here, so adjustment is possible. Unobserved
  confounding (the team that got budget also had cleaner documents)
  would need sensitivity analysis, not just a covariate.
- One-knob changes only, like the paper's top-7. Greedy sequential
  what-ifs (apply, re-rank, apply) is the obvious next step, and
  where I'd expect additive advice to compound its mistakes.
- Real GAM with smooth splines instead of ridge over hinge-ish basis
  features; and a cost model that isn't quality-points I made up.
