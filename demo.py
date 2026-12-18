"""Run the whole experiment. Deterministic; numpy only."""

import numpy as np

from rag_whatif import (Config, MarginalModel, RidgeModel, evaluate_advice,
                        neighbours, sample_logged, sample_uniform,
                        true_quality, true_utility)


def run(n_train=315, seed=7, n_starts=400):
    rng = np.random.default_rng(seed)
    configs, difficulty, y = sample_logged(n_train, rng)
    starts = sample_uniform(n_starts, np.random.default_rng(99))

    marginal = MarginalModel().fit(configs, difficulty, y)
    additive = RidgeModel("additive").fit(configs, difficulty, y)
    regime = RidgeModel("regime").fit(configs, difficulty, y)

    def ridge_delta(model):
        return lambda c, cands: model.predict(cands) - model.predict(c)[0]

    results = {
        "marginal leaderboard": evaluate_advice(
            lambda c, cands: [marginal.delta(c, cand) for cand in cands], starts),
        "additive ridge": evaluate_advice(ridge_delta(additive), starts),
        "regime-aware ridge": evaluate_advice(ridge_delta(regime), starts),
    }
    return results, (configs, difficulty, y), (marginal, additive, regime), starts


def main():
    results, (configs, difficulty, y), (marginal, additive, regime), starts = run()

    print("=== one-knob advice from 400 random starting configs ===")
    print("trained on 315 logged runs (same count as the paper that")
    print("prompted this); gains/regret in utility points, truth known")
    print(f"{'method':<22} {'gain':>7} {'regret':>7} {'oracle hit':>11} {'harmful':>8}")
    for name, r in results.items():
        print(f"{name:<22} {r['mean_gain']:>7.4f} {r['mean_regret']:>7.4f} "
              f"{r['oracle_hit_rate']:>11.1%} {r['harmful_rate']:>8.1%}")
    print(f"{'oracle best change':<22} {results['regime-aware ridge']['oracle_gain']:>7.4f}")

    # held-out prediction is not the same question as good advice
    test = sample_uniform(2000, np.random.default_rng(5))
    truth = np.array([true_utility(c) for c in test])
    for name, model in (("additive", additive), ("regime-aware", regime)):
        rmse = float(np.sqrt(np.mean((model.predict(test) - truth) ** 2)))
        print(f"held-out RMSE ({name}, lambda={model.lam:g}): {rmse:.4f}")

    print("\n=== confounding: the fancy configs got the hard workloads ===")
    raw = (marginal.level_mean[("generator", "large")]
           - marginal.level_mean[("generator", "small")])
    base = Config(retrieval="hybrid", embedding="large")
    true_gain = true_utility(Config(retrieval="hybrid", embedding="large",
                                    generator="large")) - true_utility(base)
    print(f"raw log average says large generator: {raw:+.4f}")
    print(f"true effect with good context:        {true_gain:+.4f} "
          "(quality +0.060, cost -0.040)")

    print("\n=== effect heterogeneity: reranker depends on the pool ===")
    for retrieval, top_k in (("hybrid", 3), ("hybrid", 16), ("sparse", 16)):
        off = Config(retrieval=retrieval, top_k=float(top_k))
        on = Config(retrieval=retrieval, top_k=float(top_k), reranker="cross")
        print(f"reranker on {retrieval} top_k={top_k:<3} "
              f"quality {true_quality(on) - true_quality(off):+.4f}, "
              f"utility {true_utility(on) - true_utility(off):+.4f}")

    print("\n=== learning curve: mean regret vs logged runs (5 seeds) ===")
    print(f"{'n':>6} {'marginal':>10} {'additive':>10} {'regime':>10}")
    for n in (150, 315, 1000, 3000):
        rows = [run(n_train=n, seed=s, n_starts=300)[0] for s in range(5)]
        cells = [np.mean([r[k]["mean_regret"] for r in rows])
                 for k in ("marginal leaderboard", "additive ridge",
                           "regime-aware ridge")]
        print(f"{n:>6} {cells[0]:>10.4f} {cells[1]:>10.4f} {cells[2]:>10.4f}")

    print("\n=== example: top-7 what-ifs for one mediocre config ===")
    c = Config(chunking="fixed", embedding="small", retrieval="dense",
               chunk_size=1100.0, top_k=16.0)
    cands = neighbours(c)
    pred = regime.predict([cand for _, cand in cands]) - regime.predict(c)[0]
    order = np.argsort(-pred)[:7]
    print(f"start utility {true_utility(c):.4f} "
          f"(fixed chunks @1100, small embedder, dense, top_k=16)")
    for i in order:
        label, cand = cands[i]
        print(f"  {label:<24} predicted {pred[i]:+.4f}   "
              f"true {true_utility(cand) - true_utility(c):+.4f}")


if __name__ == "__main__":
    main()
