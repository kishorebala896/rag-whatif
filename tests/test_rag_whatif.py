import numpy as np

from rag_whatif import (Config, MarginalModel, RidgeModel, evaluate_advice,
                        features, neighbours, sample_logged, sample_uniform,
                        true_quality, true_utility)


def test_alpha_is_inert_outside_hybrid():
    a = Config(retrieval="dense", alpha=0.2)
    b = Config(retrieval="dense", alpha=0.9)
    assert true_utility(a) == true_utility(b)
    assert not any(label.startswith("alpha") for label, _ in neighbours(a))
    hybrid = Config(retrieval="hybrid")
    assert any(label.startswith("alpha") for label, _ in neighbours(hybrid))


def test_reranker_effect_flips_with_pool_depth():
    shallow = Config(retrieval="hybrid", top_k=3.0)
    deep = Config(retrieval="hybrid", top_k=16.0)
    gain_shallow = (true_quality(Config(retrieval="hybrid", top_k=3.0,
                                        reranker="cross"))
                    - true_quality(shallow))
    gain_deep = (true_quality(Config(retrieval="hybrid", top_k=16.0,
                                     reranker="cross"))
                 - true_quality(deep))
    assert gain_shallow < 0 < gain_deep


def test_chunk_size_optimum_depends_on_chunking():
    fixed = [true_quality(Config(chunking="fixed", chunk_size=s))
             for s in (400.0, 850.0)]
    semantic = [true_quality(Config(chunking="semantic", chunk_size=s))
                for s in (400.0, 850.0)]
    assert fixed[0] > fixed[1] and semantic[1] > semantic[0]


def test_neighbours_change_exactly_one_knob():
    c = Config(retrieval="hybrid")
    for _, cand in neighbours(c):
        changed = [k for k in vars(c) if getattr(c, k) != getattr(cand, k)]
        assert len(changed) == 1


def test_logged_data_is_confounded():
    configs, difficulty, _ = sample_logged(2000, np.random.default_rng(1))
    hard = [c.generator == "large" for c, d in zip(configs, difficulty) if d]
    easy = [c.generator == "large" for c, d in zip(configs, difficulty)
            if not d]
    assert np.mean(hard) > np.mean(easy) + 0.2


def test_regime_features_include_interactions():
    c = Config(chunking="semantic", retrieval="hybrid")
    assert len(features(c, 0.0, "regime")) > len(features(c, 0.0, "additive"))


def test_regime_advice_beats_additive_and_marginal():
    configs, difficulty, y = sample_logged(315, np.random.default_rng(7))
    starts = sample_uniform(200, np.random.default_rng(99))
    marginal = MarginalModel().fit(configs, difficulty, y)
    additive = RidgeModel("additive").fit(configs, difficulty, y)
    regime = RidgeModel("regime").fit(configs, difficulty, y)
    r_marg = evaluate_advice(
        lambda c, cands: [marginal.delta(c, x) for x in cands], starts)
    r_add = evaluate_advice(
        lambda c, cands: additive.predict(cands) - additive.predict(c)[0],
        starts)
    r_reg = evaluate_advice(
        lambda c, cands: regime.predict(cands) - regime.predict(c)[0],
        starts)
    assert r_reg["mean_regret"] < r_add["mean_regret"] < r_marg["mean_regret"]
    assert r_reg["harmful_rate"] <= r_add["harmful_rate"]


def test_deterministic_sampling():
    a, da, ya = sample_logged(50, np.random.default_rng(3))
    b, db, yb = sample_logged(50, np.random.default_rng(3))
    assert a == b and np.allclose(ya, yb)
