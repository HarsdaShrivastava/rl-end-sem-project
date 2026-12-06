import numpy as np, pandas as pd, pytest
from env import *
from tabular import *
from test_env import make_data


def test_state_index_bins_and_range():
    assert state_index(2.5, -30, 0) == state_index(2.9, -20, 0.5)            # same time bin, risk bin, flat trend
    assert state_index(3.0, -30, 0) != state_index(2.99, -30, 0)             # time edge at 3 days
    assert state_index(6.5, -3, 5) == N_STATES - 1                            # highest bins, rising
    assert state_index(2.0, -30, -5) == 0                                     # lowest bins, falling
    s = state_indices(pd.DataFrame(dict(t=[2.5, 6.5], risk=[-30.0, -3.0], drisk=[-5.0, 5.0])))
    assert list(s) == [0, N_STATES - 1]


def test_flat_evaluation_matches_the_environment():
    raw, events = make_data()
    f = build_features(raw)
    env = CollisionEnv(f, events)
    fe = FlatEvents(f, events)
    rng = np.random.default_rng(0)
    for _ in range(20):
        Q = rng.normal(size=(N_STATES, 2))
        ref = evaluate_policy(env, QPolicy(Q)).sort_values('event_id').reset_index(drop=True)
        got = outcomes_df(fe, Q).sort_values('event_id').reset_index(drop=True)
        assert (ref['maneuvered'].values == got['maneuvered'].values).all()
        assert np.allclose(ref['fuel_g'].values, got['fuel_g'].values)
        assert np.allclose(ref['t_maneuver'].values, got['t_maneuver'].values, equal_nan=True)


def toy_eps():
    # state A (index 80) always precedes a high-risk end; state B (index 3) always a safe end
    hi = ([80, 80], [10.0, 20.0], 1)
    lo = ([3, 3], [10.0, 20.0], 0)
    return [hi] * 20 + [lo] * 20


def test_q_learning_learns_the_obvious_policy_on_a_toy_problem():
    out = train_q(toy_eps(), lam=10.0, strategy=('eps', 0.1), n_episodes=4000, seed=0)
    Q = out['Q']
    assert Q[80, 1] > Q[80, 0]          # dangerous state: maneuver (cost 0.2) beats waiting (penalty 10)
    assert Q[3, 0] > Q[3, 1]            # safe state: wait (0) beats maneuvering (-0.2)


def test_every_strategy_runs_and_is_reproducible():
    for strat in [('eps', 0.1), ('eps_decay', 1.0, 0.05), ('softmax', 0.2)]:
        a = train_q(toy_eps(), 10.0, strat, n_episodes=500, seed=3)['Q']
        b = train_q(toy_eps(), 10.0, strat, n_episodes=500, seed=3)['Q']
        c = train_q(toy_eps(), 10.0, strat, n_episodes=500, seed=4)['Q']
        assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_oracle_is_at_least_as_good_as_any_policy_and_never_is_worst():
    raw, events = make_data()
    f = build_features(raw)
    fe = FlatEvents(f, events)
    rng = np.random.default_rng(1)
    for lam in [1.0, 10.0, 100.0]:
        orc, nev = oracle_return(fe, lam, 0.5), never_return(fe, lam, 0.5)
        for _ in range(20):
            g = greedy_return(rng.normal(size=(N_STATES, 2)), fe, lam, 0.5)
            assert nev - 1e-9 <= orc and g <= orc + 1e-9


def test_training_curve_and_convergence_measure():
    raw, events = make_data()
    f = build_features(raw)
    fe = FlatEvents(f, events)
    out = train_q(episode_lists(fe), 10.0, ('eps', 0.1), n_episodes=2000, seed=0, eval_fe=fe, eval_every=500)
    assert len(out['curve']) == 4 and out['seconds'] >= 0
    e = episodes_to_fraction(out['curve'], never_return(fe, 10.0, 0.2))
    assert e in (500, 1000, 1500, 2000)
