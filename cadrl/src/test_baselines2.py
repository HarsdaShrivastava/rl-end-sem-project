import numpy as np, pandas as pd
from env import *
from baselines2 import *
from test_env import make_data


def test_vectorised_evaluation_matches_the_environment():
    raw, events = make_data()
    f = add_history_features(build_features(raw))
    env = CollisionEnv(f, events)
    for tau in [-30.0, -9.5, -8.5, -7.5, -6.0]:
        ref = summarize(evaluate_policy(env, FirstCrossing(tau)), n_boot=50)
        got = summarize(make_evaluator(f, events, None, f['risk'].to_numpy())(tau), n_boot=50)
        assert ref == got, (tau, ref, got)
        ref = summarize(evaluate_policy(env, Cutoff(2.0, tau)), n_boot=50)
        got = summarize(make_evaluator(f, events, None, last_cdm_score(f))(tau), n_boot=50)
        assert ref == got, (tau, ref, got)


def test_runmax_uses_only_the_past():
    raw, events = make_data()
    f = add_history_features(build_features(raw))
    e1 = f[f.event_id == 1]
    assert list(e1['runmax']) == [-9.0, -8.0, -7.0]
    assert (f.groupby('event_id')['runmax'].diff().dropna() >= 0).all()
