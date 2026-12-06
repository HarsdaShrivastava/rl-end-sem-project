import numpy as np, pandas as pd, pytest
from env import *
from physics import maneuver_fuel_fixed_phase


def make_raw(eid, times, risks, mission=1):
    n = len(times)
    return pd.DataFrame(dict(
        event_id=eid, time_to_tca=times, risk=risks, mission_id=mission,
        miss_distance=[800.0] * n, c_sigma_t=[4000.0] * n,
        relative_position_r=[300.0] * n, relative_position_t=[800.0] * n, relative_position_n=[200.0] * n,
        relative_velocity_r=[-2000.0] * n, relative_velocity_t=[5000.0] * n, relative_velocity_n=[6000.0] * n,
        t_sigma_r=[40.0] * n, t_sigma_t=[300.0] * n, t_sigma_n=[50.0] * n,
        c_sigma_r=[200.0] * n, c_sigma_n=[300.0] * n,
        t_span=[8.0] * n, c_span=[2.0] * n, t_h_apo=[710.0] * n, t_h_per=[690.0] * n))


def make_data():
    a = make_raw(1, [6.5, 5.0, 3.0, 1.5, 0.4], [-9.0, -8.0, -7.0, -5.5, -5.0])   # high-risk event, last CDM inside 2 days
    b = make_raw(2, [6.0, 4.0, 2.5, 0.8], [-20.0, -18.0, -22.0, -30.0])         # low-risk event
    raw = pd.concat([a, b]).reset_index(drop=True)
    raw['c_sigma_t'] = 4000.0
    raw['c_sigma_r'] = 200.0
    events = pd.DataFrame({'high_risk': [1, 0]}, index=[1, 2])
    return raw, events


def test_features_only_contain_cdms_at_least_horizon_days_out():
    raw, events = make_data()
    f = build_features(raw, horizon=2.0)
    assert (f['t'] >= 2.0).all()
    assert len(f[f.event_id == 1]) == 3 and len(f[f.event_id == 2]) == 3
    assert (build_features(raw, horizon=1.0)['t'] >= 1.0).all()


def test_replay_is_deterministic():
    raw, events = make_data()
    f = build_features(raw)
    e1, e2 = CollisionEnv(f, events), CollisionEnv(f, events)
    for env in (e1, e2):
        env.seq = []
        obs, info = env.reset(event_id=1)
        env.seq.append(obs)
        done = False
        while not done:
            obs, r, done, _, info = env.step(0)
            env.seq.append(obs)
    assert all(np.array_equal(a, b) for a, b in zip(e1.seq, e2.seq))


def test_observation_does_not_depend_on_the_outcome_label():
    raw, events = make_data()
    f = build_features(raw)
    flipped = pd.DataFrame({'high_risk': [0, 1]}, index=[1, 2])
    seqs = []
    for ev in (events, flipped):
        env = CollisionEnv(f, ev)
        obs, info = env.reset(event_id=1)
        s, done = [obs], False
        while not done:
            obs, r, done, _, info = env.step(0)
            s.append(obs)
        seqs.append(s)
    assert all(np.array_equal(a, b) for a, b in zip(*seqs))
    assert len(obs) == len(RAW_COLS)              # no extra (outcome) entries in the observation


def test_waiting_through_a_high_risk_event_costs_one_and_no_fuel():
    raw, events = make_data()
    env = CollisionEnv(build_features(raw), events)
    env.reset(event_id=1)
    done, steps = False, 0
    while not done:
        obs, r, done, _, info = env.step(0); steps += 1
    assert steps == 3 and r == 0.0 and info['cost'] == 1.0 and info['missed'] and not info['maneuvered']


def test_maneuvering_on_a_high_risk_event_removes_the_cost_and_pays_fuel():
    raw, events = make_data()
    f = build_features(raw)
    env = CollisionEnv(f, events)
    env.reset(event_id=1)
    obs, r, done, _, info = env.step(1)
    expected_g = maneuver_fuel_fixed_phase(6.5, 700.0)['fuel_kg'] * 1000
    assert done and info['cost'] == 0.0 and not info['missed']
    assert info['fuel_g'] == pytest.approx(expected_g) and r == pytest.approx(-expected_g / FUEL_SCALE_G)


def test_unnecessary_maneuver_is_flagged_and_waiting_on_a_safe_event_is_free():
    raw, events = make_data()
    env = CollisionEnv(build_features(raw), events)
    env.reset(event_id=2)
    _, r, done, _, info = env.step(1)
    assert info['unnecessary'] and r < 0
    env.reset(event_id=2)
    done = False
    while not done:
        _, r, done, _, info = env.step(0)
    assert info['cost'] == 0.0 and r == 0.0 and not info['maneuvered']


def test_cannot_step_after_the_episode_ends():
    raw, events = make_data()
    env = CollisionEnv(build_features(raw), events)
    env.reset(event_id=1); env.step(1)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_later_maneuver_costs_more_fixed_fuel():
    raw, events = make_data()
    env = CollisionEnv(build_features(raw), events)
    fuels = []
    for k in range(3):
        env.reset(event_id=1)
        for _ in range(k): env.step(0)
        fuels.append(env.step(1)[4]['fuel_g'])
    assert fuels[0] < fuels[1] < fuels[2]


def test_baselines_and_evaluation():
    raw, events = make_data()
    env = CollisionEnv(build_features(raw), events)
    never = summarize(evaluate_policy(env, NeverManeuver()))
    always = summarize(evaluate_policy(env, AlwaysManeuverFirst()))
    assert never['missed_pct'] == 100 and never['fuel_per_event_g'] == 0
    assert always['missed_pct'] == 0 and always['unnecessary_pct'] == 100
    fc = evaluate_policy(env, FirstCrossing(-8.5)).set_index('event_id')    # event 1 crosses at its 2nd CDM
    assert bool(fc.loc[1, 'maneuvered']) and fc.loc[1, 't_maneuver'] == 5.0 and not bool(fc.loc[2, 'maneuvered'])
    cut = evaluate_policy(env, Cutoff(2.0, -7.5)).set_index('event_id')      # decides at the last CDM >= 2 days
    assert bool(cut.loc[1, 'maneuvered']) and cut.loc[1, 't_maneuver'] == 3.0
    cut2 = evaluate_policy(env, Cutoff(2.0, -6.0)).set_index('event_id')
    assert not bool(cut2.loc[1, 'maneuvered'])


def test_dynamic_fuel_model_runs_and_falls_back_when_nan():
    raw, events = make_data()
    f = build_features(raw)
    f.loc[f.index[0], 'fuel_dyn_g'] = np.nan
    env = CollisionEnv(f, events, fuel_model='dynamic')
    env.reset(event_id=1)
    info = env.step(1)[4]
    assert np.isfinite(info['fuel_g']) and info['fuel_g'] > 0


def test_clopper_pearson_and_pick_tau():
    assert cp_upper(0, 150) == pytest.approx(1 - 0.05 ** (1 / 150), rel=1e-6)
    assert cp_upper(10, 10) == 1.0
    sweep = pd.DataFrame({'tau': [-9, -8, -7], 'missed_pct': [5.0, 12.0, 30.0]})
    assert pick_tau(sweep, 10) == (-9.0, True) and pick_tau(sweep, 3) == (-9.0, False)
