"""Replay environment, baseline policies and evaluation tools for the collision-avoidance project.

One episode = one real conjunction event replayed CDM by CDM. At each CDM the agent chooses
0 = wait or 1 = maneuver now. A maneuver ends the episode: fuel is paid and (assumption) the
collision risk is removed. Waiting past the last decision CDM ends the episode; the safety cost is 1
if the event is high-risk. The final outcome is never part of the observation.
"""
import numpy as np
import pandas as pd
from physics import maneuver_fuel, maneuver_fuel_fixed_phase

FUEL_SCALE_G = 50.0                       # reward = -fuel_g / FUEL_SCALE_G
RAW_COLS = ['t', 'risk', 'log_miss', 'log_sigma', 'drisk', 'k']
OBS_SCALE = np.array([7.0, 10.0, 5.0, 5.0, 5.0, 20.0])
INFEASIBLE_FUEL_G = 1000.0                # used if less than one orbit is left


# ----------------------------------------------------------------------------- features
def build_features(raw, horizon=2.0):
    """Decision-CDM table: only CDMs at least `horizon` days before closest approach, ordered in time.
    Adds log features, the change in risk since the previous CDM, the CDM index and the fuel (grams)
    of a maneuver made at that CDM under both fuel models."""
    d = raw[raw['time_to_tca'] >= horizon].copy()
    d = d.sort_values(['event_id', 'time_to_tca'], ascending=[True, False]).reset_index(drop=True)
    d['t'] = d['time_to_tca']
    d['log_miss'] = np.log10(d['miss_distance'].clip(lower=1.0))
    sig = d['c_sigma_t'].fillna(d['c_sigma_t'].median()).clip(lower=1.0)
    d['log_sigma'] = np.log10(sig)
    d['drisk'] = d.groupby('event_id')['risk'].diff().fillna(0.0)
    d['k'] = d.groupby('event_id').cumcount().astype(float)

    alt_all = (d['t_h_apo'] + d['t_h_per']) / 2.0
    alt_med = float(alt_all.median()) if alt_all.notna().any() else 700.0
    fixed, dyn = [], []
    for r in d.itertuples():
        alt = (r.t_h_apo + r.t_h_per) / 2.0
        if not np.isfinite(alt):
            alt = alt_med
        r_hb = (r.t_span + r.c_span) / 2.0
        if not np.isfinite(r_hb) or r_hb <= 0:
            r_hb = 10.0                                   # paper's default hard-body radius (m)
        f = maneuver_fuel_fixed_phase(r.t, alt)
        fixed.append(f['fuel_kg'] * 1000.0 if f['feasible'] else INFEASIBLE_FUEL_G)
        try:
            rp = np.array([r.relative_position_r, r.relative_position_t, r.relative_position_n])
            rv = np.array([r.relative_velocity_r, r.relative_velocity_t, r.relative_velocity_n])
            sb = bplane_cov_safe(rp, rv, [r.t_sigma_r, r.t_sigma_t, r.t_sigma_n],
                                 [r.c_sigma_r, r.c_sigma_t, r.c_sigma_n])
            g = maneuver_fuel(r.t, r.miss_distance, r.relative_position_t, sb, r_hb, alt)
            dyn.append(g['fuel_kg'] * 1000.0 if (g['feasible'] and np.isfinite(g['fuel_kg'])) else np.nan)
        except Exception:
            dyn.append(np.nan)
    d['fuel_fixed_g'] = fixed
    d['fuel_dyn_g'] = dyn
    return d[['event_id'] + RAW_COLS + ['fuel_fixed_g', 'fuel_dyn_g']]


def bplane_cov_safe(rp, rv, st, sc):
    from physics import bplane_cov
    with np.errstate(all='ignore'):
        sb = bplane_cov(rp, rv, st, sc)
    if not np.all(np.isfinite(sb)) or np.linalg.det(sb) <= 0:
        raise ValueError('degenerate covariance')
    return sb


# ----------------------------------------------------------------------------- environment
class CollisionEnv:
    """Gymnasium-style API (reset / step) without requiring gymnasium."""

    def __init__(self, features, events, fuel_model='fixed', seed=0):
        assert fuel_model in ('fixed', 'dynamic')
        self.fuel_model = fuel_model
        self.rng = np.random.default_rng(seed)
        hr = events['high_risk'].to_dict()
        self._ev = {}
        for eid, g in features.groupby('event_id', sort=True):
            if eid not in hr:
                continue
            fuel = g['fuel_fixed_g'].to_numpy(float)
            if fuel_model == 'dynamic':
                dyn = g['fuel_dyn_g'].to_numpy(float)
                fuel = np.where(np.isfinite(dyn), dyn, fuel)    # rare NaN: fall back to fixed model
            self._ev[eid] = dict(raw=g[RAW_COLS].to_numpy(float), fuel=fuel, high_risk=int(hr[eid]))
        self.event_ids = sorted(self._ev)
        self._cur, self._k, self._done = None, 0, True

    # observation seen by the agent (scaled) and the raw values used by rule-based baselines
    def _obs(self):
        return np.clip(self._cur['raw'][self._k] / OBS_SCALE, -6.0, 6.0).astype(np.float32)

    def _info(self):
        n = len(self._cur['raw'])
        nxt = float(self._cur['raw'][self._k + 1, 0]) if self._k + 1 < n else None
        # next_t is only for the cutoff baseline (a real operator knows the clock); learned agents use obs only
        return dict(raw=self._cur['raw'][self._k].copy(), next_t=nxt)

    def reset(self, event_id=None, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if event_id is None:
            event_id = self.event_ids[int(self.rng.integers(len(self.event_ids)))]
        self._cur, self._k, self._done = self._ev[event_id], 0, False
        self.event_id = event_id
        return self._obs(), self._info()

    def step(self, action):
        if self._done:
            raise RuntimeError('episode finished: call reset()')
        ev, k = self._cur, self._k
        n, hr = len(ev['raw']), ev['high_risk']
        if int(action) == 1:                                     # maneuver now
            self._done = True
            fuel = float(ev['fuel'][k])
            info = dict(maneuvered=True, t_maneuver=float(ev['raw'][k, 0]), fuel_g=fuel, cost=0.0,
                        high_risk=hr, missed=False, unnecessary=not hr)
            return self._obs(), -fuel / FUEL_SCALE_G, True, False, info
        if k == n - 1:                                           # waited past the last decision CDM
            self._done = True
            info = dict(maneuvered=False, t_maneuver=np.nan, fuel_g=0.0, cost=float(hr),
                        high_risk=hr, missed=bool(hr), unnecessary=False)
            return self._obs(), 0.0, True, False, info
        self._k += 1
        return self._obs(), 0.0, False, False, self._info()


# ----------------------------------------------------------------------------- baseline policies
# every policy is called as policy(obs, info); rule-based ones use info['raw'] = [t, risk, log_miss, log_sigma, drisk, k]
class NeverManeuver:
    def __call__(self, obs, info): return 0

class AlwaysManeuverFirst:
    def __call__(self, obs, info): return 1

class FirstCrossing:
    """Maneuver at the first CDM whose risk (log10) exceeds tau."""
    def __init__(self, tau): self.tau = tau
    def __call__(self, obs, info): return int(info['raw'][1] > self.tau)

class Cutoff:
    """Standard practice: at the cutoff time T_cut use the latest CDM received and maneuver if its risk exceeds tau.
    The maneuver is costed at that CDM's own time (up to ~8 h earlier than T_cut, i.e. slightly cheaper:
    a conservative choice for the comparison)."""
    def __init__(self, T_cut, tau): self.T_cut, self.tau = T_cut, tau
    def __call__(self, obs, info):
        t, risk = info['raw'][0], info['raw'][1]
        last_before_cut = (info['next_t'] is None) or (info['next_t'] < self.T_cut)
        return int(last_before_cut and t >= self.T_cut and risk > self.tau)

class RiskTrend:
    """Maneuver at the first CDM where risk + beta * (change in risk since last CDM) exceeds tau."""
    def __init__(self, tau, beta): self.tau, self.beta = tau, beta
    def __call__(self, obs, info): return int(info['raw'][1] + self.beta * info['raw'][4] > self.tau)


# ----------------------------------------------------------------------------- evaluation
def evaluate_policy(env, policy, event_ids=None):
    ids = env.event_ids if event_ids is None else list(event_ids)
    rows = []
    for eid in ids:
        obs, info = env.reset(event_id=eid)
        done = False
        while not done:
            obs, rew, done, _, info = env.step(policy(obs, info))
        rows.append((eid, info['high_risk'], info['maneuvered'], info['t_maneuver'], info['fuel_g']))
    return pd.DataFrame(rows, columns=['event_id', 'high_risk', 'maneuvered', 't_maneuver', 'fuel_g'])


def cp_upper(k, n, alpha=0.05):
    """One-sided (1 - alpha) Clopper-Pearson upper bound for a rate with k events out of n."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(1 - alpha, k + 1, n - k))


def summarize(df, n_boot=1000, seed=0):
    """Metrics for one policy on one set of events (df from evaluate_policy)."""
    rng = np.random.default_rng(seed)
    hr = df['high_risk'].to_numpy(bool)
    man = df['maneuvered'].to_numpy(bool)
    n_pos = int(hr.sum())
    missed = ~man[hr]
    if n_pos:
        boot = rng.choice(missed.astype(float), size=(n_boot, n_pos)).mean(axis=1)
        lo, hi = 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)
        up = 100 * cp_upper(int(missed.sum()), n_pos)
    else:
        lo = hi = up = np.nan
    return dict(n_events=len(df), n_high_risk=n_pos,
                missed_pct=100 * missed.mean() if n_pos else np.nan, missed_CI95=f'{lo:.0f}-{hi:.0f}',
                missed_upper95=up,
                unnecessary_pct=100 * man[~hr].mean() if (~hr).any() else np.nan,
                maneuver_pct=100 * man.mean(),
                fuel_per_event_g=df['fuel_g'].mean(),
                fuel_per_maneuver_g=df.loc[man, 'fuel_g'].mean() if man.any() else np.nan)


def sweep_tau(env, make_policy, taus, event_ids):
    """Evaluate make_policy(tau) for every tau on the given events."""
    rows = []
    for tau in taus:
        s = summarize(evaluate_policy(env, make_policy(tau), event_ids), n_boot=200)
        rows.append(dict(tau=tau, missed_pct=s['missed_pct'], unnecessary_pct=s['unnecessary_pct'],
                         fuel_per_event_g=s['fuel_per_event_g']))
    return pd.DataFrame(rows)


def pick_tau(sweep, budget_pct):
    """Highest alarm level (least waste) whose missed rate is within the budget. Returns (tau, feasible)."""
    ok = sweep[sweep['missed_pct'] <= budget_pct]
    if len(ok):
        return float(ok['tau'].max()), True
    return float(sweep['tau'].min()), False


def visibility_table(features, events, thresholds=(-4, -5, -6, -8, -10, -15, -29.9)):
    """For high-risk events: share whose highest risk across the decision CDMs exceeds each level.
    Shows how many dangerous events are visible at all before the decision horizon."""
    mx = features.groupby('event_id')['risk'].max()
    hr_ids = [e for e, v in events['high_risk'].items() if v == 1 and e in mx.index]
    m = mx.loc[hr_ids]
    return pd.DataFrame({'risk_level_log10': thresholds,
                         'pct_of_high_risk_events_visible': [100 * (m > t).mean() for t in thresholds]}).round(1)
