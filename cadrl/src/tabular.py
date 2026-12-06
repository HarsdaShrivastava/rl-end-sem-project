"""Tabular Q-learning for the collision-avoidance replay environment, with an exploration study.

State: (time-to-closest-approach bin, risk bin, risk-trend bin) = 5 x 6 x 3 = 90 states.
Safety: a penalty lam is subtracted from the reward when a high-risk event ends without a maneuver
(penalty method); lam is tuned to reach a missed-event budget.
Training samples high-risk events pos_frac of the time (they are about 1% of events).
"""
import math, random, time
import numpy as np
import pandas as pd
from env import FUEL_SCALE_G

T_EDGES = np.array([3.0, 4.0, 5.0, 6.0])               # days   -> 5 bins
R_EDGES = np.array([-15.0, -10.0, -8.0, -6.0, -4.0])   # log10  -> 6 bins
D_LOW, D_HIGH = -1.0, 1.0                              # change in log10 risk: falling / flat / rising -> 3 bins
N_T, N_R, N_D = 5, 6, 3
N_STATES = N_T * N_R * N_D


def state_index(t, risk, drisk):
    ti = int(np.searchsorted(T_EDGES, t, side='right'))
    ri = int(np.searchsorted(R_EDGES, risk, side='right'))
    di = 0 if drisk < D_LOW else (2 if drisk > D_HIGH else 1)
    return (ti * N_R + ri) * N_D + di


def state_indices(f):
    ti = np.searchsorted(T_EDGES, f['t'].to_numpy(float), side='right')
    ri = np.searchsorted(R_EDGES, f['risk'].to_numpy(float), side='right')
    d = f['drisk'].to_numpy(float)
    di = np.where(d < D_LOW, 0, np.where(d > D_HIGH, 2, 1))
    return (ti * N_R + ri) * N_D + di


class QPolicy:
    """Greedy policy from a Q-table, usable in env.evaluate_policy (policy(obs, info))."""
    def __init__(self, Q): self.Q = Q
    def __call__(self, obs, info):
        raw = info['raw']
        s = state_index(raw[0], raw[1], raw[4])
        return int(self.Q[s, 1] > self.Q[s, 0])


class FlatEvents:
    """Events stored as flat arrays (one row per decision CDM) for fast vectorised evaluation."""
    def __init__(self, f, events, ids=None):
        if ids is not None:
            f = f[f['event_id'].isin(ids)]
        sizes = f.groupby('event_id', sort=False).size()
        self.event_ids = sizes.index.to_numpy()
        self.lens = sizes.to_numpy()
        self.starts = np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(int)
        self.S = state_indices(f)
        self.fuel = f['fuel_fixed_g'].to_numpy(float)
        self.t = f['t'].to_numpy(float)
        self.hr = events['high_risk'].reindex(self.event_ids).to_numpy(int)

    def subset(self, mask):
        """Sub-collection of whole events selected by a boolean mask over events."""
        keep = np.repeat(mask, self.lens)
        out = object.__new__(FlatEvents)
        out.event_ids, out.lens = self.event_ids[mask], self.lens[mask]
        out.starts = np.concatenate([[0], np.cumsum(out.lens)[:-1]]).astype(int)
        out.S, out.fuel, out.t, out.hr = self.S[keep], self.fuel[keep], self.t[keep], self.hr[mask]
        return out


def greedy_outcomes(Q, fe):
    """Run the greedy policy of Q on every event: maneuver at the first CDM where Q(maneuver) > Q(wait)."""
    act = Q[fe.S, 1] > Q[fe.S, 0]
    big = len(fe.S)
    first = np.minimum.reduceat(np.where(act, np.arange(big), big), fe.starts)
    man = first < big
    idx = np.minimum(first, big - 1)
    return man, np.where(man, fe.fuel[idx], 0.0), np.where(man, fe.t[idx], np.nan)


def outcomes_df(fe, Q):
    man, fuel, tman = greedy_outcomes(Q, fe)
    return pd.DataFrame(dict(event_id=fe.event_ids, high_risk=fe.hr, maneuvered=man, t_maneuver=tman, fuel_g=fuel))


def weighted_return(returns, hr, pos_frac):
    """Mean shaped return under the training mix: pos_frac high-risk events, the rest not."""
    return pos_frac * returns[hr == 1].mean() + (1 - pos_frac) * returns[hr == 0].mean()


def greedy_return(Q, fe, lam, pos_frac):
    man, fuel, _ = greedy_outcomes(Q, fe)
    ret = np.where(man, -fuel / FUEL_SCALE_G, -lam * fe.hr)
    return weighted_return(ret, fe.hr, pos_frac)


def oracle_return(fe, lam, pos_frac):
    """Hindsight-optimal: knows the outcome. Dangerous events: pay the cheapest maneuver (or the penalty if cheaper);
    safe events: wait for free."""
    cheapest = np.minimum.reduceat(fe.fuel, fe.starts) / FUEL_SCALE_G
    ret = np.where(fe.hr == 1, -np.minimum(cheapest, lam), 0.0)
    return weighted_return(ret, fe.hr, pos_frac)


def never_return(fe, lam, pos_frac):
    return weighted_return(-lam * fe.hr.astype(float), fe.hr, pos_frac)


def episode_lists(fe):
    """Per-event python lists (fast to index in the training loop)."""
    eps = []
    for s, l, h in zip(fe.starts, fe.lens, fe.hr):
        eps.append(([int(x) for x in fe.S[s:s + l]], [float(x) for x in fe.fuel[s:s + l]], int(h)))
    return eps


def train_q(eps, lam, strategy, n_episodes=30000, seed=0, alpha=0.1, pos_frac=0.2,
            eval_fe=None, eval_every=1000):
    """Tabular Q-learning (off-policy TD control, gamma = 1, episodic).
    strategy: ('eps', e) | ('eps_decay', start, end) | ('softmax', temperature)."""
    rnd = random.Random(seed)
    pos = [i for i, e in enumerate(eps) if e[2] == 1]
    neg = [i for i, e in enumerate(eps) if e[2] == 0]
    Q = [[0.0, 0.0] for _ in range(N_STATES)]
    kind = strategy[0]
    curve, t0 = [], time.time()
    for i in range(n_episodes):
        if kind == 'eps':
            eps_i = strategy[1]
        elif kind == 'eps_decay':
            frac = min(i / (0.7 * n_episodes), 1.0)
            eps_i = strategy[1] * (strategy[2] / strategy[1]) ** frac
        ep = eps[pos[rnd.randrange(len(pos))] if rnd.random() < pos_frac else neg[rnd.randrange(len(neg))]]
        states, fuel, hr = ep
        n = len(states)
        for k in range(n):
            s = states[k]
            q0, q1 = Q[s]
            if kind == 'softmax':
                d = max(min((q1 - q0) / strategy[1], 30.0), -30.0)
                a = 1 if rnd.random() < 1.0 / (1.0 + math.exp(-d)) else 0
            elif rnd.random() < eps_i:
                a = rnd.randrange(2)
            else:
                a = 1 if q1 > q0 else (0 if q0 > q1 else rnd.randrange(2))
            if a == 1:
                Q[s][1] += alpha * (-fuel[k] / FUEL_SCALE_G - q1)
                break
            if k == n - 1:
                Q[s][0] += alpha * (-lam * hr - q0)
                break
            s2 = states[k + 1]
            Q[s][0] += alpha * (max(Q[s2]) - q0)
        if eval_fe is not None and (i + 1) % eval_every == 0:
            curve.append((i + 1, greedy_return(np.array(Q), eval_fe, lam, pos_frac)))
    return dict(Q=np.array(Q), curve=curve, seconds=time.time() - t0)


def episodes_to_fraction(curve, start_value, frac=0.95, last=3):
    """Episodes until the greedy return covers `frac` of the way from start_value to its final level."""
    vals = np.array([v for _, v in curve]); eps = [e for e, _ in curve]
    final = vals[-last:].mean()
    target = start_value + frac * (final - start_value)
    hit = np.where(vals >= target)[0]
    return eps[hit[0]] if len(hit) else eps[-1]
