"""Group-constrained Lagrangian PPO (per-group multipliers), built on the functions in ppo.py.

Plain Lagrangian PPO constrains the missed-event rate over ALL high-risk events with one multiplier, so a group of
events that is hard to detect can be missed far more often than the budget while the overall rate still looks fine.
Here every event belongs to a group (for example a mission group) and every group has its own multiplier lambda_g,
driven by that group's own missed-event rate with the same PID update as ppo.train_ppo:

    A = A_r - lambda_{g(event)} * A_c

Batches contain the same number of high-risk events from every group, so each group's missed rate is measured
with the same precision. (This reweights the groups in the fuel objective; the constraints are per group anyway.)
ppo.py is not changed: this file only imports from it.
"""
import time
import numpy as np
import pandas as pd
from env import FUEL_SCALE_G, cp_upper
from ppo import MLP, Adam, policy_loss_grad, gae, rollout


def train_ppo_group(es, groups, budget=0.10, n_iters=600, batch_pos=80, batch_neg=320, epochs=3,
                    minibatch=2048, lr_actor=3e-3, lr_critic=1e-2, clip=0.2, ent_coef=0.01, gae_lam=0.95, hidden=32,
                    kp=1.0, ki=0.1, kd=5.0, lam_init=1.0, lam_max=50.0, ema=0.9, seed=0, vf_coef=0.5):
    """groups: integer array 0..G-1, one entry per event of `es` (same order as es.hr / es.event_ids).
    budget: one number (same budget for every group) or a list with one budget per group (fraction, e.g. 0.10)."""
    groups = np.asarray(groups, int)
    assert len(groups) == len(es.lens), 'groups must have one entry per event in the EventSet'
    G = int(groups.max()) + 1
    budget = np.broadcast_to(np.asarray(budget, float), (G,)).copy()
    rng = np.random.default_rng(seed)
    d = es.X.shape[1]
    actor = MLP([d, hidden, hidden, 1], rng, out_std=0.01, out_bias=-3.0)
    crit_r = MLP([d, hidden, hidden, 1], rng)
    crit_c = MLP([d, hidden, hidden, 1], rng)
    opt_a, opt_r, opt_c = Adam(actor.p, lr_actor), Adam(crit_r.p, lr_critic), Adam(crit_c.p, lr_critic)
    pos_by_g = [np.where((es.hr == 1) & (groups == g))[0] for g in range(G)]
    assert all(len(p) > 0 for p in pos_by_g), 'every group needs at least one high-risk event in this EventSet'
    neg = np.where(es.hr == 0)[0]
    per_g = max(batch_pos // G, 1)
    lam = np.full(G, float(lam_init))
    miss_ema, prev_ema = None, None
    integ = np.full(G, lam_init / ki)
    log, t0 = [], time.time()
    for it in range(n_iters):
        ev = np.concatenate([rng.choice(p, per_g) for p in pos_by_g] + [rng.choice(neg, batch_neg)])
        ro = rollout(actor, es, ev, rng)
        B, K = ro['rew'].shape
        g_ev = groups[ev]
        Xf = ro['X'].reshape(-1, d)
        v_r = crit_r.forward(Xf).reshape(B, K)
        v_c = crit_c.forward(Xf).reshape(B, K)
        adv_r, adv_c = gae(ro['rew'], v_r, ro['tau'], gae_lam), gae(ro['cost'], v_c, ro['tau'], gae_lam)
        adv = adv_r - lam[g_ev][:, None] * adv_c
        targets_r, targets_c = adv_r + v_r, adv_c + v_c
        sel = ro['steps']
        Xs, a_s, lp_s, adv_s = ro['X'][sel], ro['a'][sel], ro['logp_old'][sel], adv[sel]
        adv_s = (adv_s - adv_s.mean()) / (adv_s.std() + 1e-8)
        tr_s, tc_s = targets_r[sel], targets_c[sel]
        n = len(Xs)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, minibatch):
                mb = perm[s:s + minibatch]
                z = actor.forward(Xs[mb])
                _, dz, _ = policy_loss_grad(z, a_s[mb], lp_s[mb], adv_s[mb], clip, ent_coef)
                opt_a.step(actor.p, actor.backward(dz))
                v = crit_r.forward(Xs[mb]); opt_r.step(crit_r.p, crit_r.backward(vf_coef * (v - tr_s[mb]) / len(mb)))
                v = crit_c.forward(Xs[mb]); opt_c.step(crit_c.p, crit_c.backward(vf_coef * (v - tc_s[mb]) / len(mb)))
        cost_ev = ro['cost'].sum(1)
        miss = np.array([cost_ev[(g_ev == g) & (ro['hr'] == 1)].mean() for g in range(G)])   # per-group missed rate in the batch
        miss_ema = miss if miss_ema is None else ema * miss_ema + (1 - ema) * miss
        e = miss_ema - budget
        integ = np.maximum(0.0, integ + e)
        d_term = np.maximum(0.0, miss_ema - prev_ema) if prev_ema is not None else np.zeros(G)
        lam = np.clip(kp * e + ki * integ + kd * d_term, 0.0, lam_max)
        prev_ema = miss_ema.copy()
        row = dict(iteration=it + 1, maneuver_pct=100 * ro['has'].mean(),
                   fuel_per_event_g=-(ro['rew'].sum(1) * FUEL_SCALE_G).mean(),
                   miss_worst_ema=float(miss_ema.max()),
                   entropy=float(policy_loss_grad(actor.forward(Xs), a_s, lp_s, adv_s, clip, 0.0)[2]))
        for g in range(G):
            row[f'lam_g{g}'], row[f'miss_ema_g{g}'] = float(lam[g]), float(miss_ema[g])
        log.append(row)
    return dict(actor=actor, log=pd.DataFrame(log), seconds=time.time() - t0, lam=float(lam.max()), lam_vec=lam.copy(),
                miss_ema_vec=miss_ema.copy())


def group_report(df, groups, names=None):
    """Per-group results of a policy. df: ppo.greedy_df output (same event order as `groups`).
    Returns one row per group plus an 'ALL' row; 'worst group' = the largest missed_pct among the group rows."""
    groups = np.asarray(groups, int)
    rows = []
    for g in list(range(int(groups.max()) + 1)) + ['ALL']:
        m = np.ones(len(df), bool) if g == 'ALL' else groups == g
        sub = df[m]
        hr, man = sub['high_risk'].to_numpy(bool), sub['maneuvered'].to_numpy(bool)
        k, n = int((hr & ~man).sum()), int(hr.sum())
        rows.append(dict(group='ALL' if g == 'ALL' else (names[g] if names else g), events=len(sub), high_risk=n, missed=k,
                         missed_pct=100 * k / n if n else np.nan, missed_upper95=100 * cp_upper(k, n) if n else np.nan,
                         maneuver_pct=100 * man.mean(), fuel_per_event_g=sub['fuel_g'].mean()))
    return pd.DataFrame(rows).round(2)
