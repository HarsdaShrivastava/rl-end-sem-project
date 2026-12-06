"""PPO, penalty PPO and Lagrangian PPO written from scratch in NumPy (hand-derived gradients, own Adam).

Because the replayed CDM stream does not depend on the agent's actions, an episode is a stopping problem:
the agent steps through the CDMs of an event and stops (maneuvers) at some step, or never. Whole events are
processed as padded batches. Safety cost: 1 if a high-risk event ends without a maneuver.

Lagrangian PPO: reward critic V_r and cost critic V_c; the policy follows A = A_r - lambda * A_c, and lambda is
raised by dual ascent when the measured missed-event rate is above the budget and lowered when there is slack.
"""
import time
import numpy as np
import pandas as pd
from env import FUEL_SCALE_G

STATE_VARIANTS = {'minimal':  ['t', 'risk', 'log_miss', 'log_sigma'],
                  'rich':     ['t', 'risk', 'log_miss', 'log_sigma', 'drisk', 'k', 'runmax'],
                  'rich_gbm': ['t', 'risk', 'log_miss', 'log_sigma', 'drisk', 'k', 'runmax', 'gbm']}
SCALES = dict(t=7.0, risk=10.0, log_miss=5.0, log_sigma=5.0, drisk=5.0, k=20.0, runmax=10.0)


def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
def softplus(z): return np.logaddexp(0.0, z)


# ----------------------------------------------------------------------------- data
def state_matrix(f, variant):
    f = f if 'runmax' in f.columns else f.assign(runmax=f.groupby('event_id')['risk'].cummax())
    cols = []
    for c in STATE_VARIANTS[variant]:
        v = np.log10(np.clip(f['gbm'].to_numpy(float), 1e-6, 1.0)) / 3.0 if c == 'gbm' else f[c].to_numpy(float) / SCALES[c]
        cols.append(np.clip(v, -6.0, 6.0))
    return np.stack(cols, axis=1)


class EventSet:
    """Events as flat arrays (one row per decision CDM) plus padded index arrays for batching."""
    def __init__(self, X, fuel, starts, lens, hr, t=None, event_ids=None):
        self.X, self.fuel, self.t = np.asarray(X, float), np.asarray(fuel, float), t
        self.starts, self.lens, self.hr = np.asarray(starts, int), np.asarray(lens, int), np.asarray(hr, int)
        self.event_ids = event_ids
        self.K = int(self.lens.max())
        ar = np.arange(self.K)
        self.mask = ar[None, :] < self.lens[:, None]
        self.idx = np.where(self.mask, self.starts[:, None] + ar[None, :], 0)

    @classmethod
    def from_frame(cls, f, events, ids=None, variant='rich', fuel_model='fixed'):
        if ids is not None:
            f = f[f['event_id'].isin(ids)]
        sizes = f.groupby('event_id', sort=False).size()
        lens = sizes.to_numpy()
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        fuel = f['fuel_fixed_g'].to_numpy(float)
        if fuel_model == 'dynamic':
            dyn = f['fuel_dyn_g'].to_numpy(float)
            fuel = np.where(np.isfinite(dyn), dyn, fuel)
        return cls(state_matrix(f, variant), fuel, starts, lens, events['high_risk'].reindex(sizes.index).to_numpy(int),
                   t=f['t'].to_numpy(float), event_ids=sizes.index.to_numpy())

    def gather(self, ev):
        idx, m = self.idx[ev], self.mask[ev]
        return self.X[idx] * m[..., None], m, self.fuel[idx] * m, self.hr[ev], self.lens[ev]


# ----------------------------------------------------------------------------- network and optimiser
class MLP:
    """Fully connected network with tanh hidden layers and a scalar linear output; manual backprop."""
    def __init__(self, sizes, rng, out_std=None, out_bias=0.0):
        self.p = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            std = (out_std if (i == len(sizes) - 2 and out_std is not None) else 1.0) / np.sqrt(a)
            self.p += [rng.normal(0.0, std, (a, b)), np.zeros(b)]
        self.p[-1] = self.p[-1] + out_bias

    def forward(self, X):
        self.acts = [X]
        h = X
        n_layers = len(self.p) // 2
        for i in range(n_layers):
            h = h @ self.p[2 * i] + self.p[2 * i + 1]
            if i < n_layers - 1:
                h = np.tanh(h)
            self.acts.append(h)
        return h[:, 0]

    def backward(self, dout):
        """Gradients of sum(dout * output) with respect to all parameters (same layout as self.p)."""
        n_layers = len(self.p) // 2
        grads = [None] * len(self.p)
        d = dout[:, None]
        for i in range(n_layers - 1, -1, -1):
            grads[2 * i] = self.acts[i].T @ d
            grads[2 * i + 1] = d.sum(0)
            if i > 0:
                d = (d @ self.p[2 * i].T) * (1.0 - self.acts[i] ** 2)
        return grads


class Adam:
    def __init__(self, params, lr, max_norm=0.5, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.max_norm, self.b1, self.b2, self.eps, self.t = lr, max_norm, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        norm = np.sqrt(sum((g ** 2).sum() for g in grads))
        scale = min(1.0, self.max_norm / (norm + 1e-12)) if self.max_norm else 1.0
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            g = g * scale
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh, vh = self.m[i] / (1 - self.b1 ** self.t), self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


# ----------------------------------------------------------------------------- PPO pieces
def policy_loss_grad(z, a, logp_old, adv, clip, ent_coef):
    """Clipped PPO objective with entropy bonus for a Bernoulli policy pi = sigmoid(z).
    Returns the loss and its gradient with respect to the logits z (mean over the batch)."""
    n = len(z)
    pi = sigmoid(z)
    logp = np.where(a == 1, -softplus(-z), -softplus(z))
    ratio = np.exp(logp - logp_old)
    active = np.where(adv >= 0, ratio <= 1 + clip, ratio >= 1 - clip)       # the unclipped branch is the minimum
    surr = np.where(active, ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv)
    ent = pi * softplus(-z) + (1 - pi) * softplus(z)
    loss = -surr.mean() - ent_coef * ent.mean()
    dz = -(active * adv * ratio * (a - pi)) / n + ent_coef * z * pi * (1 - pi) / n
    return loss, dz, ent.mean()


def gae(rew, val, tau, lam, gamma=1.0):
    """Generalised advantage estimation on padded episodes. Episode b has steps 0..tau[b]; the value after the
    terminal step is 0. Steps after tau get advantage 0."""
    B, K = rew.shape
    adv = np.zeros((B, K))
    last = np.zeros(B)
    for k in range(K - 1, -1, -1):
        v_next = np.zeros(B) if k == K - 1 else val[:, k + 1]
        v_next = np.where(k == tau, 0.0, v_next)
        delta = rew[:, k] + gamma * v_next - val[:, k]
        last = np.where(k == tau, delta, delta + gamma * lam * last)
        last = np.where(k <= tau, last, 0.0)
        adv[:, k] = last
    return adv


def rollout(actor, es, ev_idx, rng):
    """Sample one episode for each event in ev_idx with the stochastic policy."""
    Xb, m, fuel, hr, lens = es.gather(ev_idx)
    B, K, d = Xb.shape
    z = actor.forward(Xb.reshape(-1, d)).reshape(B, K)
    pi = sigmoid(z)
    act = (rng.random((B, K)) < pi) & m
    has = act.any(1)
    tau = np.where(has, act.argmax(1), lens - 1)
    steps = np.arange(K)[None, :] <= tau[:, None]
    rows = np.arange(B)
    a = np.zeros((B, K)); a[rows[has], tau[has]] = 1.0
    logp_old = np.where(a == 1, -softplus(-z), -softplus(z))
    rew, cost = np.zeros((B, K)), np.zeros((B, K))
    rew[rows[has], tau[has]] = -fuel[rows[has], tau[has]] / FUEL_SCALE_G
    cost[rows[~has], tau[~has]] = hr[~has]
    return dict(X=Xb, steps=steps, a=a, logp_old=logp_old, rew=rew, cost=cost, tau=tau, has=has, hr=hr, B=B, K=K, d=d)


def train_ppo(es, mode='lagrangian', budget=0.10, penalty=1.0, n_iters=600, batch_pos=80, batch_neg=320, epochs=3,
              minibatch=2048, lr_actor=3e-3, lr_critic=1e-2, clip=0.2, ent_coef=0.01, gae_lam=0.95, hidden=32,
              dual='pid', dual_lr=0.02, kp=1.0, ki=0.1, kd=5.0, lam_init=1.0, lam_max=50.0, ema=0.9, seed=0, vf_coef=0.5):
    """mode 'penalty': fixed penalty per missed high-risk event. mode 'lagrangian': cost critic + dual ascent so that
    the missed rate among high-risk events is driven to `budget` (a fraction, e.g. 0.10)."""
    assert mode in ('penalty', 'lagrangian')
    rng = np.random.default_rng(seed)
    d = es.X.shape[1]
    actor = MLP([d, hidden, hidden, 1], rng, out_std=0.01, out_bias=-3.0)
    crit_r = MLP([d, hidden, hidden, 1], rng)
    crit_c = MLP([d, hidden, hidden, 1], rng)
    opt_a, opt_r, opt_c = Adam(actor.p, lr_actor), Adam(crit_r.p, lr_critic), Adam(crit_c.p, lr_critic)
    pos, neg = np.where(es.hr == 1)[0], np.where(es.hr == 0)[0]
    lam = penalty if mode == 'penalty' else lam_init
    miss_ema, prev_ema, integ, log, t0 = None, None, lam_init / ki, [], time.time()
    for it in range(n_iters):
        ev = np.concatenate([rng.choice(pos, batch_pos), rng.choice(neg, batch_neg)])
        ro = rollout(actor, es, ev, rng)
        B, K = ro['rew'].shape
        Xf = ro['X'].reshape(-1, d)
        v_r = crit_r.forward(Xf).reshape(B, K)
        if mode == 'penalty':
            adv = gae(ro['rew'] - lam * ro['cost'], v_r, ro['tau'], gae_lam)
            targets_r, targets_c, adv_c = adv + v_r, None, None
        else:
            v_c = crit_c.forward(Xf).reshape(B, K)
            adv_r, adv_c = gae(ro['rew'], v_r, ro['tau'], gae_lam), gae(ro['cost'], v_c, ro['tau'], gae_lam)
            adv = adv_r - lam * adv_c
            targets_r, targets_c = adv_r + v_r, adv_c + v_c
        sel = ro['steps']
        Xs, a_s, lp_s, adv_s = ro['X'][sel], ro['a'][sel], ro['logp_old'][sel], adv[sel]
        adv_s = (adv_s - adv_s.mean()) / (adv_s.std() + 1e-8)
        tr_s = targets_r[sel]
        tc_s = targets_c[sel] if targets_c is not None else None
        n = len(Xs)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, minibatch):
                mb = perm[s:s + minibatch]
                z = actor.forward(Xs[mb])
                _, dz, _ = policy_loss_grad(z, a_s[mb], lp_s[mb], adv_s[mb], clip, ent_coef)
                opt_a.step(actor.p, actor.backward(dz))
                v = crit_r.forward(Xs[mb]); opt_r.step(crit_r.p, crit_r.backward(vf_coef * (v - tr_s[mb]) / len(mb)))
                if tc_s is not None:
                    v = crit_c.forward(Xs[mb]); opt_c.step(crit_c.p, crit_c.backward(vf_coef * (v - tc_s[mb]) / len(mb)))
        miss = ro['cost'].sum() / max(int((ro['hr'] == 1).sum()), 1)           # batch missed rate among high-risk events
        miss_ema = miss if miss_ema is None else ema * miss_ema + (1 - ema) * miss
        if mode == 'lagrangian':
            e = miss_ema - budget
            if dual == 'ascent':                                           # plain dual ascent: lam integrates the error
                lam = float(np.clip(lam + dual_lr * e, 0.0, lam_max))
            else:                                                          # PID: proportional + integral + derivative of the error
                integ = max(0.0, integ + e)
                d_term = max(0.0, miss_ema - prev_ema) if prev_ema is not None else 0.0
                lam = float(np.clip(kp * e + ki * integ + kd * d_term, 0.0, lam_max))
            prev_ema = miss_ema
        fuel_event = -(ro['rew'].sum(1) * FUEL_SCALE_G).mean()
        log.append(dict(iteration=it + 1, lam=lam, miss_batch=miss, miss_ema=miss_ema, maneuver_pct=100 * ro['has'].mean(),
                        fuel_per_event_g=fuel_event, entropy=float(policy_loss_grad(actor.forward(Xs), a_s, lp_s, adv_s, clip, 0.0)[2])))
    return dict(actor=actor, log=pd.DataFrame(log), seconds=time.time() - t0, lam=lam)


# ----------------------------------------------------------------------------- evaluation
def probs_all(actor, es):
    return sigmoid(actor.forward(es.X))


def greedy_df(actor, es, thr=0.5):
    """Deterministic policy: maneuver at the first CDM where the maneuver probability exceeds thr."""
    act = probs_all(actor, es) > thr
    big = len(act)
    first = np.minimum.reduceat(np.where(act, np.arange(big), big), es.starts)
    man = first < big
    idx = np.minimum(first, big - 1)
    return pd.DataFrame(dict(event_id=es.event_ids if es.event_ids is not None else np.arange(len(es.lens)),
                             high_risk=es.hr, maneuvered=man,
                             t_maneuver=np.where(man, es.t[idx], np.nan) if es.t is not None else np.nan,
                             fuel_g=np.where(man, es.fuel[idx], 0.0)))


def expected_metrics(actor, es):
    """Exact expected metrics of the stochastic policy (no sampling noise)."""
    pi_pad = np.zeros((len(es.lens), es.K)); pi_pad[es.mask] = probs_all(actor, es)
    fuel_pad = np.zeros_like(pi_pad); fuel_pad[es.mask] = es.fuel
    surv_before = np.concatenate([np.ones((len(es.lens), 1)), np.cumprod(1 - pi_pad, axis=1)[:, :-1]], axis=1)
    p_never = np.prod(1 - pi_pad, axis=1)
    hr = es.hr == 1
    return dict(missed_pct=100 * p_never[hr].mean(), maneuver_pct=100 * (1 - p_never).mean(),
                fuel_per_event_g=float((pi_pad * surv_before * fuel_pad).sum(1).mean()))
