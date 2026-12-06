"""Fast (vectorised) evaluation of 'first CDM whose score exceeds a threshold' policies, plus history features.
Gives the same numbers as running env.evaluate_policy with the matching rule-based policy (checked in the cell)."""
import numpy as np
import pandas as pd
from env import summarize

SUP_FEATURES = ['t', 'risk', 'log_miss', 'log_sigma', 'drisk', 'k', 'runmax']


def add_history_features(f):
    """Running maximum of the risk seen so far in the event (uses only past and current CDMs)."""
    f = f.copy()
    f['runmax'] = f.groupby('event_id')['risk'].cummax()
    return f


def last_cdm_score(f):
    """Score that equals the risk only at the last decision CDM of each event (-inf elsewhere): the cutoff rule."""
    is_last = (f.groupby('event_id').cumcount(ascending=False) == 0).to_numpy()
    return np.where(is_last, f['risk'].to_numpy(), -np.inf)


def make_evaluator(f, events, ids, score):
    """Returns run(thr) -> per-event table (same format as env.evaluate_policy) for the policy
    'maneuver at the first CDM whose score exceeds thr'. f must be ordered by event and time (latest first)."""
    ids = list(events.index) if ids is None else list(ids)
    mask = f['event_id'].isin(ids).to_numpy()
    sub = f.loc[mask, ['event_id', 't', 'fuel_fixed_g']].reset_index(drop=True)
    sc = np.asarray(score)[mask]
    base = events.loc[ids, ['high_risk']].copy()
    base.index.name = 'event_id'

    def run(thr):
        first = sub[sc > thr].drop_duplicates('event_id').set_index('event_id')
        ev = base.join(first[['t', 'fuel_fixed_g']].rename(columns={'t': 't_maneuver', 'fuel_fixed_g': 'fuel_g'}))
        ev['maneuvered'] = ev['t_maneuver'].notna()
        ev['fuel_g'] = ev['fuel_g'].fillna(0.0)
        return ev.reset_index()[['event_id', 'high_risk', 'maneuvered', 't_maneuver', 'fuel_g']]
    return run


def sweep_eval(run, thrs):
    rows = []
    for thr in thrs:
        s = summarize(run(thr), n_boot=200)
        rows.append(dict(tau=thr, missed_pct=s['missed_pct'], unnecessary_pct=s['unnecessary_pct'],
                         maneuver_pct=s['maneuver_pct'], fuel_per_event_g=s['fuel_per_event_g']))
    return pd.DataFrame(rows)
