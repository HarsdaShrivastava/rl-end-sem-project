# Safe, Fuel-Efficient Satellite Collision-Avoidance Decisions with Constrained Reinforcement Learning

Course project for 22AIE401 Reinforcement Learning, Amrita Vishwa Vidyapeetham, Bengaluru.

**Team:** Harsda Shrivastava (BL.EN.U4AIE23047), Megha Patil (BL.EN.U4AIE23070)
**Guide:** Dr. Amudha J., Professor

## Summary

A satellite operator receives a stream of Conjunction Data Messages (CDMs) before a close approach and must decide when to commit to an avoidance maneuver. Waiting gives better information but makes the maneuver more expensive in fuel; a high-risk event that is never avoided is the failure that matters.

The decision is modelled as an episodic constrained MDP on the ESA Kelvins collision-avoidance data:

- **Action:** wait or maneuver (a maneuver ends the episode).
- **Reward:** negative fuel, from a physical fuel model.
- **Constraint:** the share of high-risk events that end without a maneuver stays below a chosen budget (5, 10, 15 or 20 %).

A Lagrangian PPO agent with a PID-controlled multiplier, written from scratch in NumPy, minimizes fuel under that budget. It is compared with a cutoff rule, a first-crossing rule, a risk-trend rule, a supervised gradient-boosted model, tabular Q-learning, and penalty PPO.

## Key results (official test set, 150 high-risk events, 5 seeds)

| Budget | Test missed (%) | Fuel per event (g) |
|---|---|---|
| 5 % | 9.5 | 2.96 |
| 10 % | 11.2 | 2.72 |
| 15 % | 13.5 | 2.54 |
| 20 % | 18.5 | 2.10 |

- At equal missed rate, PPO uses 18--24 % less fuel than the 2-day cutoff rule, and a comparable amount to first crossing and the supervised model.
- A smaller four-feature state generalizes better than richer states with only 74 training positives.
- A single global budget does not guarantee the budget per mission group.

## Folder layout

```
src/         code and unit tests (physics.py, env.py, baselines2.py, tabular.py, ppo.py, ppo_group.py, test_*.py)
splits/      event splits and features
results/     CSV files, figures, trained models
notebooks/   Colab notebooks (data check and fuel model, baselines, PPO experiments, demo)
data/        ESA Kelvins CDM files (not included, see below)
```

## How to run (Google Colab)

1. Download the ESA Kelvins collision-avoidance data (training file, test file and the true-risk file) and place it in `data/`.
2. Copy this repository to Google Drive as `MyDrive/cadrl`.
3. Open the notebooks in `notebooks/` in Colab, mount Drive, and run them in order:
   data check and fuel model, features and baselines, PPO experiments.
4. Run the learning-curve cell to regenerate `training_logs.csv`, and the demo cell to build the interactive demo (`collision_avoidance_demo.html`).
5. Run the tests: `pytest` inside `src/`.

One Lagrangian PPO run (600 iterations) takes about two minutes on the free Colab CPU.

## Libraries

Python 3, NumPy, pandas, SciPy, scikit-learn, Matplotlib, pytest. The PPO, Adam and neural network code uses NumPy only.

## References

Uriot et al., *Spacecraft collision avoidance challenge*, Astrodynamics, 2022. Ferrara et al., arXiv:2508.05876. Schulman et al., *Proximal Policy Optimization*, arXiv:1707.06347. Stooke et al., *Responsive Safety in RL by PID Lagrangian Methods*, ICML 2020. Full list in the project report.
