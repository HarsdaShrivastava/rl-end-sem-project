# Phase 0 data check note

## Train file: 162634 CDMs, 13154 events, median CDMs/event 13
- last CDM time_to_tca (days): median 0.24; within 1 day: 9463, within 2 days: 10104
- usable events (last CDM <= 2 days AND first CDM >= 2 days): 8892
- usable events with final risk > 1e-4: 6 (0.07%)
- usable events with final risk > 1e-5: 31 (0.35%)
- usable events with final risk > 1e-6: 93 (1.05%)

## Official test file (cropped): 24484 CDMs, 2167 events
- CDM times: first median 6.68, last min 2.00 days
- true_risk > 1e-4: 17 (0.78%)
- true_risk > 1e-5: 56 (2.58%)
- true_risk > 1e-6: 150 (6.92%)

## Train events per mission (usable): events / high-risk
            events  high_risk
mission_id                   
1             1405         24
2             1182         15
3              343          9
4              208          5
5             1410         10
6              652          4
7             1267          1
9              261          0
10              58          0
13               4          0
14               5          1
15            1357         13
16              58          2
18              86          6
19             524          1
20              25          2
22              17          0
23              16          0
24              14          0

## Decision: GO (revised)
- Outcome = last CDM risk (train) / true_risk from private file (test).
- High-risk threshold: final risk > 1e-6 (1e-4 and 1e-5 give too few positives).
- Decisions use CDMs >= 2 days before closest approach. Safety budgets: 5%, 10%, 20%.
- Held-out-mission split dropped (0-6 positives per mission).
- Official test file has a higher share of high-risk events than train (limitation).

## Event IDs
- train and test files reuse the same ID numbers for different events (checked: first CDMs differ). Always read the two files separately.

## Splits (events | high-risk | %)
- train: 7113 | 74 | 1.04%
- val: 1779 | 19 | 1.07%
- TEST (official): 2167 | 150 | 6.92%