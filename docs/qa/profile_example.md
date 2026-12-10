# Dev profiling (not a speed benchmark)

Sampled CPU time includes timer overhead; estimated operator total is mean sampled time × calls. Stages may overlap (load/kick inside annealing). Missing profile = process ended without final diagnostic record.

| Case | Solver | Runs with profile | Greedy attempts | Greedy feasible | Peak RSS MiB mean | QUBO row entries mean |
|---|---|---|---|---|---|---|
| medium | DEV | 1 | 92 | 8 | 99.0 | 24305 |
| zero_slack_train | DEV | 1 | 6894 | 0 | 96.4 | 0 |
| replica_domains_train | DEV | 1 | 11595 | 0 | 96.4 | 0 |
| zone_bottleneck_holdout | DEV | 1 | 5443 | 0 | 96.4 | 0 |

| Case | Solver | Phase | Segments | Iterations | Wall s | Iterations/s | Stagnation stops |
|---|---|---|---|---|---|---|---|
| medium | DEV | 1 | 1 | 383264 | 0.828 | 462666 | 1 |
| medium | DEV | 2 | 2 | 413376 | 1.050 | 393730 | 1 |
| medium | DEV | 4 | 1 | 38208 | 0.090 | 426049 | 0 |

| Case | Solver | Phase | Operator | Calls | Proposed % | Accepted / proposed % | Proposal CPU μs | Commit CPU μs | Time samples | Estimated proposal CPU ms | Best updates | Best gain | Σ negative ΔE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium | DEV | 1 | best | 22658 | 2.9 | 100.0 | 3.32 | 2.06 | 709 | 75.3 | 12 | 300.0 | 20428.0 |
| medium | DEV | 1 | close | 7538 | 0.9 | 18.2 | 9.91 | 3.61 | 236 | 74.7 | 1 | 9.0 | 1512.0 |
| medium | DEV | 1 | ejection | 616 | 82.6 | 6.1 | 58.74 | 5.44 | 20 | 36.2 | 2 | 464.0 | 1850.0 |
| medium | DEV | 1 | flow | 57853 | 10.8 | 14.3 | 1.93 | 2.23 | 1808 | 111.7 | 9 | 252.0 | 19575.0 |
| medium | DEV | 1 | open | 1887 | 88.1 | 0.3 | 47.27 | 3.65 | 59 | 89.2 | 0 | 0.0 | 0.0 |
| medium | DEV | 1 | random | 243311 | 19.7 | 9.8 | 1.19 | 2.28 | 7604 | 288.4 | 18 | 435.0 | 36855.0 |
| medium | DEV | 1 | swap | 46394 | 18.3 | 7.7 | 2.17 | 3.41 | 1450 | 100.8 | 9 | 467.0 | 9501.0 |
| medium | DEV | 1 | three_way | 3006 | 24.6 | 17.2 | 14.26 | 4.23 | 94 | 42.9 | 2 | 59.0 | 1723.0 |
| medium | DEV | 2 | best | 24765 | 1.7 | 100.0 | 3.42 | 2.36 | 774 | 84.7 | 2 | 4.0 | 11568.0 |
| medium | DEV | 2 | block | 718 | 8.4 | 100.0 | 151.72 | 4.48 | 23 | 108.9 | 2 | 49.0 | 2099.0 |
| medium | DEV | 2 | close | 8354 | 6.2 | 3.5 | 11.79 | 2.55 | 262 | 98.5 | 0 | 0.0 | 1513.0 |
| medium | DEV | 2 | ejection | 938 | 74.4 | 3.0 | 69.49 | 3.96 | 30 | 65.2 | 0 | 0.0 | 684.0 |
| medium | DEV | 2 | flow | 61295 | 13.3 | 8.5 | 1.92 | 2.31 | 1916 | 117.5 | 0 | 0.0 | 9270.0 |
| medium | DEV | 2 | open | 2030 | 51.2 | 1.2 | 31.60 | 3.54 | 64 | 64.2 | 0 | 0.0 | 300.0 |
| medium | DEV | 2 | random | 260689 | 21.4 | 5.6 | 1.07 | 2.38 | 8147 | 277.7 | 3 | 50.0 | 22561.0 |
| medium | DEV | 2 | swap | 49632 | 25.2 | 4.3 | 2.28 | 3.49 | 1551 | 113.4 | 1 | 2.0 | 5027.0 |
| medium | DEV | 2 | three_way | 4953 | 25.3 | 6.6 | 11.91 | 4.93 | 155 | 59.0 | 0 | 0.0 | 5126.0 |
| medium | DEV | 4 | best | 9668 | 0.0 | 0.0 | 3.17 | — | 303 | 30.6 | 0 | 0.0 | 0.0 |
| medium | DEV | 4 | block | 90 | 0.0 | 0.0 | 121.12 | — | 3 | 10.9 | 0 | 0.0 | 0.0 |
| medium | DEV | 4 | ejection | 47 | 78.7 | 0.0 | 107.31 | — | 2 | 5.0 | 0 | 0.0 | 0.0 |
| medium | DEV | 4 | flow | 5693 | 12.8 | 1.2 | 1.62 | 2.72 | 178 | 9.2 | 0 | 0.0 | 0.0 |
| medium | DEV | 4 | random | 17841 | 19.9 | 0.9 | 0.95 | 3.23 | 558 | 17.0 | 0 | 0.0 | 0.0 |
| medium | DEV | 4 | swap | 4571 | 18.7 | 1.6 | 2.05 | 4.39 | 143 | 9.4 | 1 | 9.0 | 17.0 |
| medium | DEV | 4 | three_way | 297 | 23.2 | 0.0 | 10.11 | — | 10 | 3.0 | 0 | 0.0 | 0.0 |

| Case | Solver | Stage | Runs | Mean CPU ms |
|---|---|---|---|---|
| medium | DEV | annealing | 1 | 1969.19 |
| medium | DEV | build_qubo | 1 | 4.83 |
| medium | DEV | greedy | 1 | 21.31 |
| medium | DEV | init_search_state | 1 | 0.23 |
| medium | DEV | kick | 1 | 0.05 |
| medium | DEV | load | 1 | 0.75 |
| medium | DEV | prepare_instance | 1 | 0.39 |
| medium | DEV | prepare_penalty | 1 | 0.03 |
| zero_slack_train | DEV | greedy | 1 | 1996.07 |
| zero_slack_train | DEV | prepare_instance | 1 | 0.46 |
| zero_slack_train | DEV | prepare_penalty | 1 | 0.03 |
| replica_domains_train | DEV | greedy | 1 | 1996.05 |
| replica_domains_train | DEV | prepare_instance | 1 | 0.61 |
| replica_domains_train | DEV | prepare_penalty | 1 | 0.05 |
| zone_bottleneck_holdout | DEV | greedy | 1 | 1995.02 |
| zone_bottleneck_holdout | DEV | prepare_instance | 1 | 1.26 |
| zone_bottleneck_holdout | DEV | prepare_penalty | 1 | 0.08 |
