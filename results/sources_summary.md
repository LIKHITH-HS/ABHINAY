# Experiment 2 - source valuation (backend=forest)

Spearman correlation of a source's score with (a) its true corruption rate and (b) the harm it does downstream (-delta quality). Mean over dataset x seed groups (each group = one set of sources).


## vs corruption rate

| dataset | FM | IsolationForest | LOF | Mahalanobis | RobustZ | missing_count |
|---|---|---|---|---|---|---|
| breast_cancer | 0.962 | 0.817 | 0.928 | 0.974 | 0.928 | nan |
| diabetes | 0.846 | 0.673 | 0.846 | 0.754 | 0.794 | nan |
| wine | 0.899 | 0.342 | 0.864 | 0.893 | 0.771 | nan |
| **mean** | 0.903 | 0.611 | 0.879 | 0.874 | 0.831 | nan |

## vs downstream harm

| dataset | FM | IsolationForest | LOF | Mahalanobis | RobustZ | missing_count |
|---|---|---|---|---|---|---|
| breast_cancer | -0.051 | 0.040 | 0.006 | -0.120 | -0.006 | nan |
| diabetes | 0.109 | -0.246 | 0.109 | 0.074 | 0.029 | nan |
| wine | 0.463 | 0.200 | 0.497 | 0.417 | 0.371 | nan |
| **mean** | 0.173 | -0.002 | 0.204 | 0.124 | 0.131 | nan |
