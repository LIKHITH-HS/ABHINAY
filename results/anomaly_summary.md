# Experiment 1 - anomaly detection (mean over seeds)

backend=forest, rate=0.1, seeds=3, splits=3


## row_auroc

|  | FM[forest] | IsolationForest | LOF | Mahalanobis | RobustZ(marginal) |
|---|---|---|---|---|---|
| breast_cancer/mixed | 0.833 | 0.774 | 0.904 | 0.707 | 0.792 |
| breast_cancer/outlier | 0.997 | 0.919 | 0.999 | 0.999 | 0.927 |
| breast_cancer/unit | 0.820 | 0.852 | 0.976 | 0.702 | 0.883 |
| breast_cancer/wrong_col | 0.849 | 0.808 | 0.933 | 0.764 | 0.822 |
| breast_cancer/wrong_row | 0.768 | 0.524 | 0.653 | 0.708 | 0.484 |
| diabetes/mixed | 0.760 | 0.689 | 0.727 | 0.631 | 0.691 |
| diabetes/outlier | 0.995 | 0.948 | 0.994 | 0.996 | 0.975 |
| diabetes/unit | 0.709 | 0.742 | 0.760 | 0.660 | 0.761 |
| diabetes/wrong_col | 0.657 | 0.506 | 0.506 | 0.615 | 0.480 |
| diabetes/wrong_row | 0.723 | 0.512 | 0.551 | 0.703 | 0.492 |
| wine/mixed | 0.855 | 0.849 | 0.849 | 0.818 | 0.846 |
| wine/outlier | 0.982 | 0.948 | 0.976 | 0.986 | 0.952 |
| wine/unit | 0.881 | 0.923 | 0.938 | 0.773 | 0.917 |
| wine/wrong_col | 0.882 | 0.857 | 0.878 | 0.827 | 0.841 |
| wine/wrong_row | 0.615 | 0.536 | 0.520 | 0.592 | 0.473 |
| **mean** | 0.822 | 0.759 | 0.811 | 0.765 | 0.756 |

## row_ap

|  | FM[forest] | IsolationForest | LOF | Mahalanobis | RobustZ(marginal) |
|---|---|---|---|---|---|
| breast_cancer/mixed | 0.658 | 0.277 | 0.801 | 0.490 | 0.458 |
| breast_cancer/outlier | 0.979 | 0.406 | 0.996 | 0.989 | 0.477 |
| breast_cancer/unit | 0.589 | 0.424 | 0.928 | 0.440 | 0.689 |
| breast_cancer/wrong_col | 0.675 | 0.339 | 0.858 | 0.568 | 0.537 |
| breast_cancer/wrong_row | 0.408 | 0.106 | 0.211 | 0.333 | 0.104 |
| diabetes/mixed | 0.549 | 0.325 | 0.556 | 0.418 | 0.484 |
| diabetes/outlier | 0.975 | 0.646 | 0.981 | 0.984 | 0.877 |
| diabetes/unit | 0.490 | 0.482 | 0.606 | 0.418 | 0.581 |
| diabetes/wrong_col | 0.304 | 0.110 | 0.127 | 0.273 | 0.102 |
| diabetes/wrong_row | 0.363 | 0.101 | 0.132 | 0.320 | 0.097 |
| wine/mixed | 0.695 | 0.647 | 0.729 | 0.677 | 0.677 |
| wine/outlier | 0.872 | 0.639 | 0.908 | 0.947 | 0.799 |
| wine/unit | 0.745 | 0.753 | 0.844 | 0.616 | 0.815 |
| wine/wrong_col | 0.691 | 0.579 | 0.724 | 0.645 | 0.683 |
| wine/wrong_row | 0.177 | 0.118 | 0.108 | 0.155 | 0.115 |
| **mean** | 0.611 | 0.397 | 0.634 | 0.552 | 0.500 |

## cell_auroc

|  | FM[forest] | RobustZ(marginal) |
|---|---|---|
| breast_cancer/mixed | 0.753 | 0.853 |
| breast_cancer/outlier | 1.000 | 0.998 |
| breast_cancer/unit | 0.867 | 0.961 |
| breast_cancer/wrong_col | 0.825 | 0.918 |
| breast_cancer/wrong_row | 0.849 | 0.484 |
| diabetes/mixed | 0.719 | 0.680 |
| diabetes/outlier | 1.000 | 0.997 |
| diabetes/unit | 0.704 | 0.616 |
| diabetes/wrong_col | 0.642 | 0.483 |
| diabetes/wrong_row | 0.722 | 0.464 |
| wine/mixed | 0.887 | 0.859 |
| wine/outlier | 0.997 | 0.996 |
| wine/unit | 0.870 | 0.985 |
| wine/wrong_col | 0.921 | 0.927 |
| wine/wrong_row | 0.665 | 0.450 |
| **mean** | 0.828 | 0.778 |

## Rule-based explanation accuracy (detected corrupted cells, z>3)

| injected kind | mean | count |
|---|---|---|
| outlier | 0.942 | 69.000 |
| unit | 0.686 | 51.000 |
| wrong_col | 0.939 | 33.000 |
| wrong_row | 0.875 | 8.000 |
