import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def auroc_ap(mask, score):
    mask, score = np.ravel(mask).astype(int), np.ravel(score)
    if mask.min() == mask.max():
        return np.nan, np.nan
    return roc_auc_score(mask, score), average_precision_score(mask, score)


def md_table(df, floatfmt="{:.3f}"):
    cols = [df.index.name or ""] + list(map(str, df.columns))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)
