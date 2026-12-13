"""Lightweight, rule-based explanations of flagged cells (no LLM needed).
`llm_prompt` builds the text you would hand to an LLM (e.g. Tabula-8B) for the optional comparison."""
import numpy as np


def explain_cell(X, i, j, center, sigma, cols, tol=0.02):
    v, e, s = X[i, j], center[i, j], sigma[i, j]
    if e != 0 and v != 0 and np.sign(v) == np.sign(e):
        k = np.log10(abs(v / e))
        if abs(k) >= 0.9 and abs(k - round(k)) < 0.12:
            return "unit_scale", (f"'{cols[j]}' = {v:.4g}, expected ~{e:.4g}: "
                                  f"off by a factor ~10^{round(k)} (units error?)")
    for c in range(X.shape[1]):
        if c != j and abs(v - X[i, c]) <= tol * max(abs(v), 1e-9) and abs(X[i, c] - e) > 3 * s:
            return "wrong_col", f"'{cols[j]}' = {v:.4g} equals '{cols[c]}' in the same row (column mix-up?)"
    return "other", f"'{cols[j]}' = {v:.4g}, expected {e:.4g} +/- {s:.3g}: inconsistent with the rest of the row"


def truth_label(kind):
    return kind if kind in ("unit", "wrong_col") else "other"


def pred_label(lbl):
    return {"unit_scale": "unit"}.get(lbl, lbl)


def llm_prompt(row, cols):
    body = ", ".join(f"{c}={v:.4g}" for c, v in zip(cols, row))
    return ("The following table row may contain a corrupted cell (wrong unit, value from another "
            f"column or row, or an outlier). Identify the suspicious column and explain why.\nRow: {body}")
