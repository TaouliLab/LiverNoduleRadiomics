"""Performance statistics. Lesions of one patient are correlated, so intervals and comparisons resample
patients (cluster bootstrap) unless stated otherwise."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

N_BOOT = 2000


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# --- resampling -----------------------------------------------------------------------------------------
def bootstrap(statistic, groups, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of `statistic(row_indices)`, resampling whole groups (patients) with replacement.

    Pass `groups=np.arange(n)` for an ordinary lesion-level bootstrap."""
    rng = np.random.default_rng(seed)
    _, member = np.unique(np.asarray(groups), return_inverse=True)
    rows = [np.flatnonzero(member == g) for g in range(member.max() + 1)]
    values = []
    for _ in range(n_boot):
        sample = np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))])
        try:
            values.append(statistic(sample))
        except ValueError:                     # a resample with one class only
            values.append(np.nan)
    return np.array(values, dtype=float)


def interval(distribution: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    low, high = np.nanpercentile(distribution, [50 * (1 - level), 100 - 50 * (1 - level)], axis=0)
    return low, high


def estimate(statistic, groups, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Point estimate on all rows with a bootstrap percentile interval."""
    distribution = bootstrap(statistic, groups, n_boot, seed)
    low, high = interval(distribution)
    return {"estimate": float(statistic(np.arange(len(groups)))), "low": float(low), "high": float(high)}


# --- agreement ------------------------------------------------------------------------------------------
def icc_agreement(values: np.ndarray) -> np.ndarray:
    """Two-way random-effects, absolute-agreement, single-measure ICC(2,1). `values` is [subjects, raters, ...];
    one coefficient is returned for each position of the remaining axes."""
    values = np.asarray(values, float)
    n, k = values.shape[:2]
    grand = values.mean(axis=(0, 1))
    rows = k * ((values.mean(axis=1) - grand) ** 2).sum(axis=0) / (n - 1)
    columns = n * ((values.mean(axis=0) - grand) ** 2).sum(axis=0) / (k - 1)
    error = (((values - grand) ** 2).sum(axis=(0, 1)) - rows * (n - 1) - columns * (k - 1)) / ((n - 1) * (k - 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rows - error) / (rows + (k - 1) * error + k * (columns - error) / n)


# --- discrimination -------------------------------------------------------------------------------------
def auc(y, p) -> float:
    """Area under the ROC curve from ranks (ties count half); the same value as scikit-learn's, much faster inside
    a bootstrap. Raises ValueError when only one class is present."""
    y = np.asarray(y).astype(bool)
    positives = int(y.sum())
    if positives in (0, len(y)):
        raise ValueError("AUC needs both classes")
    ranks = scipy_stats.rankdata(p)
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * (len(y) - positives)))


def auc_ci(y, p, groups, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return estimate(lambda rows: auc(y[rows], p[rows]), groups, n_boot, seed)


def auc_difference(y, p_new, p_old, groups, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """AUC(new) - AUC(old) on the same lesions, with a paired bootstrap interval and two-sided p-value."""
    y, p_new, p_old = np.asarray(y), np.asarray(p_new), np.asarray(p_old)
    difference = lambda rows: auc(y[rows], p_new[rows]) - auc(y[rows], p_old[rows])  # noqa: E731
    distribution = bootstrap(difference, groups, n_boot, seed)
    distribution = distribution[~np.isnan(distribution)]
    low, high = interval(distribution)
    p_value = 2 * min((distribution <= 0).mean(), (distribution >= 0).mean())
    return {"estimate": float(difference(np.arange(len(y)))), "low": float(low), "high": float(high),
            "p": float(min(1.0, max(p_value, 1 / len(distribution))))}


# --- calibration ------------------------------------------------------------------------------------------
def _recalibration(y, p) -> tuple[float, float, float]:
    """(slope, intercept at slope 1, Brier score)."""
    import statsmodels.api as sm

    y, p = np.asarray(y, float), np.asarray(p, float)
    x = logit(p)
    slope = sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial()).fit().params[1]
    intercept = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=x).fit().params[0]
    return float(slope), float(intercept), float(np.mean((p - y) ** 2))


def calibration(y, p, groups, n_boot: int = 1000, seed: int = 0) -> dict:
    """Calibration slope, calibration-in-the-large intercept and Brier score, each with a bootstrap interval."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    point = _recalibration(y, p)
    distribution = np.array([row for row in bootstrap_rows(lambda rows: _recalibration(y[rows], p[rows]), groups, n_boot, seed)])
    out = {}
    for index, name in enumerate(("slope", "intercept", "brier")):
        low, high = np.nanpercentile(distribution[:, index], [2.5, 97.5])
        out[name] = {"estimate": point[index], "low": float(low), "high": float(high)}
    return out


def bootstrap_rows(statistic, groups, n_boot: int, seed: int):
    """Like `bootstrap`, for statistics that return several numbers; failed resamples are skipped."""
    rng = np.random.default_rng(seed)
    _, member = np.unique(np.asarray(groups), return_inverse=True)
    rows = [np.flatnonzero(member == g) for g in range(member.max() + 1)]
    for _ in range(n_boot):
        sample = np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))])
        try:
            yield statistic(sample)
        except Exception:
            continue


def calibration_curve(y, p, bins: int = 8) -> pd.DataFrame:
    """Observed event rate by quantile bin of predicted probability."""
    frame = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    frame["bin"] = pd.qcut(frame["p"], bins, duplicates="drop")
    return frame.groupby("bin", observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)


# --- classification at a threshold ------------------------------------------------------------------------
def _rates(y, positive) -> dict:
    tp, fp = np.sum(positive & (y == 1)), np.sum(positive & (y == 0))
    fn, tn = np.sum(~positive & (y == 1)), np.sum(~positive & (y == 0))
    ratio = lambda a, b: a / b if b else np.nan  # noqa: E731
    return {"sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp), "ppv": ratio(tp, tp + fp),
            "npv": ratio(tn, tn + fn), "accuracy": ratio(tp + tn, len(y))}


def classification(y, p, threshold: float, groups, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Sensitivity, specificity, PPV, NPV and accuracy for `p >= threshold`, with bootstrap intervals."""
    y, positive = np.asarray(y), np.asarray(p) >= threshold
    point = _rates(y, positive)
    samples = pd.DataFrame(list(bootstrap_rows(lambda rows: _rates(y[rows], positive[rows]), groups, n_boot, seed)))
    return pd.DataFrame({"estimate": point, "low": samples.quantile(0.025), "high": samples.quantile(0.975)})


# --- clinical usefulness and reclassification ------------------------------------------------------------
def net_benefit(y, p, thresholds) -> np.ndarray:
    y, p = np.asarray(y), np.asarray(p)
    return np.array([(np.sum((p >= t) & (y == 1)) - np.sum((p >= t) & (y == 0)) * t / (1 - t)) / len(y) for t in thresholds])


def decision_curve(y, p, groups, thresholds=None, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Net benefit of the model, of treating all, and their difference, each with a bootstrap band."""
    y, p = np.asarray(y), np.asarray(p)
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2) if thresholds is None else np.asarray(thresholds)
    treat_all = lambda rows: net_benefit(y[rows], np.ones(len(rows)), thresholds)  # noqa: E731
    model = lambda rows: net_benefit(y[rows], p[rows], thresholds)  # noqa: E731
    everything = np.arange(len(y))
    samples = np.array(list(bootstrap_rows(lambda rows: np.stack([model(rows), treat_all(rows)]), groups, n_boot, seed)))
    advantage = samples[:, 0] - np.maximum(samples[:, 1], 0)
    return pd.DataFrame({
        "threshold": thresholds, "net_benefit": model(everything), "treat_all": treat_all(everything),
        "net_benefit_low": np.percentile(samples[:, 0], 2.5, axis=0), "net_benefit_high": np.percentile(samples[:, 0], 97.5, axis=0),
        "advantage_low": np.percentile(advantage, 2.5, axis=0), "advantage_high": np.percentile(advantage, 97.5, axis=0)})


def _reclassification(y, new, old, cutoffs) -> dict:
    event, nonevent = y == 1, y == 0
    up, down = new > old, new < old
    category = lambda p: np.digitize(p, cutoffs)  # noqa: E731
    cat_up, cat_down = category(new) > category(old), category(new) < category(old)
    return {
        "idi": (new[event].mean() - old[event].mean()) - (new[nonevent].mean() - old[nonevent].mean()),
        "nri_continuous": (up[event].mean() - down[event].mean()) + (down[nonevent].mean() - up[nonevent].mean()),
        "nri_events": cat_up[event].mean() - cat_down[event].mean(),
        "nri_nonevents": cat_down[nonevent].mean() - cat_up[nonevent].mean(),
        "nri_categorical": (cat_up[event].mean() - cat_down[event].mean()) + (cat_down[nonevent].mean() - cat_up[nonevent].mean()),
    }


def reclassification(y, p_new, p_old, groups, cutoffs, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """IDI and net reclassification improvement of `p_new` over `p_old`; `cutoffs` define the risk categories."""
    y, new, old = np.asarray(y), np.asarray(p_new, float), np.asarray(p_old, float)
    cutoffs = np.sort(np.asarray(cutoffs, float))
    point = _reclassification(y, new, old, cutoffs)
    samples = pd.DataFrame(list(bootstrap_rows(lambda rows: _reclassification(y[rows], new[rows], old[rows], cutoffs),
                                               groups, n_boot, seed)))
    return pd.DataFrame({"estimate": point, "low": samples.quantile(0.025), "high": samples.quantile(0.975)})


def per_patient(y, p, groups) -> tuple[np.ndarray, np.ndarray]:
    """Patient-level view: outcome is any malignant lesion, risk is the highest lesion probability."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(groups)}).groupby("g").max()
    return frame["y"].to_numpy(), frame["p"].to_numpy()


# --- association tables ---------------------------------------------------------------------------------------
def gee_logistic(table: pd.DataFrame, outcome: str, predictors: list, group: str) -> pd.DataFrame:
    """Logistic regression fitted as a generalized estimating equation with an intercept, the patient as cluster, an
    independence working correlation and robust (sandwich) standard errors. The odds ratios are population-averaged and
    stay consistent when a predictor differs between the lesions of a patient; the intervals and p-values allow for
    the correlation among those lesions. Returns odds ratios with 95% intervals and p-values; rows with missing values
    are dropped."""
    import statsmodels.api as sm

    data = table[[outcome, group] + predictors].dropna()
    model = sm.GEE(data[outcome].astype(float), sm.add_constant(data[predictors].astype(float)), groups=data[group],
                   family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence()).fit()
    bounds = model.conf_int()
    out = pd.DataFrame({"odds_ratio": np.exp(model.params), "low": np.exp(bounds[0]), "high": np.exp(bounds[1]),
                        "p": model.pvalues}).drop(index="const")
    out.attrs["n"] = len(data)
    return out


def largest_vif(predictors: pd.DataFrame) -> float:
    """Largest variance inflation factor among the predictors of a model (with an intercept): how far one of them is
    explained by the others."""
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    design = sm.add_constant(predictors.astype(float)).to_numpy()
    return float(max(variance_inflation_factor(design, column) for column in range(1, design.shape[1])))


def missingness_by_outcome(table: pd.DataFrame, y) -> pd.DataFrame:
    """Share of missing values per variable in benign and malignant lesions, with Fisher's exact test."""
    y = np.asarray(y)
    rows = []
    for column in table.columns:
        missing = table[column].isna().to_numpy()
        if not missing.any():
            continue
        counts = [[int((missing & (y == k)).sum()), int((~missing & (y == k)).sum())] for k in (0, 1)]
        rows.append({"variable": column, "missing_benign": counts[0][0], "missing_malignant": counts[1][0],
                     "pct_benign": 100 * counts[0][0] / max(1, sum(counts[0])),
                     "pct_malignant": 100 * counts[1][0] / max(1, sum(counts[1])),
                     "p": scipy_stats.fisher_exact(counts)[1]})
    return pd.DataFrame(rows)
