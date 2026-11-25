"""Figures of the manuscript and supplement, drawn from the scores and the tables that `report` writes
(`results/figures/*.png` at 300 dpi and `*.pdf`)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from livernoduleclf import bundle as bundles  # noqa: E402
from livernoduleclf import clinical, plots  # noqa: E402

from . import modeling, stats  # noqa: E402
from .common import Experiment  # noqa: E402

# One colour per model, wherever it appears (Okabe-Ito palette, distinguishable with colour-vision deficiency).
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
GREY, INK = "#8a8a8a", "#222222"
SET_TITLES = {"development": "Development set (out-of-fold)", "test": "Test set"}


def _style() -> None:
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.facecolor": "white"})


def _save(fig, folder, name: str) -> None:
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def feature_label(column: str) -> str:
    entry = bundles.feature_entry(column)
    if entry["kind"] != "radiomic":
        return clinical.label_of(column)
    return f"{bundles.SHORT[entry['sequence']]} {entry['feature'].replace('_', ' ')}"


# --- discrimination, calibration, clinical usefulness ------------------------------------------------------------
def roc(sets: list, family: dict, classifier: str, folder) -> None:
    """ROC curves of the main model family in each set; every distinct predicted value is an operating point."""
    from sklearn.metrics import roc_curve

    for scores in sets:
        fig, ax = plt.subplots(figsize=(4.6, 4.4))
        ax.plot([0, 1], [0, 1], color="#cccccc", lw=0.8, ls=":")
        for index, (pool, label) in enumerate(family.items()):
            p = scores.p[(pool, classifier)].to_numpy()
            fpr, tpr, _ = roc_curve(scores.y, p)
            interval = stats.auc_ci(scores.y, p, scores.patients)
            last = index == len(family) - 1
            ax.plot(fpr, tpr, color=COLORS[index], lw=2.0 if last else 1.1, zorder=3 if last else 2,
                    label=f"{label}: {interval['estimate']:.2f} ({interval['low']:.2f}–{interval['high']:.2f})")
        category = scores.info["lirads"].to_numpy(float)
        interval = stats.auc_ci(scores.y, category, scores.patients)
        fpr, tpr, _ = roc_curve(scores.y, category)
        ax.plot(fpr, tpr, color=GREY, lw=1.0, ls="--", marker="o", ms=3,
                label=f"LI-RADS category alone: {interval['estimate']:.2f} ({interval['low']:.2f}–{interval['high']:.2f})")
        ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(-0.01, 1), ylim=(0, 1.01), aspect="equal")
        ax.set_title(f"{SET_TITLES[scores.name]}: {len(scores.y)} lesions, {int(scores.y.sum())} malignant", loc="left")
        ax.legend(title="AUC (95% CI)", loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, title_fontsize=7)
        _save(fig, folder, f"roc_{scores.name}")


def calibration(tables, folder) -> None:
    curve = pd.read_csv(tables / "focus_model_calibration_curve.csv").query("role == 'primary'")
    measures = pd.read_csv(tables / "focus_model_calibration.csv").query("role == 'primary'")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
    for ax, name in zip(axes, SET_TITLES):
        part = curve[curve["set"] == name]
        ax.plot([0, 1], [0, 1], color="#cccccc", lw=0.8, ls=":")
        ax.plot(part["predicted"], part["observed"], color=COLORS[5], lw=1.4, marker="o", ms=4)
        text = [f"{len(part)} groups of {int(part['n'].min())}–{int(part['n'].max())} lesions"]
        for measure, label in (("slope", "Slope"), ("intercept", "Intercept"), ("brier", "Brier score")):
            row = measures[(measures["set"] == name) & (measures["measure"] == measure)].iloc[0]
            text.append(f"{label} {row['estimate']:.2f} ({row['low']:.2f} to {row['high']:.2f})")
        ax.text(0.03, 0.97, "\n".join(text), transform=ax.transAxes, va="top", fontsize=7)
        ax.set(xlabel="Predicted probability of malignancy", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_title(SET_TITLES[name], loc="left")
    axes[0].set_ylabel("Observed proportion malignant")
    _save(fig, folder, "calibration")


def decision_curves(tables, folder, family: dict) -> None:
    curves = pd.read_csv(tables / "focus_model_decision_curve.csv").query("role == 'primary'")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, name in zip(axes, SET_TITLES):
        part = curves[curves["set"] == name]
        primary = part[part["curve"] == list(family)[-1]]
        ax.fill_between(primary["threshold"], primary["net_benefit_low"], primary["net_benefit_high"], color=COLORS[5], alpha=0.15, lw=0)
        for index, (pool, label) in enumerate(family.items()):
            line = part[part["curve"] == pool]
            last = index == len(family) - 1
            ax.plot(line["threshold"], line["net_benefit"], color=COLORS[index], lw=2.0 if last else 1.0, label=label, zorder=3 if last else 2)
        ax.plot(primary["threshold"], primary["treat_all"], color=INK, lw=0.8, ls="--", label="Treat all")
        ax.axhline(0, color=GREY, lw=0.8, label="Treat none")
        ax.set(xlabel="Threshold probability", xlim=(0.05, 0.9), ylim=(-0.08, 0.46))
        ax.set_title(SET_TITLES[name], loc="left")
    axes[0].set_ylabel("Net benefit")
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.05, -0.2), ncol=2, frameon=False)
    _save(fig, folder, "decision_curves")


def pairwise(tables, folder, family: dict) -> None:
    """Paired AUC differences between the models of the main family (row minus column) with bootstrap p-values."""
    table = pd.read_csv(tables / "primary_model_pairwise.csv")
    pools, names = list(family), [label.replace(" + ", "\n+ ") for label in family.values()]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    for ax, name in zip(axes, SET_TITLES):
        part = table[table["set"] == name].set_index(["model", "compared_with"])
        grid = np.full((len(pools), len(pools)), np.nan)
        for (row, column), result in part.iterrows():
            i, j = pools.index(row), pools.index(column)
            grid[i, j] = result["difference"]
            ax.text(j, i, f"{result['difference']:+.2f}\np={result['p']:.3f}".replace("p=0.001", "p≤0.001"), ha="center", va="center",
                    fontsize=6, fontweight="bold" if result["p"] < 0.05 else "normal", color=INK)
        image = ax.imshow(grid, cmap="RdBu_r", vmin=-0.2, vmax=0.2)
        ax.set_xticks(range(len(pools) - 1), names[:-1], rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(len(pools)), names, fontsize=6)
        ax.set_xlim(-0.5, len(pools) - 1.5)
        ax.set_ylim(len(pools) - 0.5, 0.5)
        ax.set_title(SET_TITLES[name], loc="left")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=axes, shrink=0.7, pad=0.02)
    bar.set_label("AUC difference (row − column)")
    bar.outline.set_visible(False)
    _save(fig, folder, "pairwise")


def confusion(sets: list, column: tuple, folder) -> None:
    """Test-set confusion matrices of the primary model at the three thresholds fixed on development predictions."""
    development, test = sets
    cutoffs = modeling.thresholds_from(development.y, development.p[column].to_numpy())
    names = {"rule_out": "Rule-out threshold", "youden": "Youden threshold", "rule_in": "Rule-in threshold"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    p, y = test.p[column].to_numpy(), test.y
    for ax, (key, title) in zip(axes, names.items()):
        positive = p >= cutoffs[key]
        counts = np.array([[np.sum(~positive & (y == 0)), np.sum(positive & (y == 0))],
                           [np.sum(~positive & (y == 1)), np.sum(positive & (y == 1))]])
        ax.imshow(counts, cmap="Blues", vmin=0, vmax=counts.sum() * 0.6)
        for (i, j), value in np.ndenumerate(counts):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=11, color="white" if value > counts.sum() * 0.35 else INK)
        rates = stats._rates(y, positive)
        ax.set_xticks([0, 1], ["Benign", "Malignant"])
        ax.set_yticks([0, 1], ["Benign", "Malignant"], rotation=90, va="center")
        ax.set_xlabel(f"Predicted (probability ≥ {cutoffs[key]:.2f})")
        ax.set_title(f"{title}\nSens {rates['sensitivity']:.2f}, spec {rates['specificity']:.2f}, "
                     f"PPV {rates['ppv']:.2f}, NPV {rates['npv']:.2f}", fontsize=7.5, loc="left")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Reference standard")
    fig.tight_layout()
    _save(fig, folder, "confusion_test")


def subgroups(tables, folder) -> None:
    """AUC of the primary model in each subgroup, with the estimate and the number of lesions written beside each row."""
    table = pd.read_csv(tables / "focus_model_subgroups.csv").query("role == 'primary'")
    order = list(dict.fromkeys(table["subgroup"]))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 0.24 * len(order) + 1.0), sharey=True)
    for ax, name in zip(axes, SET_TITLES):
        part = table[table["set"] == name].set_index("subgroup")
        for position, group in enumerate(order):
            row = part.loc[group]
            estimate = "not estimable"
            if not pd.isna(row["auc"]):
                ax.plot([row["low"], row["high"]], [position, position], color=COLORS[0], lw=1.2)
                ax.plot(row["auc"], position, "o", color=COLORS[0], ms=4)
                estimate = f"{row['auc']:.2f} [{row['low']:.2f}–{row['high']:.2f}]"
            ax.text(1.04, position, estimate, va="center", fontsize=6, color=INK, transform=ax.get_yaxis_transform())
            ax.text(1.64, position, f"{int(row['malignant'])}/{int(row['lesions'])}", va="center", fontsize=6, color=GREY,
                    transform=ax.get_yaxis_transform())
        ax.axvline(0.5, color="#cccccc", lw=0.8, ls=":")
        ax.set(xlabel="AUC (95% CI)", xlim=(0.3, 1.0), ylim=(-0.7, len(order) - 0.3))
        ax.set_title(SET_TITLES[name], loc="left", fontsize=8)
        for x, header in ((1.04, "AUC [95% CI]"), (1.64, "Malignant /\nlesions")):
            ax.text(x, 1.0, header, va="bottom", fontsize=6, color=GREY, transform=ax.transAxes)
    axes[0].set_yticks(range(len(order)), [name[0].upper() + name[1:] for name in order])
    fig.subplots_adjust(wspace=1.05, right=0.84)
    _save(fig, folder, "subgroups")


# --- explanation ----------------------------------------------------------------------------------------------------
def shap_summary(tables, folder, bars: int = 15, dots: int = 9) -> None:
    """SHAP values of the primary model on the test set: mean absolute value per feature (`shap_importance`), and the
    value for each lesion of the most important features, with the other features summed in one row (`shap_beeswarm`)."""
    long = pd.read_parquet(tables / "primary_model_shap.parquet").query("set == 'test'")
    importance = long.groupby("feature")["shap"].apply(lambda s: s.abs().mean()).sort_values(ascending=False)
    shown = list(importance.index[:bars])[::-1]
    fig, ax = plt.subplots(figsize=(4.8, 0.27 * len(shown) + 0.9))
    kinds = [bundles.feature_entry(f)["kind"] for f in shown]
    ax.barh(range(len(shown)), importance[shown], height=0.6,
            color=[COLORS[3] if kind == "radiomic" else COLORS[0] if kind == "clinical" else COLORS[1] for kind in kinds])
    ax.set_yticks(range(len(shown)), [feature_label(f) for f in shown], fontsize=6.5)
    ax.set_xlabel("Mean |SHAP| (probability)")
    for label, color in (("Clinical", COLORS[0]), ("Semantic", COLORS[1]), ("Radiomic", COLORS[3])):
        ax.barh(-5, 0, color=color, label=label)
    ax.set_ylim(-0.7, len(shown) - 0.3)
    ax.legend(loc="lower right", frameon=False)
    _save(fig, folder, "shap_importance")

    shown = list(importance.index[:dots])[::-1]
    others = long[~long["feature"].isin(shown)].groupby("lesion_id")["shap"].sum()
    fig, ax = plt.subplots(figsize=(5.4, 0.3 * (len(shown) + 1) + 0.9))
    rng = np.random.default_rng(0)
    ax.scatter(others, rng.uniform(-0.22, 0.22, len(others)), color=GREY, s=7, linewidths=0)
    for position, feature in enumerate(shown, start=1):
        part = long[long["feature"] == feature]
        low, high = np.nanpercentile(part["value"], [5, 95])
        shade = np.clip((part["value"] - low) / (high - low), 0, 1) if high > low else np.full(len(part), 0.5)
        points = ax.scatter(part["shap"], position + rng.uniform(-0.22, 0.22, len(part)), c=shade, cmap="coolwarm", s=7,
                            vmin=0, vmax=1, linewidths=0)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_yticks(range(len(shown) + 1), [f"Sum of {importance.size - len(shown)} other features"] + [feature_label(f) for f in shown],
                  fontsize=6.5)
    ax.set_xlabel("SHAP value: change in predicted probability of malignancy")
    ax.set_ylim(-0.7, len(shown) + 0.7)
    bar = fig.colorbar(points, ax=ax, pad=0.02, aspect=30, ticks=[0, 1])
    bar.ax.set_yticklabels(["low", "high"])
    bar.set_label("Feature value", labelpad=-8)
    bar.outline.set_visible(False)
    _save(fig, folder, "shap_beeswarm")


def waterfall(exp: Experiment, column: tuple, folder, lesion: str):
    """SHAP waterfall of one lesion (a case example), drawn as the tool draws it, from a model that has not seen the
    lesion's patient; also in a compact size for a figure panel."""
    from .report import explain_lesion

    prediction = explain_lesion(exp, column, lesion)
    names = {"result": "Probability of Malignancy", "start": "Development Cohort Prevalence"}
    _save(plots.waterfall(prediction, width=6.2, **names), folder, f"waterfall_{lesion}")
    _save(plots.waterfall(prediction, width=5.7, row_height=0.27, **names), folder, f"waterfall_{lesion}_panel")
    return prediction


# --- second reader ------------------------------------------------------------------------------------------------
def second_reader(overlap: pd.DataFrame, agreement: pd.DataFrame, lesions: pd.DataFrame, folder) -> None:
    """Agreement between two readers: Dice of the masks by sequence, share of radiomic features by ICC, and the
    probability of the primary model with each reader's masks (`second_reader.report`)."""
    _style()
    order = [s for s in bundles.SHORT if (overlap["sequence"] == s).any()][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    rng = np.random.default_rng(0)
    for position, sequence in enumerate(order):
        dice = overlap.loc[overlap["sequence"] == sequence, "dice"].to_numpy()
        axes[0].scatter(dice, position + rng.uniform(-0.18, 0.18, len(dice)), s=5, color=COLORS[0], alpha=0.45, linewidths=0)
        low, middle, high = np.percentile(dice, [25, 50, 75])
        axes[0].plot([low, high], [position, position], color=INK, lw=1.4)
        axes[0].plot(middle, position, "o", color="white", mec=INK, ms=4.5, mew=1.1)
    axes[0].set_yticks(range(len(order)), [f"{bundles.SHORT[s]} (n={int((overlap['sequence'] == s).sum())})" for s in order])
    axes[0].set(xlabel="Dice between the two readers' masks", xlim=(0, 1), ylim=(-0.6, len(order) - 0.4))
    axes[0].set_title("A  Mask overlap", loc="left", fontweight="bold")

    part = agreement[agreement["image_type"] == "all"].set_index("sequence")
    shown = [s for s in order if s in part.index]
    high, middle = part.loc[shown, "icc_ge_0.90_pct"].to_numpy(), (part.loc[shown, "icc_ge_0.75_pct"] - part.loc[shown, "icc_ge_0.90_pct"]).to_numpy()
    for left, width, color, label in ((0, high, "#08519c", "ICC \u2265 0.90"), (high, middle, "#6baed6", "0.75 to 0.90"),
                                      (high + middle, 100 - high - middle, "#dbe9f6", "< 0.75")):
        axes[1].barh(range(len(shown)), width, left=left, height=0.62, color=color, label=label, edgecolor="white", linewidth=0.8)
    axes[1].set_yticks(range(len(shown)), [bundles.SHORT[s] for s in shown])
    axes[1].set(xlabel="Radiomic features (%)", xlim=(0, 100), ylim=(-0.6, len(shown) - 0.4))
    medians = axes[1].twinx()                # the median ICC of each sequence, as tick labels on the right
    medians.set_ylim(axes[1].get_ylim())
    medians.set_yticks(range(len(shown)), [f"{part.at[s, 'median_icc']:.2f}" for s in shown])
    medians.tick_params(length=0, labelsize=6.5)
    medians.set_ylabel("Median ICC", color=GREY, fontsize=6.5)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, handlelength=1.0, columnspacing=1.0)
    axes[1].set_title("B  Feature agreement", loc="left", fontweight="bold")

    ax = axes[2]
    for cutoff in (lesions["rule_out"].iloc[0], lesions["rule_in"].iloc[0]):
        ax.axvline(cutoff, color="#cccccc", lw=0.7, ls=":")
        ax.axhline(cutoff, color="#cccccc", lw=0.7, ls=":")
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.7)
    for outcome, color, label in ((0, COLORS[0], "Benign"), (1, COLORS[5], "Malignant")):
        rows = lesions[lesions["malignant"] == outcome]
        ax.scatter(rows["p_first_reader"], rows["p_second_reader"], s=11, color=color, label=label, alpha=0.85, linewidths=0.4,
                   edgecolors="white")
    ax.set(xlabel="Probability, first reader's masks", ylabel="Probability, second reader's masks", xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect("equal")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2)
    ax.set_title("C  Primary model", loc="left", fontweight="bold")
    fig.tight_layout(w_pad=1.6)
    ax.set_anchor("N")                  # the square panel starts at the height of the other two
    _save(fig, folder, "second_reader")


def run(exp: Experiment, sets: list, column: tuple) -> None:
    from .report import main_models

    _style()
    tables, folder = exp.root / "results" / "tables", exp.dir("results", "figures")
    lists, labels = modeling.feature_sets()
    family = {pool: labels[pool].split(" = ")[0].replace("T1W Dynamic", "T1W dynamic radiomics").replace(" + Clinical", " + clinical")
              .replace(" + Semantic", " + semantic") for pool in main_models(column[0], lists)}
    roc(sets, family, column[1], folder)
    calibration(tables, folder)
    decision_curves(tables, folder, family)
    pairwise(tables, folder, family)
    confusion(sets, column, folder)
    subgroups(tables, folder)
    shap_summary(tables, folder)
    examples = []
    for lesion in exp.config.get("example_lesions") or []:
        prediction = waterfall(exp, column, folder, lesion)
        examples += [{"lesion_id": lesion, "probability": prediction.probability, "average": prediction.base_probability,
                      "row": label, "contribution": value} for label, value in plots.grouped_contributions(prediction)]
        exp.log(f"figures: case example {lesion}, predicted probability {prediction.probability:.3f}")
    if examples:
        pd.DataFrame(examples).to_csv(tables / "case_examples.csv", index=False)
    exp.log(f"figures: written to {folder}")
