"""Result figures: the probability bar and the SHAP waterfall."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import clinical  # noqa: E402
from .bundle import SHORT, Prediction, feature_entry  # noqa: E402

RISK_COLORS = LinearSegmentedColormap.from_list("risk", ["#1a9850", "#a6d96a", "#fee08b", "#f46d43", "#d73027"])
UP, DOWN = "#e0453a", "#3b7dd8"   # pushes towards malignant / towards benign


def probability_bar(probability: float, thresholds: dict | None = None, width: float = 8.0):
    """Horizontal green-to-red bar with a pointer at the predicted probability, and the two thresholds that separate
    the low, intermediate and high risk groups."""
    fig, ax = plt.subplots(figsize=(width, 1.5))
    ax.imshow(np.linspace(0, 1, 512)[None, :], aspect="auto", cmap=RISK_COLORS, extent=(0, 1, 0, 1))
    thresholds = {name: value for name, value in (thresholds or {}).items() if name in ("rule_out", "rule_in")}
    for name, value in thresholds.items():
        ax.plot([value, value], [0, 1], color="white", lw=1.2, ls=(0, (3, 2)))
        ax.text(value, -0.12, name.replace("_", "-"), ha="center", va="top", fontsize=8, color="#444444")
    ax.plot([probability], [1.08], marker="v", markersize=14, color="#111111", clip_on=False)
    ax.text(probability, 1.42, f"{probability:.0%}", ha="center", va="bottom", fontsize=14, fontweight="bold", clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], fontsize=9)
    ax.tick_params(axis="x", length=0, pad=14 if thresholds else 3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Predicted probability of malignancy", fontsize=10, pad=30, loc="left")
    fig.subplots_adjust(top=0.52, bottom=0.34, left=0.03, right=0.97)
    return fig


def _value_text(column: str, value: float) -> str:
    entry = feature_entry(column)
    if entry["kind"] == "radiomic" or value is None or math.isnan(value):
        return "" if entry["kind"] == "radiomic" else "missing"
    variable = clinical.BY_NAME[column.split("=")[0]]
    if "=" in column:
        return "Yes" if value == 1 else "No"
    if variable.kind == "number":
        return f"{value:.3g}"
    index = int(round(value))
    return variable.choices[index] if 0 <= index < len(variable.choices) else f"{value:g}"


def grouped_contributions(prediction: Prediction, radiomics: str = "sum") -> list[tuple[str, float]]:
    """(label, contribution) rows. `radiomics`: "sum" for one bar, "sequence" for one bar per sequence, "all" for every feature."""
    rows, pooled = [], {}
    for column, contribution in prediction.contributions.items():
        entry = feature_entry(column)
        if entry["kind"] == "radiomic" and radiomics != "all":
            key = "Radiomics (sum)" if radiomics == "sum" else f"{SHORT[entry['sequence']]} radiomics (sum)"
            pooled[key] = pooled.get(key, 0.0) + contribution
            continue
        if entry["kind"] == "radiomic":
            rows.append((f"{SHORT[entry['sequence']]} {entry['feature']}", contribution))
            continue
        text = _value_text(column, prediction.values.get(column, float("nan")))
        star = "*" if column in prediction.imputed else ""
        rows.append((f"{text}{star} = {clinical.label_of(column)}", contribution))
    return rows + list(pooled.items())


def waterfall(prediction: Prediction, radiomics: str = "sum", max_rows: int = 12, width: float = 8.0, row_height: float = 0.42,
              result: str = "this lesion", start: str = "average case"):
    """SHAP waterfall. Bars are additive on the model's scale (log-odds or probability); the axis is labelled in
    probabilities either way. `result` and `start` name the prediction and the value the bars start from."""
    rows = sorted(grouped_contributions(prediction, radiomics), key=lambda r: abs(r[1]))
    if len(rows) > max_rows:
        rest = rows[:len(rows) - max_rows + 1]
        rows = [(f"{len(rest)} other features", sum(c for _, c in rest))] + rows[len(rest):]
    sigmoid = prediction.to_probability

    fig, ax = plt.subplots(figsize=(width, row_height * (len(rows) + 4)))
    position = prediction.base
    for y, (label, contribution) in enumerate(rows):
        color = UP if contribution >= 0 else DOWN
        ax.barh(y, contribution, left=position, color=color, height=0.62, zorder=3)
        end = position + contribution
        change = sigmoid(end) - sigmoid(position)
        ax.text(max(position, end), y, f" {change:+.2f}", va="center", ha="left", fontsize=9, color=color, zorder=4)
        if y + 1 < len(rows):
            ax.plot([end, end], [y, y + 1], color="#999999", lw=0.8, ls=":", zorder=2)
        position = end
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=9)
    ax.axvline(prediction.base, color="#bbbbbb", lw=0.8, zorder=1)
    ax.axvline(position, color="#bbbbbb", lw=0.8, zorder=1)

    points = [prediction.base, position] + list(np.cumsum([c for _, c in rows]) + prediction.base)
    low, high = min(points), max(points)
    if prediction.scale == "probability":
        pad = max(0.03, 0.18 * (high - low))
        ticks = [round(0.1 * k, 1) for k in range(11) if low - pad <= 0.1 * k <= high + pad * 2.2]
        if len(ticks) > 4 and width < 6:            # a narrow plot has no room for a label at every tenth
            ticks = [p for p in ticks if round(10 * p) % 2 == 0]
        ax.set_xticks(ticks, [f"{p:g}" for p in ticks], fontsize=9)
    else:
        pad = max(0.25, 0.18 * (high - low))
        ticks = [p for p in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
                 if low - pad <= math.log(p / (1 - p)) <= high + pad * 2.2]
        ax.set_xticks([math.log(p / (1 - p)) for p in ticks], [f"{p:g}" for p in ticks], fontsize=9)
    ax.set_xlim(low - pad, high + pad * 2.2)
    ax.set_xlabel("Probability of malignancy", fontsize=9, labelpad=20)
    ax.annotate(f"{start} = {sigmoid(prediction.base):.3f}", xy=(prediction.base, 0),
                xycoords=("data", "axes fraction"), xytext=(0, -20), textcoords="offset points", ha="center", va="top",
                fontsize=9, color="#555555")
    ax.text(position, len(rows) - 0.45, f"{result} = {sigmoid(position):.3f}", ha="center", va="bottom", fontsize=10,
            fontweight="bold")
    ax.set_ylim(-0.6, len(rows) - 0.2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eeeeee", zorder=0)
    if prediction.imputed:
        fig.text(0.01, 0.005, "* value not provided; estimated from the other inputs", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def _pixels(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())


def report(path, title: str, result: dict, bar, fall) -> None:
    """One-page PDF: probability bar, waterfall, entered values."""
    page = plt.figure(figsize=(8.27, 11.69))
    page.text(0.06, 0.955, "Liver observation: predicted malignancy risk", fontsize=15, fontweight="bold")
    page.text(0.06, 0.935, f"Model: {title}    {result['created']}    {result['software']}", fontsize=8, color="#444444")
    top = page.add_axes([0.05, 0.78, 0.90, 0.14])
    top.imshow(_pixels(bar))
    top.axis("off")
    middle = page.add_axes([0.05, 0.36, 0.90, 0.41])
    middle.imshow(_pixels(fall))
    middle.axis("off")
    page.text(0.06, 0.335, f"Predicted probability {result['probability']:.1%}  ({result['risk_group']} risk group)",
              fontsize=11, fontweight="bold")
    page.text(0.06, 0.305, "Entered values", fontsize=10, fontweight="bold")
    entered = [(clinical.BY_NAME[name].label, value) for name, value in (result.get("inputs") or {}).items()
               if name in clinical.BY_NAME]
    for index, (label, value) in enumerate(entered[:36]):
        column, row = divmod(index, 12)
        shown = "not provided" if value in (None, "") else value
        page.text(0.06 + 0.31 * column, 0.285 - 0.0175 * row, f"{label}: {shown}", fontsize=8)
    page.text(0.06, 0.035, result.get("notice", ""), fontsize=8, color="#aa2222")
    page.savefig(path)
    plt.close(page)
