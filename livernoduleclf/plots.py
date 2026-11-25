"""Result figures: the probability bar and the SHAP waterfall."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from . import clinical  # noqa: E402
from .bundle import SHORT, Prediction, feature_entry  # noqa: E402

RISK_COLORS = LinearSegmentedColormap.from_list("risk", ["#1a9850", "#a6d96a", "#fee08b", "#f46d43", "#d73027"])
UP, DOWN = "#e0453a", "#3b7dd8"   # raises the probability of malignancy / lowers it
INK, MUTED = "#222222", "#666666"   # text
HEAD = 7.0                          # length of the point of a waterfall bar, in points
COLUMN = 40.0                       # width of the column of changes at the right of a waterfall, in points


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


def _arrow(start: float, end: float, y: float, height: float, head: float, color: str) -> Polygon:
    """A bar from `start` to `end` that ends in a point, so that its direction can be read without its colour. `head`
    is the length of the point; a bar shorter than that is the point alone."""
    tip = math.copysign(min(abs(end - start), head), end - start)
    half = height / 2
    corners = [(start, y - half), (end - tip, y - half), (end, y), (end - tip, y + half), (start, y + half)]
    return Polygon(corners, closed=True, facecolor=color, edgecolor=color, linewidth=0.8, joinstyle="round", zorder=3)


def _signed(value: float) -> str:
    """'+0.07', '−0.02' or '0.00': a change of probability with a real minus sign."""
    text = f"{value:+.2f}"
    return "0.00" if text in ("+0.00", "-0.00") else text.replace("-", "−")


def waterfall(prediction: Prediction, radiomics: str = "sum", max_rows: int = 12, width: float = 8.0, row_height: float = 0.42,
              result: str = "this lesion", start: str = "average case"):
    """SHAP waterfall. Bars are additive on the model's scale (log-odds or probability); the axis is labelled in
    probabilities either way. `result` and `start` name the prediction and the value the bars start from."""
    return draw_waterfall(grouped_contributions(prediction, radiomics), prediction.base, prediction.scale, bool(prediction.imputed),
                          max_rows, width, row_height, result, start)


def _inside(fig, text, margin: float = 4.0) -> float:
    """Pixels by which `text` has to move to the right (negative: to the left) to lie within the figure."""
    box = text.get_window_extent(fig.canvas.get_renderer())
    return max(0.0, margin - box.x0) + min(0.0, fig.bbox.width - margin - box.x1)


def draw_waterfall(rows: list, base: float, scale: str = "probability", estimated: bool = False, max_rows: int = 12,
                   width: float = 8.0, row_height: float = 0.42, result: str = "this lesion", start: str = "average case"):
    """The waterfall of (label, contribution) rows that start from `base`. Each bar is an arrow: to the right and red when
    the input raises the probability, to the left and blue when it lowers it. The change of probability that each input
    makes is written in a column at the right."""
    rows = sorted(rows, key=lambda r: abs(r[1]))
    if len(rows) > max_rows:
        rest = rows[:len(rows) - max_rows + 1]
        rows = [(f"{len(rest)} other features", sum(c for _, c in rest))] + rows[len(rest):]
    sigmoid = (lambda v: v) if scale == "probability" else (lambda v: 1 / (1 + math.exp(-v)))
    logit = (lambda p: p) if scale == "probability" else (lambda p: math.log(p / (1 - p)))
    ends = [float(v) for v in np.cumsum([c for _, c in rows]) + base]
    starts = [base] + ends[:-1]
    final = ends[-1] if ends else base
    low, high = min([base] + ends), max([base] + ends)
    pad = max(0.02 if scale == "probability" else 0.15, 0.08 * (high - low))
    left, right = low - pad, high + pad

    legend = 0.30                                              # inches kept above the plot for the key
    fig, ax = plt.subplots(figsize=(width, row_height * (len(rows) + 4) + legend))
    ax.set_xlim(left, right)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=9, color=INK)
    ax.set_xticks([left, right], ["0.0", "0.0"], fontsize=9)       # stand-ins of the right height for the layout
    ax.set_xlabel("Probability of malignancy", fontsize=9, labelpad=20, color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", color="#bbbbbb", labelcolor=MUTED)
    if estimated:
        fig.text(0.01, 0.005, "* value not provided; estimated from the other inputs", fontsize=8, color=MUTED)
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, 0.03, 1, 1 - legend / height))
    fig.canvas.draw()

    # The plot area is now fixed. A column at its right edge takes the changes; the bars use the rest.
    points = fig.dpi / 72                                       # pixels per point
    column = COLUMN * points / ax.get_window_extent().width
    ax.set_xlim(left, right + column / (1 - column) * (right - left))
    ax.spines["bottom"].set_bounds(left, right)
    below = ax.transAxes.inverted().transform((0, ax.xaxis.label.get_window_extent(fig.canvas.get_renderer()).y1))[1]
    ax.xaxis.set_label_coords((1 - column) / 2, below)          # centred under the bars, at the height the layout gave it
    per_unit = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])        # pixels per unit of the axis
    marks, last = [], -math.inf
    for p in (0.01, 0.02, 0.05) + tuple(round(0.1 * k, 1) for k in range(1, 10)) + (0.95, 0.98, 0.99):
        if left <= logit(p) <= right and (logit(p) - last) * per_unit >= 26 * points:       # labels do not touch
            marks.append(p)
            last = logit(p)
    ax.set_xticks([logit(p) for p in marks], [f"{p:g}" for p in marks], fontsize=9)
    for p in marks:
        ax.plot([logit(p)] * 2, [-0.6, len(rows) - 0.55], color="#eeeeee", lw=0.8, zorder=0)
    for value in (base, final):
        ax.plot([value, value], [-0.6, len(rows) - 0.55], color="#bbbbbb", lw=0.8, zorder=1)

    size = np.array([width, height])                           # the key is laid out in inches and placed in figure fractions
    for offset, color, text, direction in ((0.12, UP, "raises the probability", 1), (2.05, DOWN, "lowers the probability", -1)):
        tail, middle = offset + (0 if direction > 0 else 0.26), height - 0.17
        key = _arrow(tail, tail + 0.26 * direction, middle, 0.11, 0.09, color)
        key.set_xy(key.get_xy() / size)
        key.set_transform(fig.transFigure)
        fig.patches.append(key)
        fig.text((offset + 0.33) / width, middle / height, text, fontsize=8, color=INK, va="center")
    head = HEAD * points / per_unit
    for y, ((label, contribution), begin, stop) in enumerate(zip(rows, starts, ends)):
        if stop == begin:
            ax.plot([begin, begin], [y - 0.31, y + 0.31], color="#999999", lw=1.5, zorder=3)
        else:
            ax.add_patch(_arrow(begin, stop, y, 0.62, head, UP if contribution > 0 else DOWN))
        ax.text(1.0, y, _signed(sigmoid(stop) - sigmoid(begin)), transform=ax.get_yaxis_transform(), va="center", ha="right",
                fontsize=9, color=INK)
        if y + 1 < len(rows):
            ax.plot([stop, stop], [y + 0.31, y + 0.69], color="#999999", lw=0.8, ls=":", zorder=2)
    top = ax.text(final, len(rows) - 0.5, f"{result} = {sigmoid(final):.3f}", ha="center", va="bottom", fontsize=10,
                  fontweight="bold", color=INK)
    top.set_x(final + _inside(fig, top) / per_unit)
    foot = ax.annotate(f"{start} = {sigmoid(base):.3f}", xy=(base, 0), xycoords=("data", "axes fraction"), xytext=(0, -20),
                       textcoords="offset points", ha="center", va="top", fontsize=9, color=MUTED)
    foot.set_position((_inside(fig, foot) / points, -20))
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
