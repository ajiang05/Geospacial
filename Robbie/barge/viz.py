"""Visualization layer for the barge freight forecasting project.

Every public ``plot_*`` function takes data plus an output path, writes a PNG
(matplotlib, Agg backend) and returns the path as ``str``.  ``build_dashboard``
writes one self-contained plotly HTML file (plotly.js loaded from the CDN).

Design rules applied everywhere
-------------------------------
* One palette (``PALETTE`` / ``SERIES``): categorical slots are assigned to
  entities in a fixed order, never cycled; model colours follow the model name.
* One y-scale per axes - measures with different units are stacked panels that
  share the time axis instead of a dual-axis chart.
* Titles state the takeaway (computed from the data where possible); the
  subtitle says what is plotted; axes carry units; drought windows are shaded
  light amber; a footer cites the sources and flags synthetic/proxy series
  using ``panel.attrs['sources']``.

This module codes defensively against the shared contract: it only *reads*
columns that exist, and imports ``barge.config`` / ``barge.network`` lazily
with fallbacks so it works while sibling modules are still being written.
"""
from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

__all__ = [
    "PALETTE",
    "SERIES",
    "MODEL_ORDER",
    "model_color",
    "drought_windows",
    "plot_rates_vs_stage",
    "plot_stage_rate_scatter",
    "plot_capacity_curve",
    "plot_network",
    "plot_network_comparison",
    "plot_forecasts",
    "plot_skill",
    "plot_inclusion",
    "plot_feature_heatmap",
    "build_dashboard",
    "render_all",
    "normalize_results",
]

# --------------------------------------------------------------------------- #
# Palette & style                                                              #
# --------------------------------------------------------------------------- #
PALETTE = {
    "surface": "#fcfcfb",
    "page": "#f9f9f7",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "drought": "#eda100",  # shaded at low alpha
    "critical": "#d03b3b",
    "good": "#0ca30c",
    "neutral": "#f0efec",
}
# Categorical slots, fixed order (validated reference palette).
SERIES = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#6250d6",  # 7 violet
    "#e34948",  # 8 red
]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f3a3a2", "#e34948", "#a32524"]

# Colour follows the entity: each known model has a permanent slot.
MODEL_ORDER = [
    "InteractionOLS",
    "SpikeSlabBSTS",
    "GBMTabular",
    "AR2",
    "Prophet",
    "NetworkOLS",
    "SeasonalNaive",
    "TabPFN",
    "RandomWalk",
    "ForwardOLS",
    "RidgeAll",
]
_RW_GREY = "#898781"

NETWORK_COLORS = {"with network": SERIES[0], "without network": SERIES[1]}

_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.labelcolor": PALETTE["ink2"],
    "axes.edgecolor": PALETTE["axis"],
    "axes.linewidth": 0.8,
    "axes.facecolor": PALETTE["surface"],
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": PALETTE["grid"],
    "grid.linewidth": 0.6,
    "xtick.color": PALETTE["muted"],
    "ytick.color": PALETTE["muted"],
    "xtick.labelcolor": PALETTE["ink2"],
    "ytick.labelcolor": PALETTE["ink2"],
    "legend.frameon": False,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "lines.linewidth": 1.6,
}

SOURCE_NOTE = (
    "Sources: USDA AMS Grain Transportation Report (barge rates, % of 1976 tariff); "
    "USGS NWIS (stage); NWS/AHPS (stage forecasts); USACE LPMS (lock tonnage); "
    "USDA FGIS (export inspections); EIA (PADD 2 diesel)."
)

_RATE_COL = "rate_st_louis"


def model_color(name: str) -> str:
    """Stable colour for a model name (strips '+net' / '-net' style suffixes)."""
    base = _base_model_name(name)
    if base == "RandomWalk":
        return _RW_GREY
    if base in MODEL_ORDER:
        return SERIES[MODEL_ORDER.index(base) % len(SERIES)]
    # Unknown model: deterministic slot from the name, still from the palette.
    return SERIES[sum(map(ord, base)) % len(SERIES)]


def _base_model_name(name: str) -> str:
    s = str(name)
    for sep in ("|", "[", "(", " +", " -", "+", "@"):
        if sep in s:
            s = s.split(sep)[0]
    for suf in ("_net", "_nonet", "_no_net", "_with_net", "_without_net", "-net", "-nonet"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s.strip()


# --------------------------------------------------------------------------- #
# Shared helpers                                                               #
# --------------------------------------------------------------------------- #
_DEFAULT_DROUGHTS = {
    "2012": ("2012-07-01", "2012-12-31"),
    "2022": ("2022-09-01", "2022-11-30"),
    "2023": ("2023-09-01", "2023-11-30"),
    "2024": ("2024-09-01", "2024-11-30"),
}


def drought_windows(windows: Any = None) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Normalise drought windows to ``[(label, start, end), ...]``.

    Accepts a dict ``label -> (start, end)``, a list of ``(start, end)`` or
    ``(label, start, end)`` tuples, or ``None`` (read ``barge.config.DROUGHT_WINDOWS``,
    falling back to the contract defaults).
    """
    if windows is None:
        try:
            from barge.config import DROUGHT_WINDOWS as windows  # type: ignore
        except Exception:  # pragma: no cover - config being written concurrently
            windows = _DEFAULT_DROUGHTS
    out = []
    items: Iterable
    if isinstance(windows, Mapping):
        items = [(k, *_as_pair(v)) for k, v in windows.items()]
    else:
        items = []
        for w in windows:
            if isinstance(w, Mapping):
                items.append((w.get("name", w.get("label", "")), w["start"], w["end"]))
            elif len(w) == 3:
                items.append(tuple(w))
            else:
                s, e = w
                items.append((str(pd.Timestamp(s).year), s, e))
    for lab, s, e in items:
        out.append((str(lab), pd.Timestamp(s), pd.Timestamp(e)))
    return out


def _as_pair(v):
    if isinstance(v, Mapping):
        return v["start"], v["end"]
    return v[0], v[1]


def _save(fig, out) -> str:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return str(out)


def _header(fig, title: str, subtitle: str | None = None, footer: str | None = None):
    """Left-aligned takeaway title + subtitle on top, source note at bottom.

    Space is reserved in inches so it works for any figure height; call this
    *after* the axes are laid out (it adjusts ``subplots_adjust``)."""
    h = fig.get_figheight()
    top_in = 0.62 if subtitle else 0.42
    fig.text(0.012, 1 - 0.10 / h, title, ha="left", va="top", fontsize=13.5,
             fontweight="bold", color=PALETTE["ink"])
    if subtitle:
        fig.text(0.012, 1 - 0.38 / h, subtitle, ha="left", va="top", fontsize=9.8,
                 color=PALETTE["ink2"])
    bottom_in = 0.0
    if footer:
        fig.text(0.012, 0.06 / h, footer, ha="left", va="bottom", fontsize=7.3,
                 color=PALETTE["muted"], wrap=True)
        bottom_in = 0.40
    return top_in, bottom_in


def _layout(fig, top_in: float, bottom_in: float, **kw):
    h = fig.get_figheight()
    try:
        fig.tight_layout(rect=(0, bottom_in / h, 1, 1 - top_in / h), **kw)
    except Exception:  # tight_layout can fail with exotic axes; fall back
        fig.subplots_adjust(top=1 - (top_in + 0.15) / h, bottom=(bottom_in + 0.5) / h)


def _footer_text(panel: pd.DataFrame | None, cols: Iterable[str] | None = None, extra: str = "") -> str:
    """Source note; appends which of ``cols`` are synthetic / proxy series."""
    note = SOURCE_NOTE
    flagged = []
    if panel is not None:
        src = dict(getattr(panel, "attrs", {}).get("sources", {}) or {})
        for c in cols or []:
            s = str(src.get(c, ""))
            if s and not s.startswith("real"):
                kind = s.split(":")[0]
                flagged.append(f"{c} ({kind})")
    if flagged:
        note += "  Non-observed series: " + ", ".join(flagged) + "."
    if extra:
        note += "  " + extra
    return note


def _shade_droughts(ax, windows=None, label: bool = True, xlim=None, y_text: float = 0.985):
    wins = drought_windows(windows)
    lo, hi = (xlim if xlim is not None else (None, None))
    for lab, s, e in wins:
        if lo is not None and (e < lo or s > hi):
            continue
        ax.axvspan(s, e, color=PALETTE["drought"], alpha=0.16, lw=0, zorder=0)
        if label:
            ax.text(s + (e - s) / 2, y_text, lab, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.5, color=PALETTE["ink2"])


def _date_axis(ax, span_years: float):
    if span_years > 6:
        ax.xaxis.set_major_locator(mdates.YearLocator(2 if span_years < 16 else 3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    elif span_years > 1.5:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    else:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))


def _num(panel: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(panel[col], errors="coerce") if col in panel else pd.Series(np.nan, index=panel.index)


def _fmt_big(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    a = abs(x)
    if a >= 1e9:
        return f"{x / 1e9:.1f}B"
    if a >= 1e6:
        return f"{x / 1e6:.1f}M"
    if a >= 1e3:
        return f"{x / 1e3:.0f}k"
    if a == 0:
        return "0"
    return f"{x:.2f}" if a < 10 else f"{x:.0f}"


def _stage_threshold(default: float = -2.0, gauge: str = "st_louis") -> float:
    """Low-water threshold (ft) for a gauge: ``config.GAUGES[g]['low_ft']``,
    else ``network.STAGE_THRESHOLDS[g]``, else ``default``."""
    try:
        import barge.config as cfg  # type: ignore

        g = getattr(cfg, "GAUGES", {}).get(gauge, {})
        if isinstance(g, Mapping) and g.get("low_ft") is not None:
            return float(g["low_ft"])
    except Exception:
        pass
    try:
        import barge.network as net  # type: ignore

        return float(net.STAGE_THRESHOLDS[gauge])
    except Exception:
        pass
    return default


def _normal_offsets() -> tuple[float, float]:
    """(Memphis - St. Louis, Cairo - St. Louis) typical stage offsets in ft."""
    try:
        import barge.network as net  # type: ignore

        ns = net.NORMAL_STAGES
        return float(ns["memphis"] - ns["st_louis"]), float(ns["cairo"] - ns["st_louis"])
    except Exception:
        return 1.5, 7.5


# --------------------------------------------------------------------------- #
# 1. Rates vs stage                                                            #
# --------------------------------------------------------------------------- #
def plot_rates_vs_stage(panel: pd.DataFrame, out, rate_col: str = _RATE_COL,
                        stage_col: str = "stage_st_louis", windows=None) -> str:
    """St. Louis barge rate (top) and St. Louis stage (bottom), shared time axis.

    Two stacked panels rather than a dual axis so each measure keeps its own
    honest scale; the stage panel marks the low-water threshold and shades the
    water *below* it, which lines up visually with the rate spikes above."""
    rate = _num(panel, rate_col)
    stage = _num(panel, stage_col)
    idx = panel.index
    thr = _stage_threshold()
    both = pd.concat([rate, stage], axis=1).dropna()
    r = both.iloc[:, 0].corr(both.iloc[:, 1]) if len(both) > 10 else np.nan
    # Takeaway: compare median rate when stage is low vs normal.
    low = both[both.iloc[:, 1] < thr + 5] if len(both) else both
    hi = both[both.iloc[:, 1] >= thr + 5] if len(both) else both
    if len(low) >= 3 and len(hi) >= 3:
        mult = low.iloc[:, 0].median() / max(hi.iloc[:, 0].median(), 1e-9)
        title = (f"St. Louis barge rates run {mult:.1f}x higher when the river is "
                 f"within 5 ft of low water")
    else:
        title = "St. Louis barge rates spike when the Mississippi drops"
    sub = (f"Weekly downbound grain rate vs. St. Louis gauge, {idx.min():%Y}-{idx.max():%Y}. "
           f"Shaded: drought test windows. Rate-stage correlation r = {r:.2f}.")

    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.6), sharex=True,
                                       gridspec_kw={"height_ratios": [1.35, 1]})
        ax1.plot(idx, rate, color=SERIES[0], lw=1.3)
        ax1.set_ylabel("Rate (% of 1976 tariff)")
        ax1.set_ylim(bottom=0)
        if rate.notna().any():
            tmax = rate.idxmax()
            ax1.annotate(f"peak {rate.max():.0f}%\n{tmax:%b %Y}", xy=(tmax, rate.max()),
                         xytext=(-46, -26), textcoords="offset points", fontsize=8,
                         color=PALETTE["ink2"], va="top", ha="right",
                         arrowprops=dict(arrowstyle="-", color=PALETTE["muted"], lw=0.7))
        ax1.text(0.003, 0.97, "St. Louis grain barge rate", transform=ax1.transAxes, bbox=dict(boxstyle="round,pad=0.2", fc=PALETTE["surface"], ec="none", alpha=0.85),
                 fontsize=9.5, fontweight="bold", color=PALETTE["ink"], va="top")

        ax2.plot(idx, stage, color=SERIES[2], lw=1.2)
        ax2.axhline(thr, color=PALETTE["critical"], lw=0.9, ls=(0, (4, 3)))
        ax2.fill_between(idx, stage, thr, where=(stage < thr).fillna(False).to_numpy(),
                         color=PALETTE["critical"], alpha=0.25, lw=0, interpolate=True)
        ax2.text(0.995, thr, f"low-water threshold {thr:g} ft", va="bottom", ha="right",
                 transform=ax2.get_yaxis_transform(), fontsize=8, color=PALETTE["critical"],
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=5)
        ax2.set_ylabel("Stage (ft, St. Louis gauge)")
        ax2.text(0.003, 0.97, "St. Louis river stage (weekly mean)", transform=ax2.transAxes, bbox=dict(boxstyle="round,pad=0.2", fc=PALETTE["surface"], ec="none", alpha=0.85),
                 fontsize=9.5, fontweight="bold", color=PALETTE["ink"], va="top")
        for ax in (ax1, ax2):
            _shade_droughts(ax, windows, label=ax is ax1, xlim=(idx.min(), idx.max()))
        span = (idx.max() - idx.min()).days / 365.25 if len(idx) else 1
        _date_axis(ax2, span)
        ax2.set_xlim(idx.min(), idx.max())
        t, b = _header(fig, title, sub, _footer_text(panel, [rate_col, stage_col]))
        _layout(fig, t, b, h_pad=0.8)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# 2. Stage-rate scatter (threshold + interaction)                              #
# --------------------------------------------------------------------------- #
def plot_stage_rate_scatter(panel: pd.DataFrame, out, rate_col: str = _RATE_COL,
                            stage_col: str = "fcst_min_stage_st_louis",
                            color_col: str = "export_inspections") -> str:
    """Rate vs forecast-minimum stage, coloured by export inspections.

    Overlays binned medians for the high- and low-export terciles so the
    interaction (low water hurts more when export demand is high) is readable
    without decoding the colour scale."""
    if stage_col not in panel and "stage_st_louis" in panel:
        stage_col = "stage_st_louis"
    df = pd.DataFrame({"x": _num(panel, stage_col), "y": _num(panel, rate_col),
                       "c": _num(panel, color_col)}).dropna(subset=["x", "y"])
    thr = _stage_threshold()
    has_c = df["c"].notna().sum() > 10
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10, 6.4))
        if has_c:
            cmap = mcolors.LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
            d = df.dropna(subset=["c"]).sort_values("c")
            sc = ax.scatter(d["x"], d["y"], c=d["c"], cmap=cmap, s=16, alpha=0.85,
                            edgecolors=PALETTE["surface"], linewidths=0.4, zorder=2)
            cb = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.035)
            src = str(dict(getattr(panel, "attrs", {}).get("sources", {}) or {}).get(color_col, ""))
            unit = ("metric tons/week" if "metric ton" in src else
                    "bushels/week" if "bushel" in src else "weekly total")
            cb.set_label(f"{color_col.replace('_', ' ')} ({unit})")
            cb.outline.set_visible(False)
            cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _fmt_big(v)))
        else:
            ax.scatter(df["x"], df["y"], s=16, color=SERIES[0], alpha=0.6, zorder=2)

        gap_txt = ""
        if has_c and len(df) > 60:
            q1, q2 = df["c"].quantile([1 / 3, 2 / 3])
            lo_x, hi_x = np.floor(df["x"].min()), np.ceil(df["x"].max())
            w = max(1.0, round((hi_x - lo_x) / 18))
            bins = np.arange(lo_x, hi_x + w, w)
            meds = {}
            for lab, mask, col in (("High exports (top third)", df["c"] >= q2, PALETTE["critical"]),
                                   ("Low exports (bottom third)", df["c"] <= q1, PALETTE["ink2"])):
                sub = df[mask]
                g = sub.groupby(pd.cut(sub["x"], bins, include_lowest=True), observed=True)["y"]
                m = g.median().where(g.count() >= 10)  # drop sparse bins (<10 weeks)
                xs = [iv.mid for iv in m.index]
                ax.plot(xs, m.values, color=col, lw=2.2, marker="o", ms=5,
                        markeredgecolor="white", markeredgewidth=1, zorder=4, label=lab)
                meds[lab] = pd.Series(m.values, index=xs).dropna()
            hi_m, lo_m = meds.get("High exports (top third)"), meds.get("Low exports (bottom third)")
            if hi_m is not None and lo_m is not None and len(hi_m) and len(lo_m):
                hi_low = hi_m[hi_m.index < thr + 5].median()
                lo_low = lo_m[lo_m.index < thr + 5].median()
                if np.isfinite(hi_low) and np.isfinite(lo_low):
                    gap_txt = f"{hi_low - lo_low:+.0f} pts"
            ax.legend(loc="upper right", title="Binned median rate", title_fontsize=9)

        ax.axvline(thr, color=PALETTE["critical"], lw=0.9, ls=(0, (4, 3)), zorder=3)
        ax.text(thr, 0.98, f" low-water threshold {thr:g} ft", transform=ax.get_xaxis_transform(),
                fontsize=8, color=PALETTE["critical"], va="top")
        ax.set_xlabel(f"Forecast minimum stage, next 14 days (ft, St. Louis)"
                      if stage_col.startswith("fcst") else "Stage (ft, St. Louis)")
        ax.set_ylabel("Rate (% of 1976 tariff)")
        if gap_txt:
            title = (f"Low water lifts rates nonlinearly - and by {gap_txt} more when exports are "
                     f"strong")
        else:
            title = "Rates bend upward as the forecast stage approaches low water"
        sub = ("Each dot is one week. Lines: median rate in stage bins (>=10 weeks per bin) for high- vs "
               "low-export weeks (stage x exports interaction).")
        t, b = _header(fig, title, sub, _footer_text(panel, [rate_col, stage_col, color_col]))
        _layout(fig, t, b)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# 3. Capacity curve from the network model                                     #
# --------------------------------------------------------------------------- #
def _synthetic_row(stl_stage: float, base: Mapping | None = None, supply_mult: float = 1.0) -> pd.Series:
    """A plausible panel row with St. Louis forecast stage set to ``stl_stage``.

    Memphis / Cairo move with St. Louis at their normal-stage offsets
    (``barge.network.NORMAL_STAGES``); restriction is on below the
    low-water threshold.  This is a visualisation sweep, not data."""
    thr = _stage_threshold()
    dm, dc = _normal_offsets()
    row = {
        "stage_st_louis": stl_stage, "stage_memphis": stl_stage + dm, "stage_cairo": stl_stage + dc,
        "fcst_min_stage_st_louis": stl_stage, "fcst_min_stage_memphis": stl_stage + dm,
        "fcst_min_stage_cairo": stl_stage + dc,
        "stage_chg_7d_st_louis": 0.0, "stage_chg_7d_memphis": 0.0, "stage_chg_7d_cairo": 0.0,
        "restriction": float(stl_stage < thr), "ice_closure": 0.0, "diesel": 3.75,
        "export_inspections": 1.6e6, "barge_grain_tons": 7.5e5, "empty_barge_proxy": 0.0,
        "rate_st_louis": 400.0, "rate_twin_cities": 500.0, "rate_mid_miss": 450.0,
        "rate_illinois": 450.0, "rate_cincinnati": 420.0, "rate_lower_ohio": 400.0,
        "rate_cairo_memphis": 330.0,
    }
    if base is not None:
        b = dict(base)
        for k, v in b.items():
            if not str(k).startswith(("stage", "fcst_min_stage", "restriction")):
                row[k] = v
    for k in ("export_inspections", "barge_grain_tons"):
        if row.get(k) is not None and np.isfinite(row[k]):
            row[k] = row[k] * supply_mult
    return pd.Series(row, name=pd.Timestamp("2024-10-04"))


def _get_feature_fn(feature_fn):
    if feature_fn is not None:
        return feature_fn
    from barge.network import network_features  # type: ignore

    return network_features


def plot_capacity_curve(out, feature_fn: Callable | None = None, base_row: Mapping | None = None,
                        stages: Iterable[float] | None = None, supply_mults=(1.0, 1.4)) -> str:
    """Capacity lost and shadow price vs St. Louis forecast stage.

    Sweeps synthetic rows through ``barge.network.network_features`` (or an
    injected ``feature_fn``) at normal and elevated supply, drawing two stacked
    panels that share the stage axis."""
    fn = _get_feature_fn(feature_fn)
    stages = np.asarray(list(stages) if stages is not None else np.arange(-10, 20.25, 0.25), float)
    thr = _stage_threshold()
    curves = {}
    for m in supply_mults:
        recs = []
        for s in stages:
            try:
                f = fn(_synthetic_row(s, base_row, m))
            except Exception as exc:  # keep sweeping; record a gap
                f = {"_err": repr(exc)}
            recs.append({"stage": s, "cap": f.get("capacity_reduction", np.nan),
                         "sp": f.get("shadow_price", np.nan), "un": f.get("unshipped_tons", np.nan)})
        curves[m] = pd.DataFrame(recs).set_index("stage")
    base = curves[supply_mults[0]]
    # Takeaway: highest stage (scanning from high water down) at which capacity loss starts.
    knee = base.index[(base["cap"] > 0.01).to_numpy()]
    knee_s = float(knee.max()) if len(knee) else None

    labels = {m: ("Normal supply" if m == 1.0 else f"Supply x{m:g} (export surge)") for m in supply_mults}
    cols = {m: SERIES[i] for i, m in enumerate(supply_mults)}
    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
        same_cap = all(np.allclose(df["cap"].fillna(-1), base["cap"].fillna(-1), atol=1e-3) for df in curves.values())
        for m, df in curves.items():
            if not same_cap or m == supply_mults[0]:
                ax1.plot(df.index, 100 * df["cap"], color=PALETTE["ink"] if same_cap else cols[m], lw=2,
                         label=None if same_cap else labels[m])
            ax2.plot(df.index, df["sp"], color=cols[m], lw=2, label=labels[m])
        for ax in (ax1, ax2):
            ax.axvline(thr, color=PALETTE["critical"], lw=0.9, ls=(0, (4, 3)))
            ax.axvspan(stages.min(), thr, color=PALETTE["critical"], alpha=0.06, lw=0)
        ax1.text(thr, 0.97, f" low-water threshold {thr:g} ft", transform=ax1.get_xaxis_transform(),
                 fontsize=8, color=PALETTE["critical"], va="top")
        ax1.set_ylabel("Capacity lost (% of normal max-flow)")
        ax1.set_ylim(bottom=0)
        ax2.set_ylabel("Shadow price ($/ton)")
        ax2.set_xlabel("St. Louis forecast minimum stage, next 14 days (ft)")
        ax2.legend(loc="center left")
        ax1.text(0.003, 0.03, "Network capacity lost" + (" (same at any supply level)" if same_cap else ""),
                 transform=ax1.transAxes, fontsize=9.5,
                 fontweight="bold", color=PALETTE["ink"])
        ax2.text(0.003, 0.9, "Marginal cost of the binding constraint", transform=ax2.transAxes,
                 fontsize=9.5, fontweight="bold", color=PALETTE["ink"])
        ax2.invert_xaxis()  # read left->right as "river falling"
        ax2.annotate("river falling ->", xy=(0.99, -0.22), xycoords="axes fraction",
                     ha="right", fontsize=8, color=PALETTE["muted"])
        if knee_s is not None:
            title = f"Network capacity starts to fall once the St. Louis forecast drops below {knee_s:+.1f} ft"
        else:
            title = "Network capacity and shadow price vs. St. Louis forecast stage"
        sub = ("Min-cost-flow model on a synthetic sweep of forecast stage (other gauges move with St. Louis; "
               "restriction on below threshold).\nShadow price is capped by the $75/t unshipped penalty, so "
               "its dip at extreme low water is a model artefact, not easing congestion.")
        t, b = _header(fig, title, sub, "Model output from barge.network on synthetic rows - not observed data.")
        _layout(fig, t + 0.25, b)  # two-line subtitle
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# 4. Network diagrams                                                          #
# --------------------------------------------------------------------------- #
# Rough river centerlines (lon, lat) drawn as map context when node positions
# look like real lon/lat.
_RIVER_BG = "#e6e4dc"
_RIVERS = {
    "Upper Mississippi": [(-93.27, 44.98), (-92.0, 44.4), (-91.2, 43.3), (-90.6, 42.5), (-90.6, 41.5),
                          (-91.0, 40.6), (-91.4, 39.9), (-90.5, 38.9), (-90.2, 38.63)],
    "Middle/Lower Mississippi": [(-90.2, 38.63), (-89.6, 37.7), (-89.18, 37.0), (-89.5, 36.4),
                                 (-90.05, 35.15), (-90.9, 33.8), (-91.1, 32.3), (-91.4, 31.0),
                                 (-91.19, 30.45), (-90.07, 29.95), (-89.6, 29.5)],
    "Illinois": [(-87.63, 41.88), (-88.6, 41.3), (-89.59, 40.69), (-90.2, 39.9), (-90.43, 38.97)],
    "Ohio": [(-80.0, 40.44), (-81.6, 39.3), (-82.6, 38.6), (-84.5, 39.1), (-85.76, 38.25),
             (-87.0, 37.9), (-88.2, 37.4), (-89.18, 37.0)],
}


def _edge_attr(d: Mapping, *names, default=np.nan):
    for n in names:
        if n in d and d[n] is not None:
            try:
                return float(d[n])
            except (TypeError, ValueError):
                continue
    return default


def _is_unshipped_edge(u, v, d) -> bool:
    return (d.get("kind") == "unshipped" or not np.isfinite(_edge_attr(d, "capacity", default=0.0))
            or any("unship" in str(x).lower() or "slack" in str(x).lower() for x in (u, v)))


def _short_label(G, n) -> str:
    lab = str(G.nodes[n].get("label", n))
    for sep in (" (", " - ", ","):
        lab = lab.split(sep)[0]
    return lab.replace("_", " ").strip()


def _is_binding(d, cap, util) -> bool:
    if bool(d.get("binding", False)):
        return True
    if not (np.isfinite(cap) and cap > 0):
        return False
    dual = _edge_attr(d, "dual", default=0.0)
    return util >= 0.985 or (np.isfinite(dual) and abs(dual) > 1e-6 and util >= 0.95)


def _graph_unshipped(G) -> float | None:
    for k in ("unshipped_tons", "unshipped", "net_unshipped_tons"):
        if k in G.graph:
            try:
                return float(G.graph[k])
            except (TypeError, ValueError):
                pass
    tot = 0.0
    found = False
    for u, v, d in G.edges(data=True):
        if _is_unshipped_edge(u, v, d):
            tot += _edge_attr(d, "flow", default=0.0)
            found = True
    return tot if found else None


def _draw_network(ax, G, unshipped: float | None = None, cmap=None, norm=None, wmax=None,
                  show_rivers: bool = True, label_nodes: bool = True):
    cmap = cmap or mcolors.LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP[1:])
    norm = norm or mcolors.Normalize(0, 1)
    pos = {n: tuple(d["pos"]) for n, d in G.nodes(data=True) if d.get("pos") is not None}
    caps = [_edge_attr(d, "capacity") for _, _, d in G.edges(data=True)]
    fin = [c for c in caps if np.isfinite(c) and c > 0]
    wmax = wmax or (max(fin) if fin else 1.0)
    xs = [p[0] for p in pos.values()] or [0]
    ys = [p[1] for p in pos.values()] or [0]
    geo = (-100 <= min(xs) and max(xs) <= -75 and 25 <= min(ys) and max(ys) <= 50)
    if show_rivers and geo:
        for pts in _RIVERS.values():
            a = np.array(pts)
            ax.plot(a[:, 0], a[:, 1], color=_RIVER_BG, lw=6, solid_capstyle="round", zorder=0)
    n_bind = 0
    unship_at: dict = {}
    for u, v, d in G.edges(data=True):
        if _is_unshipped_edge(u, v, d):
            f = _edge_attr(d, "flow", default=0.0)
            if np.isfinite(f) and f > 0:
                unship_at[u] = unship_at.get(u, 0.0) + f
            continue
        if u not in pos or v not in pos or u == v:
            continue
        cap = _edge_attr(d, "capacity")
        flow = _edge_attr(d, "flow", default=0.0)
        util = _edge_attr(d, "utilization")
        if not np.isfinite(util):
            util = flow / cap if np.isfinite(cap) and cap > 0 else 0.0
        rad = 0.12 if G.has_edge(v, u) else 0.06
        if bool(d.get("closed", False)) or (np.isfinite(cap) and cap <= 1e-9):
            ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
                                         lw=1.6, color=PALETTE["muted"], ls=(0, (3, 2)), zorder=2,
                                         shrinkA=6, shrinkB=6))
            continue
        width = 1.0 + 7.0 * (min(cap, wmax) / wmax if np.isfinite(cap) and cap > 0 else 0.15)
        binding = _is_binding(d, cap, util)
        n_bind += binding
        color = cmap(norm(min(max(util, 0), 1)))
        if binding:
            ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
                                         lw=width + 4, color=PALETTE["critical"], alpha=0.9, zorder=2,
                                         shrinkA=6, shrinkB=6))
        ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-|>,head_length=4,head_width=2.5",
                                     connectionstyle=f"arc3,rad={rad}", lw=width, color=color,
                                     zorder=3, shrinkA=6, shrinkB=6, mutation_scale=1.6))
    for n, f in unship_at.items():
        if n in pos and f >= 500:
            ax.annotate(f"{_fmt_big(f)} t stranded", pos[n], xytext=(6, -11), textcoords="offset points",
                        fontsize=7.5, color=PALETTE["critical"], fontweight="bold", zorder=7)
    for n, p in pos.items():
        kind = str(G.nodes[n].get("kind", G.nodes[n].get("type", "")))
        is_end = kind in ("source", "sink", "export", "port", "gulf") or str(n).lower() in (
            "source", "sink", "gulf", "nola", "new orleans")
        ax.scatter([p[0]], [p[1]], s=70 if is_end else 46, color=PALETTE["ink"] if is_end else "white",
                   edgecolors=PALETTE["ink"], linewidths=1.2, zorder=5)
        if label_nodes:
            ax.annotate(_short_label(G, n), p, xytext=(6, 4),
                        textcoords="offset points", fontsize=7.5, color=PALETTE["ink2"], zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    ax.set_aspect("equal" if geo else "auto", adjustable="box")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    pad = 0.6
    ax.set_xlim(min(xs) - pad * 2, max(xs) + pad * 4.5)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    if unshipped is None:
        unshipped = _graph_unshipped(G)
    txt = f"Binding edges: {n_bind}"
    if unshipped is not None and np.isfinite(unshipped):
        txt += f"\nUnshipped: {_fmt_big(unshipped)} tons"
    ax.text(0.02, 0.02, txt, transform=ax.transAxes, fontsize=9, color=PALETTE["ink"], va="bottom",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=PALETTE["grid"]))
    return cmap, norm, n_bind


def _net_legend(fig, axes, cmap, norm, wmax):
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.01)
    cb.set_label("Edge utilization (flow / capacity)")
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    cb.outline.set_visible(False)
    handles = [Line2D([], [], color=PALETTE["critical"], lw=5, label="Binding (>=98.5% used)"),
               Line2D([], [], color=BLUE_RAMP[3], lw=1.5, label=f"Thin = low capacity"),
               Line2D([], [], color=BLUE_RAMP[3], lw=7, label=f"Thick = {_fmt_big(wmax)} tons")]
    return handles


def plot_network(graph, out, title: str = "Barge network flow", unshipped: float | None = None,
                 subtitle: str | None = None) -> str:
    """Map-like network diagram: width = capacity, colour = utilization,
    red halo = binding edge, unshipped volume annotated."""
    caps = [_edge_attr(d, "capacity") for _, _, d in graph.edges(data=True)]
    fin = [c for c in caps if np.isfinite(c) and c > 0]
    wmax = max(fin) if fin else 1.0
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(8.0, 9.6))
        # Map and colourbar in separate grid cells so the colourbar never covers labels.
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.035], wspace=0.04)
        ax, cax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        cmap, norm, nb = _draw_network(ax, graph, unshipped, wmax=wmax)
        ax.set_anchor("C")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label("Edge utilization (flow / capacity)")
        cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        cb.outline.set_visible(False)
        handles = [Line2D([], [], color=PALETTE["critical"], lw=5, label="Binding (>=98.5% used)"),
                   Line2D([], [], color=PALETTE["muted"], lw=1.5, ls=(0, (3, 2)), label="Closed"),
                   Line2D([], [], color=BLUE_RAMP[3], lw=1.5, label="Thin = low capacity"),
                   Line2D([], [], color=BLUE_RAMP[3], lw=7, label=f"Thick = {_fmt_big(wmax)} t/wk")]
        ax.legend(handles=handles, loc="upper right", fontsize=8)
        t, b = _header(fig, title, subtitle or "Min-cost flow solution: edge width = capacity, colour = "
                       "utilization.", "Model output from barge.network.build_graph.")
        h = fig.get_figheight()
        fig.subplots_adjust(top=1 - (t + 0.1) / h, bottom=(b + 0.1) / h, left=0.02, right=0.9)
    return _save(fig, out)


def plot_network_comparison(normal_row, drought_row, out, graph_builder: Callable | None = None,
                            feature_fn: Callable | None = None,
                            labels=("Normal water", "Drought / low water")) -> str:
    """Side-by-side network diagrams for a normal and a drought row.

    ``normal_row`` / ``drought_row`` may be panel rows (pd.Series) or prebuilt
    ``networkx.DiGraph`` objects.  Both panels share one width scale and one
    utilization colour scale."""
    graphs, feats = [], []
    for row in (normal_row, drought_row):
        if hasattr(row, "edges") and hasattr(row, "nodes"):
            graphs.append(row)
            feats.append({k: row.graph[k] for k in ("capacity_reduction", "shadow_price", "unshipped_tons",
                                                     "min_cost_shock") if k in row.graph})
            continue
        if graph_builder is None:
            from barge.network import build_graph as graph_builder  # type: ignore
        G = graph_builder(row)
        graphs.append(G)
        try:
            feats.append(dict(_get_feature_fn(feature_fn)(row)))
        except Exception:
            feats.append({k: G.graph[k] for k in ("capacity_reduction", "shadow_price", "unshipped_tons")
                          if k in G.graph})
    caps = [_edge_attr(d, "capacity") for G in graphs for u, v, d in G.edges(data=True)
            if not _is_unshipped_edge(u, v, d)]
    fin = [c for c in caps if np.isfinite(c) and c > 0]
    wmax = max(fin) if fin else 1.0
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(14, 8.4))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.035], wspace=0.06)
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
        cax = fig.add_subplot(gs[0, 2])
        nbs, uns = [], []
        for ax, G, f, lab, row in zip(axes, graphs, feats, labels, (normal_row, drought_row)):
            un = f.get("unshipped_tons")
            cmap, norm, nb = _draw_network(ax, G, un, wmax=wmax)
            nbs.append(nb)
            uns.append(un if un is not None else _graph_unshipped(G))
            when = ""
            if isinstance(row, pd.Series) and isinstance(row.name, pd.Timestamp):
                when = f" - week of {row.name:%d %b %Y}"
            ax.set_title(lab + when, loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"], pad=20)
            bits = []
            if isinstance(row, pd.Series):
                for c, nm in (("fcst_min_stage_st_louis", "STL 14-day fcst min"), ("stage_st_louis", "STL stage")):
                    if c in row and pd.notna(row[c]):
                        bits.append(f"{nm} {float(row[c]):.1f} ft")
                        break
            if f.get("capacity_reduction") is not None:
                bits.append(f"capacity lost {f['capacity_reduction']:.0%}")
            if f.get("shadow_price") is not None and np.isfinite(f["shadow_price"]):
                bits.append(f"shadow price ${f['shadow_price']:.2f}/t")
            if bits:
                ax.text(0.0, 1.01, "  |  ".join(bits), transform=ax.transAxes, fontsize=8.5,
                        color=PALETTE["ink2"], va="bottom")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label("Edge utilization (flow / capacity)")
        cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        cb.outline.set_visible(False)
        handles = [Line2D([], [], color=PALETTE["critical"], lw=5, label="Binding edge (at capacity)"),
                   Line2D([], [], color=PALETTE["muted"], lw=1.5, ls=(0, (3, 2)), label="Closed (no loaded barges)"),
                   Line2D([], [], color=BLUE_RAMP[4], lw=1.5, label="Low capacity"),
                   Line2D([], [], color=BLUE_RAMP[4], lw=8, label=f"Capacity {_fmt_big(wmax)} t/wk"),
                   Line2D([], [], color="none", marker="$x$", markersize=0,
                          label="Red text: tons stranded at origin")]
        fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.045), fontsize=8.5)
        cl = [f.get("capacity_reduction") for f in feats]
        un1 = uns[1]
        if all(c is not None for c in cl) and un1 is not None and np.isfinite(un1) and un1 > 0:
            title = (f"Low water removes {cl[1] - cl[0]:.0%} of network capacity and strands "
                     f"{_fmt_big(un1)} tons of grain")
        elif all(c is not None for c in cl):
            title = f"Low water cuts network capacity by {cl[1] - cl[0]:.0%} and binds {nbs[1]} river segment(s)"
        else:
            title = f"Low water turns {nbs[1]} river segment(s) into binding bottlenecks"
        _header(fig, title, "Min-cost flow of grain to the Gulf. Edge width = capacity (shared scale), "
                "colour = utilization, red halo = binding.", "Model output from barge.network on panel rows; "
                "uses forecast stages only.")
        h = fig.get_figheight()
        fig.subplots_adjust(top=1 - 1.35 / h, bottom=0.95 / h, left=0.01, right=0.95)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# 5. Forecasts per drought fold                                               #
# --------------------------------------------------------------------------- #
def _as_pred_df(df) -> pd.DataFrame:
    d = pd.DataFrame(df).copy()
    if "fold" not in d:
        d["fold"] = "all"
    if not isinstance(d.index, pd.DatetimeIndex):
        for c in ("week", "date", "t"):
            if c in d:
                d = d.set_index(pd.to_datetime(d[c]))
                break
    return d


def plot_forecasts(preds_by_model: Mapping[str, pd.DataFrame], out, rates: pd.Series | None = None,
                   horizon: int = 1, models: list[str] | None = None, max_models: int = 4) -> str:
    """Actual vs predicted log-rate change per drought fold (small multiples).

    ``preds_by_model``: name -> DataFrame[pred, actual, fold] indexed by forecast
    origin week t.  If ``rates`` (level series of the target, indexed by week)
    is given, a second row shows the implied rate level at t+h:
    ``rate_t * exp(pred)`` vs ``rate_t * exp(actual)``."""
    preds = {k: _as_pred_df(v) for k, v in preds_by_model.items() if v is not None and len(v)}
    names = models or [n for n in preds if _base_model_name(n) != "RandomWalk"] or list(preds)
    # Keep it legible: at most `max_models` series, ranked by MSE.
    if len(names) > max_models:
        mse = {n: float(np.nanmean((preds[n]["pred"] - preds[n]["actual"]) ** 2)) for n in names}
        names = sorted(names, key=mse.get)[:max_models]
    # Stable legend / draw order across figures.
    names = sorted(names, key=lambda n: (MODEL_ORDER.index(_base_model_name(n))
                                         if _base_model_name(n) in MODEL_ORDER else 99, n))
    ref = preds[names[0]]
    folds = [f for f in pd.unique(ref["fold"])]
    show_level = rates is not None
    nrow = 2 if show_level else 1
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(nrow, len(folds), figsize=(3.9 * len(folds) + 1.2, 3.5 * nrow + 0.9),
                                 squeeze=False, sharey="row", sharex="col")
        for j, f in enumerate(folds):
            ax = axes[0, j]
            act = ref[ref["fold"] == f]["actual"].sort_index()
            ax.axhline(0, color=PALETTE["axis"], lw=0.9)
            ax.plot(act.index, act.values, color=PALETTE["ink"], lw=2.2, label="Actual", zorder=4)
            for n in names:
                p = preds[n][preds[n]["fold"] == f]["pred"].sort_index()
                ax.plot(p.index, p.values, color=model_color(n), lw=1.5, label=n, zorder=3)
            ax.set_title(f"Fold {f}", loc="left", fontweight="bold", color=PALETTE["ink"])
            if j == 0:
                ax.set_ylabel(f"{horizon}-wk change in log rate")
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1 if len(act) < 30 else 2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n'%y"))
            if show_level:
                axl = axes[1, j]
                r = pd.to_numeric(rates, errors="coerce").reindex(act.index)
                tgt = act.index + pd.Timedelta(weeks=horizon)
                axl.plot(tgt, (r * np.exp(act)).values, color=PALETTE["ink"], lw=2.2, label="Actual")
                for n in names:
                    p = preds[n][preds[n]["fold"] == f]["pred"].reindex(act.index)
                    axl.plot(tgt, (r * np.exp(p)).values, color=model_color(n), lw=1.5, label=n)
                if j == 0:
                    axl.set_ylabel("Implied rate, dated t+h\n(% of 1976 tariff)")
                axl.xaxis.set_major_locator(mdates.MonthLocator(interval=1 if len(act) < 30 else 2))
                axl.xaxis.set_major_formatter(mdates.DateFormatter("%b\n'%y"))
        handles, labs = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labs, loc="lower center", ncol=len(labs), bbox_to_anchor=(0.5, 0.035),
                   fontsize=9)
        # Takeaway: best model by MSE across folds and its directional accuracy.
        sc = {}
        for n in names:
            d = preds[n].dropna(subset=["pred", "actual"])
            sc[n] = (float(np.mean((d["pred"] - d["actual"]) ** 2)), float(np.mean(np.sign(d["pred"]) == np.sign(d["actual"]))))
        best = min(sc, key=lambda k: sc[k][0])
        title = f"{best} tracks drought-period rate swings best ({sc[best][1]:.0%} of directions right)"
        sub = (f"Leave-one-drought-out, horizon {horizon} week{'s' if horizon > 1 else ''}. Each panel is "
               "trained without that drought. Top row dated at origin t" +
               (f"; bottom row: implied rate level, dated t+{horizon} (shared x-axis)." if show_level else "."))
        t, b = _header(fig, title, sub, None)
        _layout(fig, t, b + 0.55)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# 6. Skill bars                                                                #
# --------------------------------------------------------------------------- #
def normalize_results(results) -> pd.DataFrame:
    """Coerce ``backtest.run_all`` output into a tidy frame with columns
    model, horizon, scheme, network ('with network'/'without network'),
    skill_vs_rw (+ any other metric columns present)."""
    if isinstance(results, pd.DataFrame):
        df = results.copy()
    elif isinstance(results, Mapping):
        for k in ("results", "table", "scores", "df", "tidy"):
            if k in results and isinstance(results[k], pd.DataFrame):
                return normalize_results(results[k])
        rows = []
        for k, v in results.items():
            if not isinstance(v, Mapping):
                continue
            rec = dict(v)
            if isinstance(k, tuple):
                keys = ["model", "horizon", "scheme", "network"][: len(k)]
                rec.update(dict(zip(keys, k)))
            else:
                rec.setdefault("model", k)
            rows.append(rec)
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(results)
    if df.empty:
        return df
    if not any(c in df.columns for c in ("model", "model_name", "name")) and df.index.nlevels > 1:
        df = df.reset_index()
    ren = {}
    for c in df.columns:
        lc = str(c).lower()
        if lc in ("model_name", "name") and "model" not in df:
            ren[c] = "model"
        elif lc in ("h", "horizon_weeks") and "horizon" not in df:
            ren[c] = "horizon"
        elif lc in ("cv", "validation", "split", "scheme_name") and "scheme" not in df:
            ren[c] = "scheme"
        elif lc in ("with_network", "net", "use_network", "network_features", "with_net", "variant") and "network" not in df:
            ren[c] = "network"
        elif lc in ("skill", "skill_rw") and "skill_vs_rw" not in df:
            ren[c] = "skill_vs_rw"
    df = df.rename(columns=ren)
    if "model" not in df:
        df["model"] = df.index.astype(str)
    df["model"] = df["model"].astype(str)
    if "network" not in df:
        # infer from model name suffix
        df["network"] = df["model"].str.contains(r"(?:\+|_|\b)net(?:work)?\b", case=False, regex=True) & \
            ~df["model"].str.contains("no_?net|without", case=False, regex=True)
    df["network"] = df["network"].map(_net_label)
    df["model"] = df["model"].map(_base_model_name)
    if "horizon" not in df:
        df["horizon"] = 1
    if "scheme" not in df:
        df["scheme"] = "walk_forward"
    df["scheme"] = df["scheme"].astype(str)
    # backtest.run_all also emits one row per drought fold; summaries use the pooled 'all' row
    if "fold" in df and (df["fold"].astype(str) == "all").any():
        df = df[df["fold"].astype(str) == "all"].copy()
    return df


def _net_label(v) -> str:
    if isinstance(v, str):
        s = v.lower()
        if any(t in s for t in ("without", "no", "false", "base", "off", "excl")):
            return "without network"
        return "with network"
    return "with network" if bool(v) else "without network"


def _scheme_title(s: str) -> str:
    s2 = s.lower()
    if "drought" in s2 or "lodo" in s2:
        return "Leave-one-drought-out"
    if "walk" in s2 or "wf" == s2:
        return "Walk-forward"
    return s.replace("_", " ").title()


def _network_sensitive(df: pd.DataFrame) -> set:
    """Models whose forecasts can depend on net_* columns."""
    try:
        from barge.models import NETWORK_SENSITIVE  # type: ignore
        return set(NETWORK_SENSITIVE)
    except Exception:
        piv = df.pivot_table(index=["model", "horizon", "scheme"], columns="network", values="skill_vs_rw")
        if {"with network", "without network"} <= set(piv.columns):
            d = (piv["with network"] - piv["without network"]).abs()
            return set(d[d > 1e-12].index.get_level_values(0))
        return set(df["model"])


def plot_skill(results_df, out, clip: float = -0.4) -> str:
    """Grouped bars of skill vs random walk by model, with vs without network
    features, one panel per (horizon, scheme). Models that cannot use net_*
    columns get a single grey bar. Bars below ``clip`` are truncated and
    labelled with their true value."""
    df = normalize_results(results_df)
    df = df[df["model"] != "RandomWalk"].dropna(subset=["skill_vs_rw"])
    panels = sorted({(int(h), s) for h, s in zip(df["horizon"], df["scheme"])},
                    key=lambda x: (x[1], x[0]))
    order = sorted(df["model"].unique(), key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, m))
    # Sort models by mean skill (best on top of the reading order = left).
    order = list(df.groupby("model")["skill_vs_rw"].mean().reindex(order).sort_values(ascending=False).index)
    nets = [n for n in ("with network", "without network") if n in set(df["network"])]
    sens = _network_sensitive(df)
    ncol = min(len(panels), 2)
    nrow = math.ceil(len(panels) / ncol)
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol + 0.4, 0.55 * len(order) * 0 + 3.6 * nrow + 1.2),
                                 squeeze=False, sharey=True)
        x = np.arange(len(order))
        bw = 0.8 / max(len(nets), 1)
        ymin_all = 0.0
        for k, (h, s) in enumerate(panels):
            ax = axes[k // ncol, k % ncol]
            sub = df[(df["horizon"] == h) & (df["scheme"] == s)]
            per = {n: sub[sub["network"] == n].groupby("model")["skill_vs_rw"].mean().reindex(order) for n in nets}
            for xi0, m in zip(x, order):
                if m in sens and len(nets) == 2:
                    bars = [(xi0 + (i - 0.5) * bw, per[n].get(m, np.nan), NETWORK_COLORS[n], bw) for i, n in enumerate(nets)]
                else:  # cannot use net_*: one grey bar
                    v = next((per[n].get(m) for n in ("without network", "with network")
                              if n in per and np.isfinite(per[n].get(m, np.nan))), np.nan)
                    bars = [(xi0, v, PALETTE["muted"], bw * 1.4)]
                for xi, v, col, w in bars:
                    if not np.isfinite(v):
                        continue
                    sv = max(v, clip)
                    ax.bar([xi], [sv], width=w * 0.92, color=col, edgecolor="white", linewidth=1.0, zorder=3)
                    if v <= clip:  # axis break mark on truncated bars
                        for dy in (0.06, 0.09):
                            ax.plot([xi - w * 0.5, xi + w * 0.5], [clip * (1 - dy) - 0.01, clip * (1 - dy) + 0.01],
                                    color="white", lw=2.2, zorder=5)
                    ymin_all = min(ymin_all, sv)
                # one label per model: with-network value (+ change vs without) or the single value
                vals = [b[1] for b in bars if np.isfinite(b[1])]
                if not vals:
                    continue
                v0 = vals[0]
                top = max(max(vals), clip)
                lab = f"{v0:+.2f}" if v0 > clip else f"{v0:.2f}"
                if len(vals) == 2:
                    lab += f"\n({vals[0] - vals[1]:+.3f})"
                ypos = top + 0.012 if top >= 0 else min(min(vals), 0) - 0.012
                ax.text(xi0, ypos if top >= 0 else max(min(vals), clip) - 0.012, lab, ha="center",
                        va="bottom" if top >= 0 else "top", fontsize=6.5, color=PALETTE["ink2"], zorder=4,
                        linespacing=0.95)
            ax.axhline(0, color=PALETTE["ink"], lw=1.0, zorder=4)
            ax.set_title(f"{_scheme_title(s)} - {h}-week horizon", loc="left", fontweight="bold",
                         color=PALETTE["ink"])
            ax.set_xticks(x)
            ax.set_xticklabels(order, rotation=25, ha="right")
            ax.grid(axis="x", visible=False)
            if k % ncol == 0:
                ax.set_ylabel("Skill vs random walk (1 - MSE/MSE_RW)")
        for k in range(len(panels), nrow * ncol):
            axes[k // ncol, k % ncol].set_visible(False)
        lo = min(ymin_all * 1.18, -0.05)
        hi = max(df["skill_vs_rw"].clip(upper=1).max() * 1.25, 0.1)
        axes[0, 0].set_ylim(lo, hi)
        handles = [Patch(color=NETWORK_COLORS[n], label=n.capitalize()) for n in nets]
        handles.append(Patch(color=PALETTE["muted"], label="No network inputs (one bar)"))
        axes[0, 0].legend(handles=handles, loc="upper right", fontsize=8)
        # Takeaway
        piv = df.pivot_table(index=["model", "horizon", "scheme"], columns="network", values="skill_vs_rw")
        if {"with network", "without network"} <= set(piv.columns):
            d = (piv["with network"] - piv["without network"]).dropna()
            d = d[d.abs() > 1e-12]  # models that ignore net_* have identical arms
            if len(d):
                med = float(d.median())
                verb = "don't change" if abs(med) < 0.01 else ("raise" if med > 0 else "lower")
                title = (f"Network features {verb} skill: median change {med:+.3f} across {len(d)} "
                         f"model x horizon x scheme cells")
            else:
                title = "Network features leave every model's skill unchanged"
        else:
            bestm = df.groupby("model")["skill_vs_rw"].mean().idxmax()
            title = f"{bestm} has the highest average skill over the random walk"
        t, b = _header(fig, title, "Positive = beats the random walk (no change) forecast. Label = with-network "
                       "skill (change vs without in brackets). Bars below "
                       f"{clip:g} are truncated (white break marks) and labelled with their true value.", None)
        _layout(fig, t, b)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# 7. BSTS inclusion probabilities                                              #
# --------------------------------------------------------------------------- #
def plot_inclusion(inclusion_probs, out, top: int = 25, threshold: float = 0.5,
                   forced: Iterable[str] = ("rate_lag1", "rate_lag2")) -> str:
    """Horizontal bars of spike-and-slab posterior inclusion probabilities;
    network features (``net_*``) are coloured separately and forced-in
    regressors (always in the model by construction) are hatched grey."""
    forced = set(forced)
    s = pd.Series(inclusion_probs, dtype=float).dropna().sort_values(ascending=False).head(top)
    s = s.iloc[::-1]
    is_net = s.index.astype(str).str.startswith("net_")
    is_forced = s.index.isin(list(forced))
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(9, 0.32 * len(s) + 1.9))
        cols = [PALETTE["muted"] if f else (SERIES[1] if n else SERIES[0]) for n, f in zip(is_net, is_forced)]
        bars = ax.barh(np.arange(len(s)), s.values, color=cols, height=0.72, edgecolor="white", zorder=3)
        for bar, f in zip(bars, is_forced):
            if f:
                bar.set_hatch("///")
        for i, v in enumerate(s.values):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=PALETTE["ink2"])
        ax.set_yticks(np.arange(len(s)))
        ax.set_yticklabels([f"{c} (forced)" if f else c for c, f in zip(s.index, is_forced)])
        ax.axvline(threshold, color=PALETTE["ink2"], lw=0.9, ls=(0, (4, 3)), zorder=4)
        ax.text(threshold, 1.0, f" median-probability model cut ({threshold:g})", fontsize=8,
                color=PALETTE["ink2"], transform=ax.get_xaxis_transform(), va="bottom")
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Posterior inclusion probability")
        ax.grid(axis="y", visible=False)
        ax.legend(handles=[Patch(color=SERIES[1], label="Network feature (net_*)"),
                           Patch(color=SERIES[0], label="River / market feature"),
                           Patch(facecolor=PALETTE["muted"], hatch="///", label="Forced in (AR state)")],
                  loc="lower right")
        free = s[~is_forced]
        n_in = int((free >= threshold).sum())
        n_net = int(((s >= threshold) & is_net & ~is_forced).sum())
        names = list(free[free >= threshold].sort_values(ascending=False).index)
        if names:
            shown = ", ".join(names[:3]) + (f" +{len(names) - 3} more" if len(names) > 3 else "")
            title = (f"{n_in} free regressor{'s' if n_in != 1 else ''} clear 0.5 ({shown}); "
                     f"{'none' if n_net == 0 else n_net} from the network model")
        else:
            title = "No free regressor clears the 0.5 inclusion bar"
        t, b = _header(fig, title, "Spike-and-slab BSTS posterior, Gibbs sampler (share of draws in which "
                       "each regressor is included).", None)
        _layout(fig, t, b)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# 8. Feature heatmap                                                           #
# --------------------------------------------------------------------------- #
_EXCLUDE_PREFIX = ("rate_",)


def _feature_frame(panel: pd.DataFrame, target: str, horizons=(1, 2)) -> tuple[pd.DataFrame, list[str]]:
    num = panel.select_dtypes(include=[np.number]).copy()
    lr = np.log(pd.to_numeric(panel[target], errors="coerce").where(lambda s: s > 0))
    tcols = []
    for h in horizons:
        c = f"future dlog rate (h={h})"
        num[c] = lr.shift(-h) - lr
        tcols.append(c)
    num["rate dlog lag1"] = lr - lr.shift(1)
    num["rate / 4wk MA"] = pd.to_numeric(panel[target], errors="coerce") / pd.to_numeric(
        panel[target], errors="coerce").rolling(4).mean()
    feats = [c for c in num.columns if c not in tcols and not str(c).startswith(_EXCLUDE_PREFIX)
             and num[c].notna().sum() > 20 and num[c].std(skipna=True) > 0]
    return num, feats + tcols


def plot_feature_heatmap(panel: pd.DataFrame, out, target: str = _RATE_COL, horizons=(1, 2),
                         windows=None) -> str:
    """Correlation of each feature with the future log-rate change: all weeks
    vs. drought-window weeks only, sorted by full-sample |corr|; plus a
    feature-by-feature correlation matrix to expose collinearity."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return _plot_feature_heatmap(panel, out, target, horizons, windows)


def _plot_feature_heatmap(panel, out, target, horizons, windows) -> str:
    num, cols = _feature_frame(panel, target, horizons)
    tcols = [c for c in cols if c.startswith("future")]
    feats = [c for c in cols if c not in tcols]
    wins = drought_windows(windows)
    in_d = pd.Series(False, index=num.index)
    for _, s, e in wins:
        in_d |= (num.index >= s) & (num.index <= e)
    strip = pd.DataFrame(index=feats)
    for tc in tcols:
        strip[tc.replace("future dlog rate ", "all weeks ")] = num[feats].corrwith(num[tc])
        if in_d.sum() > 10:
            strip[tc.replace("future dlog rate ", "droughts ")] = num.loc[in_d, feats].corrwith(num.loc[in_d, tc])
    strip = strip.reindex(strip.iloc[:, 0].abs().sort_values(ascending=False).index)
    order = list(strip.index)
    cm = num[order].corr()
    cmap = mcolors.LinearSegmentedColormap.from_list("div", DIVERGING)
    n = len(order)
    with plt.rc_context(_RC):
        k = strip.shape[1]
        fig = plt.figure(figsize=(7.5 + 0.28 * n + 0.9 * k, 0.3 * n + 3.0))
        gs = fig.add_gridspec(1, 3, width_ratios=[max(n, 1), 1.1 * k, 0.35], wspace=0.06)
        axm, axs, cax = (fig.add_subplot(gs[0, i]) for i in range(3))
        mask = np.triu(np.ones_like(cm, dtype=bool), k=1)
        im = axm.imshow(np.ma.array(cm.values, mask=mask), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        axm.set_xticks(range(n))
        axm.set_xticklabels(order, rotation=60, ha="right", fontsize=7.5)
        axm.set_yticks(range(n))
        axm.set_yticklabels(order, fontsize=7.5)
        axm.grid(False)
        axm.set_title("Feature x feature correlation", loc="left", fontweight="bold", color=PALETTE["ink"])
        axs.imshow(strip.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for i in range(strip.shape[0]):
            for j in range(strip.shape[1]):
                v = strip.values[i, j]
                if np.isfinite(v):
                    axs.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                             color="white" if abs(v) > 0.55 else PALETTE["ink"])
        axs.set_xticks(range(strip.shape[1]))
        axs.set_xticklabels(strip.columns, rotation=60, ha="right", fontsize=7.5)
        axs.set_yticks(range(n))
        axs.set_yticklabels([])
        axs.grid(False)
        axs.set_title("Corr. with future\nlog-rate change", loc="left", fontweight="bold",
                      color=PALETTE["ink"], fontsize=10)
        for ax in (axm, axs):
            for sp in ax.spines.values():
                sp.set_visible(False)
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Pearson correlation")
        cb.outline.set_visible(False)
        topf = order[0] if order else "n/a"
        c0 = strip.iloc[0, 0] if len(strip) else np.nan
        title = f"{topf} is the strongest single predictor of next week's rate change (r = {c0:+.2f})"
        sub = ("Features as of week t vs. log(rate_t+h / rate_t). 'droughts' columns use only weeks inside "
               "the drought test windows.")
        t, b = _header(fig, title, sub, _footer_text(panel, order))
        h = fig.get_figheight()
        fig.subplots_adjust(top=1 - (t + 0.35) / h, bottom=(b + 1.6) / h, left=0.17, right=0.95)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# 9. Dashboard (plotly)                                                        #
# --------------------------------------------------------------------------- #
_PLOTLY_FONT = dict(family="-apple-system, system-ui, 'Segoe UI', Helvetica, Arial, sans-serif",
                    size=12, color=PALETTE["ink"])


def _plotly_layout(fig, title=None, height=420):
    fig.update_layout(template="simple_white", font=_PLOTLY_FONT, height=height,
                      margin=dict(l=60, r=20, t=50 if title else 20, b=40),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["surface"],
                      hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0),
                      title=dict(text=title, x=0, xanchor="left", font=dict(size=14)) if title else None)
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["axis"], tickfont=dict(color=PALETTE["ink2"]))
    fig.update_yaxes(gridcolor=PALETTE["grid"], linecolor=PALETTE["axis"], tickfont=dict(color=PALETTE["ink2"]))
    return fig


def _add_drought_shapes(fig, windows=None, rows: Iterable[int] | None = None, xref_rows=None):
    for lab, s, e in drought_windows(windows):
        kw = {}
        fig.add_vrect(x0=s, x1=e, fillcolor=PALETTE["drought"], opacity=0.16, line_width=0, layer="below",
                      **kw)


def _fig_rate_stage(panel: pd.DataFrame):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.58, 0.42],
                        subplot_titles=("St. Louis grain barge rate (% of 1976 tariff)",
                                        "River stage, St. Louis (ft)"))
    idx = panel.index
    fig.add_trace(go.Scatter(x=idx, y=_num(panel, _RATE_COL), name="Rate - St. Louis", line=dict(color=SERIES[0], width=1.8),
                             hovertemplate="%{y:.0f}%"), row=1, col=1)
    for c, nm, col in (("rate_illinois", "Rate - Illinois", SERIES[2]), ("rate_mid_miss", "Rate - Mid-Miss", SERIES[3])):
        if c in panel:
            fig.add_trace(go.Scatter(x=idx, y=_num(panel, c), name=nm, line=dict(color=col, width=1.2),
                                     visible="legendonly", hovertemplate="%{y:.0f}%"), row=1, col=1)
    fig.add_trace(go.Scatter(x=idx, y=_num(panel, "stage_st_louis"), name="Stage (weekly mean)",
                             line=dict(color=SERIES[2], width=1.6), hovertemplate="%{y:.1f} ft"), row=2, col=1)
    if "fcst_min_stage_st_louis" in panel:
        fig.add_trace(go.Scatter(x=idx, y=_num(panel, "fcst_min_stage_st_louis"), name="Forecast 14-day min stage",
                                 line=dict(color=SERIES[1], width=1.2, dash="dot"), opacity=0.7,
                                 visible="legendonly", hovertemplate="%{y:.1f} ft"),
                      row=2, col=1)
    thr = _stage_threshold()
    fig.add_hline(y=thr, line=dict(color=PALETTE["critical"], dash="dash", width=1), row=2, col=1,
                  annotation_text=f"low-water {thr:g} ft", annotation_font_color=PALETTE["critical"],
                  annotation_position="bottom left", annotation_bgcolor="rgba(255,255,255,0.85)")
    _add_drought_shapes(fig)
    for lab, s, e in drought_windows():
        if s <= idx.max() and e >= idx.min():
            fig.add_annotation(x=s + (e - s) / 2, y=1.0, xref="x", yref="y domain", text=lab, showarrow=False,
                               yanchor="top", font=dict(size=10, color=PALETTE["ink2"]))
    _plotly_layout(fig, None, height=620)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06), row=2, col=1)
    fig.update_xaxes(rangeselector=dict(buttons=[dict(count=1, label="1y", step="year", stepmode="backward"),
                                                  dict(count=5, label="5y", step="year", stepmode="backward"),
                                                  dict(step="all", label="All")]), row=1, col=1)
    fig.update_yaxes(rangemode="tozero", row=1, col=1)
    fig.update_layout(margin=dict(t=100, b=40), legend=dict(orientation="h", x=0, xanchor="left", y=1.1,
                                                            yanchor="bottom"))
    fig.update_xaxes(rangeselector=dict(x=1, xanchor="right", y=1.04, yanchor="bottom", bgcolor=PALETTE["neutral"]), row=1, col=1)
    for ann in fig.layout.annotations:  # left-align subplot titles
        if ann.text and ann.text.startswith(("St. Louis grain", "River stage")):
            ann.update(x=0, xanchor="left", font=dict(size=13, color=PALETTE["ink"]))
    return fig


def _plotly_network(G, unshipped=None, title=""):
    import plotly.graph_objects as go

    pos = {n: tuple(d["pos"]) for n, d in G.nodes(data=True) if d.get("pos") is not None}
    caps = [_edge_attr(d, "capacity") for u, v, d in G.edges(data=True) if not _is_unshipped_edge(u, v, d)]
    fin = [c for c in caps if np.isfinite(c) and c > 0]
    wmax = max(fin) if fin else 1.0
    cmap = mcolors.LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP[1:])
    traces = []
    xs = [p[0] for p in pos.values()] or [0]
    ys = [p[1] for p in pos.values()] or [0]
    geo = (-100 <= min(xs) and max(xs) <= -75 and 25 <= min(ys) and max(ys) <= 50)
    # (no hand-drawn river backdrop here: its centerlines did not sit under the straight edges)
    mx, my, mt, mc = [], [], [], []
    nb = 0
    for u, v, d in G.edges(data=True):
        if _is_unshipped_edge(u, v, d) or u not in pos or v not in pos or u == v:
            continue
        cap = _edge_attr(d, "capacity")
        flow = _edge_attr(d, "flow", default=0.0)
        util = _edge_attr(d, "utilization")
        if not np.isfinite(util):
            util = flow / cap if np.isfinite(cap) and cap > 0 else 0.0
        if bool(d.get("closed", False)) or (np.isfinite(cap) and cap <= 1e-9):
            (x0, y0), (x1, y1) = pos[u], pos[v]
            traces.append(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=PALETTE["muted"], width=1.5, dash="dot")))
            continue
        binding = _is_binding(d, cap, util)
        nb += binding
        w = 1.5 + 8 * (min(cap, wmax) / wmax if np.isfinite(cap) and cap > 0 else 0.15)
        (x0, y0), (x1, y1) = pos[u], pos[v]
        if binding:
            traces.append(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=PALETTE["critical"], width=w + 5)))
        traces.append(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=mcolors.to_hex(cmap(min(max(util, 0), 1))), width=w)))
        mx.append((x0 + x1) / 2)
        my.append((y0 + y1) / 2)
        mc.append(min(max(util, 0), 1))
        cost = _edge_attr(d, "cost")
        mt.append(f"{u} → {v}<br>capacity {_fmt_big(cap)} t<br>flow {_fmt_big(flow)} t<br>"
                  f"utilization {util:.0%}<br>cost {cost:.2f} $/t" + ("<br><b>BINDING</b>" if binding else ""))
    traces.append(go.Scatter(x=mx, y=my, mode="markers", text=mt, hovertemplate="%{text}<extra></extra>",
                             marker=dict(size=12, color=mc, cmin=0, cmax=1, opacity=0.01,
                                         colorscale=[[i / 5, c] for i, c in enumerate(BLUE_RAMP[1:])]),
                             showlegend=False))
    nx_, ny_, nt = zip(*[(p[0], p[1], _short_label(G, n)) for n, p in pos.items()]) \
        if pos else ([], [], [])
    traces.append(go.Scatter(x=list(nx_), y=list(ny_), mode="markers+text", text=list(nt),
                             textposition="middle right", textfont=dict(size=12, color=PALETTE["ink"]),
                             marker=dict(size=10, color="white", line=dict(color=PALETTE["ink"], width=1.5)),
                             hoverinfo="text", showlegend=False))
    sx, sy, st = [], [], []
    for u, v, d in G.edges(data=True):
        if _is_unshipped_edge(u, v, d) and u in pos:
            f = _edge_attr(d, "flow", default=0.0)
            if np.isfinite(f) and f >= 500:
                sx.append(pos[u][0])
                sy.append(pos[u][1])
                st.append(f"<br><br>{_fmt_big(f)} t stranded")
    if sx:
        traces.append(go.Scatter(x=sx, y=sy, mode="text", text=st, textposition="bottom right",
                                 textfont=dict(size=11, color=PALETTE["critical"]), hoverinfo="skip",
                                 showlegend=False))
    if unshipped is None:
        unshipped = _graph_unshipped(G)
    return traces, nb, unshipped, geo


def _fig_networks(network_examples: Mapping):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    items = []
    for lab, ex in network_examples.items():
        G, feats = _resolve_network_example(ex)
        if G is not None:
            items.append((lab, G, feats))
    if not items:
        return None, []
    fig = make_subplots(rows=1, cols=len(items), subplot_titles=[lab for lab, _, _ in items],
                        horizontal_spacing=0.03)
    summaries = []
    n = len(items)
    gap, right = 0.03, 0.93  # leave room for the colourbar on the right
    w = (right - gap * (n - 1)) / n
    for j, (lab, G, feats) in enumerate(items, start=1):
        traces, nb, un, geo = _plotly_network(G, feats.get("unshipped_tons"))
        for tr in traces:
            fig.add_trace(tr, row=1, col=j)
        xs = [p[0] for _, p in G.nodes(data="pos") if p is not None] or [0, 1]
        ys = [p[1] for _, p in G.nodes(data="pos") if p is not None] or [0, 1]
        x0 = (j - 1) * (w + gap)
        fig.update_xaxes(visible=False, range=[min(xs) - 0.8, max(xs) + 4.6], domain=[x0, x0 + w],
                         fixedrange=True, row=1, col=j)
        fig.update_yaxes(visible=False, range=[min(ys) - 0.9, max(ys) + 0.7], fixedrange=True, row=1, col=j)
        summaries.append((lab, nb, un, feats))
    for k, ann in enumerate(fig.layout.annotations[:n]):  # subplot titles follow the new domains
        x0 = k * (w + gap)
        ann.update(x=x0, xanchor="left", font=dict(size=13, color=PALETTE["ink"]))
    # colourbar via a dummy trace
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale=[[i / 5, c] for i, c in enumerate(BLUE_RAMP[1:])], cmin=0, cmax=1,
                                         color=[0], colorbar=dict(title="Utilization", tickformat=".0%",
                                                                  thickness=12, len=0.8, x=0.95))))
    _plotly_layout(fig, None, height=680)
    fig.update_layout(hovermode="closest", plot_bgcolor="white")
    return fig, summaries


def _resolve_network_example(ex):
    feats: dict = {}
    if hasattr(ex, "edges") and hasattr(ex, "nodes"):
        return ex, feats
    if isinstance(ex, Mapping) and ("graph" in ex or "row" in ex):
        G = ex.get("graph")
        feats = dict(ex.get("features", {}) or {})
        row = ex.get("row")
        if G is None and row is not None:
            try:
                from barge.network import build_graph  # type: ignore
                G = build_graph(row)
            except Exception:
                return None, feats
        if not feats and row is not None:
            try:
                from barge.network import network_features  # type: ignore
                feats = dict(network_features(row))
            except Exception:
                pass
        return G, feats
    if isinstance(ex, pd.Series):
        try:
            from barge.network import build_graph, network_features  # type: ignore
            G = build_graph(ex)
            try:
                feats = dict(network_features(ex))
            except Exception:
                pass
            return G, feats
        except Exception:
            return None, feats
    return None, feats


_FORECAST_HIDDEN = ("SeasonalNaive", "AR2", "GBMTabular", "RandomWalk", "TabPFN", "Prophet", "InteractionOLS")
_FORECAST_DASH = {"NetworkOLS": "dash", "ForwardOLS": "dot"}


def _fig_forecasts(preds: Mapping, rates: pd.Series | None = None, horizon: int = 1):
    """One panel per drought fold (shared y), so each fold gets the full width it needs."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    frames = {n: _as_pred_df(df).sort_index() for n, df in preds.items() if df is not None and len(df)}
    names = sorted(frames, key=lambda n: (MODEL_ORDER.index(_base_model_name(n))
                                          if _base_model_name(n) in MODEL_ORDER else 99, n))
    ref = frames[names[0]]
    folds = list(pd.unique(ref["fold"]))
    fig = make_subplots(rows=1, cols=len(folds), shared_yaxes=True, horizontal_spacing=0.025,
                        subplot_titles=[f"Fold {f}" for f in folds])
    for j, f in enumerate(folds, start=1):
        g = ref[ref["fold"] == f]
        fig.add_trace(go.Scatter(x=g.index, y=g["actual"], name="Actual", legendgroup="Actual",
                                 showlegend=j == 1, line=dict(color=PALETTE["ink"], width=2.4),
                                 hovertemplate="%{y:+.3f}"), row=1, col=j)
        for name in names:
            d = frames[name]
            gg = d[d["fold"] == f]
            vis = "legendonly" if _base_model_name(name) in _FORECAST_HIDDEN else True
            fig.add_trace(go.Scatter(x=gg.index, y=gg["pred"], name=str(name), legendgroup=str(name),
                                     showlegend=j == 1, visible=vis,
                                     line=dict(color=model_color(name), width=1.6,
                                               dash=_FORECAST_DASH.get(_base_model_name(name))),
                                     hovertemplate="%{y:+.3f}"), row=1, col=j)
        fig.add_hline(y=0, line=dict(color=PALETTE["axis"], width=1), row=1, col=j)
        fig.update_xaxes(tickformat="%b<br>'%y", dtick="M2" if len(g) > 20 else "M1", row=1, col=j)
    _plotly_layout(fig, None, height=480)
    fig.update_layout(margin=dict(t=90), legend=dict(orientation="h", x=0, y=1.12, yanchor="bottom"))
    fig.update_yaxes(title=f"Change in log rate (t → t+{horizon})", row=1, col=1)
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12, color=PALETTE["ink"]))
    return fig


def _fig_inclusion(incl):
    import plotly.graph_objects as go

    s = pd.Series(incl, dtype=float).dropna().sort_values().tail(25)
    cols = [SERIES[1] if str(i).startswith("net_") else SERIES[0] for i in s.index]
    fig = go.Figure(go.Bar(x=s.values, y=[str(i) for i in s.index], orientation="h", marker_color=cols,
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0.5, line=dict(color=PALETTE["ink2"], dash="dash", width=1))
    _plotly_layout(fig, None, height=max(300, 22 * len(s) + 80))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[0, 1], title="Posterior inclusion probability", showgrid=True, gridcolor=PALETTE["grid"])
    return fig


_DECOMP_COLORS = [_RW_GREY, SERIES[0], SERIES[3], SERIES[2], SERIES[6]]
_BRIDGE_COLORS = {"base": _RW_GREY, "+freight": SERIES[0], "+fwd": SERIES[1]}
_BRIDGE_NAMES = {"base": "Spread history only", "+freight": "+ spot barge freight", "+fwd": "+ forward barge freight"}


def _fig_decomposition(decomp: pd.DataFrame):
    """Grouped bars: walk-forward skill by nested feature set, one group per horizon (all weeks | droughts)."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=["All test weeks", "Drought windows only"])
    sets = list(pd.unique(decomp["features"]))
    for j, col in enumerate(("skill", "skill_drought"), start=1):
        for i, name in enumerate(sets):
            d = decomp[decomp["features"] == name].sort_values("horizon")
            fig.add_trace(go.Bar(x=[f"{int(h)} wk" for h in d["horizon"]], y=d[col], name=name, legendgroup=name,
                                 showlegend=j == 1, marker_color=_DECOMP_COLORS[i % len(_DECOMP_COLORS)],
                                 hovertemplate=name + ": %{y:+.3f}<extra></extra>"), row=1, col=j)
    _plotly_layout(fig, None, height=420)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06, hovermode="closest", margin=dict(t=90),
                      legend=dict(orientation="h", x=0, y=1.14, yanchor="bottom"))
    fig.update_yaxes(title="Skill vs random walk", row=1, col=1)
    fig.update_xaxes(title="Forecast horizon")
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12, color=PALETTE["ink"]))
    return fig


def _fig_forward_slope(panel: pd.DataFrame, horizon: int = 4):
    """Scatter: network-wide forward slope today vs the realised St. Louis rate change h weeks later."""
    import plotly.graph_objects as go

    col = "net_px_sys_slope" if "net_px_sys_slope" in panel else "fwd1_slope"
    x = _num(panel, col)
    lr = np.log(_num(panel, _RATE_COL).where(lambda s: s > 0))
    y = lr.shift(-horizon) - lr
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    in_dr = np.zeros(len(d), dtype=bool)
    for _lab, s, e in drought_windows():
        in_dr |= (d.index >= s) & (d.index <= e)
    fig = go.Figure()
    for mask, name, colr, op in ((~in_dr, "Other weeks", SERIES[0], 0.35), (in_dr, "Drought windows", SERIES[1], 0.8)):
        g = d[mask]
        fig.add_trace(go.Scattergl(x=g["x"], y=g["y"], mode="markers", name=name,
                                   marker=dict(color=colr, size=5, opacity=op), text=g.index.strftime("%d %b %Y"),
                                   hovertemplate="%{text}<br>slope %{x:+.2f}, later change %{y:+.2f}<extra></extra>"))
    if len(d) > 10:
        b = float(np.cov(d["x"], d["y"])[0, 1] / d["x"].var())
        a0 = float(d["y"].mean() - b * d["x"].mean())
        xs = np.array([d["x"].quantile(0.005), d["x"].quantile(0.995)])
        fig.add_trace(go.Scatter(x=xs, y=a0 + b * xs, mode="lines", name=f"Fit: slope {b:.2f}, r = {d['x'].corr(d['y']):.2f}",
                                 line=dict(color=PALETTE["ink"], width=1.6), hoverinfo="skip"))
    _plotly_layout(fig, None, height=420)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Network forward slope today: mean over origins of log(1-month forward / spot)",
                     zeroline=True, zerolinecolor=PALETTE["axis"])
    fig.update_yaxes(title=f"St. Louis log rate change over next {horizon} weeks", zeroline=True,
                     zerolinecolor=PALETTE["axis"])
    return fig


def _fig_spread_vs_freight(panel: pd.DataFrame, pair: str = "spr_corn_illinois"):
    """Gulf-interior spread and barge freight on one $/bu axis."""
    import plotly.graph_objects as go
    from barge.bridge import freight_usd_bu, pair_label

    s = _num(panel, pair)
    f = freight_usd_bu(panel, pair)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s, name=f"Price spread ({pair_label(pair)})",
                             line=dict(color=SERIES[0], width=1.8), hovertemplate="$%{y:.2f}/bu"))
    fig.add_trace(go.Scatter(x=f.index, y=f, name="Barge freight, same haul",
                             line=dict(color=SERIES[1], width=1.8), hovertemplate="$%{y:.2f}/bu"))
    _add_drought_shapes(fig)
    _plotly_layout(fig, None, height=400)
    fig.update_yaxes(title="USD per bushel", rangemode="tozero")
    fig.update_xaxes(range=[max(s.first_valid_index(), pd.Timestamp("2008-01-01")), s.last_valid_index()])
    return fig


def _fig_bridge_skill(bs: pd.DataFrame):
    """Small multiples (one per spread): skill by horizon for the three nested feature sets; timing toggle."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    pairs = list(pd.unique(bs["pair"]))
    labels = [bs.loc[bs["pair"] == p, "label"].iloc[0] for p in pairs]
    timings = [t for t in ("conservative", "as_published") if t in set(bs["timing"])]
    fig = make_subplots(rows=1, cols=len(pairs), shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=labels)
    vis_idx = {t: [] for t in timings}
    for t in timings:
        for j, p in enumerate(pairs, start=1):
            for fs in ("base", "+freight", "+fwd"):
                d = bs[(bs["pair"] == p) & (bs["timing"] == t) & (bs["features"] == fs)].sort_values("horizon")
                vis_idx[t].append(len(fig.data))
                fig.add_trace(go.Bar(x=[f"{int(h)} wk" for h in d["horizon"]], y=d["skill"], name=_BRIDGE_NAMES[fs],
                                     legendgroup=fs, showlegend=j == 1, visible=t == timings[0],
                                     marker_color=_BRIDGE_COLORS[fs],
                                     hovertemplate=_BRIDGE_NAMES[fs] + ": %{y:+.3f}<extra></extra>"), row=1, col=j)
    n = len(fig.data)
    tl = {"conservative": "Conservative timing (freight strictly older than spread)",
          "as_published": "As published (freight 4 days fresher: partly a nowcast)"}
    buttons = [dict(label=tl[t], method="update", args=[{"visible": [i in vis_idx[t] for i in range(n)]}])
               for t in timings]
    _plotly_layout(fig, None, height=440)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06, hovermode="closest", margin=dict(t=120),
                      legend=dict(orientation="h", x=0, y=1.12, yanchor="bottom"),
                      updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left", y=1.3,
                                        yanchor="bottom", buttons=buttons, showactive=True,
                                        bgcolor=PALETTE["surface"], bordercolor=PALETTE["axis"])])
    fig.update_yaxes(title="Skill vs no-change forecast", row=1, col=1)
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12, color=PALETTE["ink"]))
    return fig


def _pass_through_html(pt: pd.DataFrame) -> str:
    head = ("<tr><th>Spread</th><th>Mean spread</th><th>Mean barge freight</th><th>Freight share</th>"
            "<th>Pass-through</th><th>Corr. of 13-wk changes</th></tr>")
    rows = "".join(
        f"<tr><td>{html.escape(str(r.label))}</td><td class='num'>${r.mean_spread_usd_bu:.2f}/bu</td>"
        f"<td class='num'>${r.mean_freight_usd_bu:.2f}/bu</td><td class='num'>{r.freight_share_of_spread:.0%}</td>"
        f"<td class='num'>{r.pass_through:.2f}</td><td class='num'>{r.corr_changes:.2f}</td></tr>"
        for r in pt.itertuples())
    return f"<table class='tbl'><thead>{head}</thead><tbody>{rows}</tbody></table>"


def _bridge_tab_html(panel: pd.DataFrame, bridge: Mapping, div) -> str:
    parts = []
    decomp = bridge.get("decomposition")
    if decomp is not None and len(decomp):
        parts.append("<h2>The forward curve carries the forecast; the capacity model does not</h2>"
                     "<p class='lede'>One model (ridge), same walk-forward test, feature blocks added in turn. "
                     "USDA publishes 1- and 3-month forward barge quotes with the spot rate. Adding the St. Louis "
                     "forward slope roughly doubles 1-week skill. Pooling the slope across every origin on the "
                     "network adds a little more. The capacity LP adds nothing on top.</p>"
                     + div(_fig_decomposition(decomp)))
    if "fwd1_slope" in panel:
        parts.append("<h2 style='margin-top:22px'>When forwards sit above spot, spot rises</h2>"
                     "<p class='lede'>Each dot is a week: the network-wide forward slope against what the "
                     "St. Louis rate did over the following 4 weeks.</p>" + div(_fig_forward_slope(panel)))
    bs = bridge.get("scores")
    if bs is not None and len(bs):
        pair = "spr_corn_illinois" if "spr_corn_illinois" in panel else None
        if pair:
            parts.append("<h2 style='margin-top:22px'>Barge freight is most of the Gulf-interior price gap</h2>"
                         "<p class='lede'>USDA Gulf (Louisiana) export bid minus the Illinois interior bid for corn, "
                         "against the barge freight for the same haul converted to $/bu.</p>"
                         + div(_fig_spread_vs_freight(panel, pair)))
        parts.append("<h2 style='margin-top:22px'>Freight helps forecast the spread, mostly for Illinois</h2>"
                     "<p class='lede'>Out-of-sample skill forecasting the change in each spread. Grey uses the "
                     "spread's own history; blue adds spot barge freight; orange adds forward freight. Use the "
                     "buttons to switch timing: the conservative view is the honest lead.</p>"
                     + div(_fig_bridge_skill(bs)))
        pt = bridge.get("pass_through")
        if pt is not None and len(pt):
            parts.append("<h2 style='margin-top:22px'>How much of a freight move reaches the spread</h2>"
                         "<p class='lede'>In-sample, 13-week changes. A pass-through of 0.6 means a $0.10/bu "
                         "freight move shows up as about $0.06/bu in the spread.</p>"
                         f"<div class='scroll'>{_pass_through_html(pt)}</div>")
        parts.append("<p class='muted'>Spreads are USDA cash bids, not futures. This measures whether freight "
                     "information leads the spread; it is not a trading rule and includes no costs.</p>")
    return "".join(parts)


_STEP_NAMES = {"A fwd curve": "Forward curve (own forward slope)", "B price net": "Price network (on top of it)"}


def _fig_placebo(pl: pd.DataFrame):
    """Real skill gain vs the 95th percentile of 200 time-shifted placebo copies, per step and horizon."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    steps = [s for s in _STEP_NAMES if s in set(pl["step"])]
    fig = make_subplots(rows=1, cols=len(steps), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[_STEP_NAMES[s] for s in steps])
    for j, s in enumerate(steps, start=1):
        d = pl[pl["step"] == s].sort_values("h")
        x = [f"{int(h)} wk" for h in d["h"]]
        fig.add_trace(go.Bar(x=x, y=d["real_gain"], name="Real features", legendgroup="real", showlegend=j == 1,
                             marker_color=SERIES[0], hovertemplate="Real: %{y:+.3f}<extra></extra>"), row=1, col=j)
        fig.add_trace(go.Bar(x=x, y=d["placebo_p95"], name="Placebo, 95th percentile of 200", legendgroup="pl",
                             showlegend=j == 1, marker_color=_RW_GREY,
                             hovertemplate="Placebo p95: %{y:+.3f}<extra></extra>"), row=1, col=j)
    _plotly_layout(fig, None, height=360)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06, hovermode="closest", margin=dict(t=80),
                      legend=dict(orientation="h", x=0, y=1.16, yanchor="bottom"))
    fig.update_yaxes(title="Skill added", row=1, col=1)
    fig.update_xaxes(title="Forecast horizon")
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12, color=PALETTE["ink"]))
    return fig


def _fig_halves(st: pd.DataFrame):
    """Skill gain in the first vs second half of the walk-forward sample, per step and horizon."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    steps = [s for s in _STEP_NAMES if s in set(st["step"])]
    fig = make_subplots(rows=1, cols=len(steps), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[_STEP_NAMES[s] for s in steps])
    for j, s in enumerate(steps, start=1):
        d = st[st["step"] == s].sort_values("h")
        x = [f"{int(h)} wk" for h in d["h"]]
        for col, nm, c in (("gain_1st_half", "First half (2010-2018)", SERIES[2]),
                           ("gain_2nd_half", "Second half (2018-2026)", SERIES[6])):
            fig.add_trace(go.Bar(x=x, y=d[col], name=nm, legendgroup=col, showlegend=j == 1, marker_color=c,
                                 hovertemplate=nm + ": %{y:+.3f}<extra></extra>"), row=1, col=j)
        fig.add_hline(y=0, line=dict(color=PALETTE["axis"], width=1), row=1, col=j)
    _plotly_layout(fig, None, height=360)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06, hovermode="closest", margin=dict(t=80),
                      legend=dict(orientation="h", x=0, y=1.16, yanchor="bottom"))
    fig.update_yaxes(title="Skill added", row=1, col=1)
    fig.update_xaxes(title="Forecast horizon")
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12, color=PALETTE["ink"]))
    return fig


def _fig_tradability(cash: pd.DataFrame, listed: pd.DataFrame | None, h: int = 4):
    """Horizontal bars: skill freight adds to a forecast of each price, at one horizon."""
    import plotly.graph_objects as go

    rows = []
    c = cash[(cash["h"] == h) & cash["market"].isin(["Corn Illinois", "Soybeans Illinois"])]
    for r in c.itertuples():
        rows.append((f"{r.market}: {r.target}", r.gain, r.dm_p))
    if listed is not None:
        for r in listed[listed["h"] == h].itertuples():
            if "futures" not in r.target:
                rows.append((r.target, r.gain, r.dm_p))
    d = pd.DataFrame(rows, columns=["label", "gain", "p"]).sort_values("gain")
    kind = np.where((d["gain"] > 0) & (d["p"] < 0.10), "sig", np.where(d["gain"] > 0, "pos", "neg"))
    colors = {"sig": SERIES[0], "pos": "#9ec5f4", "neg": _RW_GREY}
    names = {"sig": "Freight helps (p < 0.10)", "pos": "Small gain, not significant", "neg": "No gain"}
    fig = go.Figure()
    for k in ("sig", "pos", "neg"):
        m = kind == k
        if m.any():
            fig.add_trace(go.Bar(y=d["label"][m], x=d["gain"][m], orientation="h", name=names[k],
                                 marker_color=colors[k], customdata=d["p"][m],
                                 hovertemplate="%{y}<br>skill added %{x:+.3f}, p = %{customdata:.2f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=PALETTE["axis"], width=1))
    _plotly_layout(fig, None, height=max(380, 24 * len(d) + 110))
    fig.update_layout(hovermode="closest", margin=dict(l=250, t=60), barmode="overlay",
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
                      yaxis=dict(categoryorder="array", categoryarray=list(d["label"])))
    fig.update_xaxes(title=f"Skill added by freight information, {h}-week forecast", showgrid=True,
                     gridcolor=PALETTE["grid"])
    fig.update_yaxes(showgrid=False)
    return fig


def _fig_trade_curves(curves: pd.DataFrame):
    """Cumulative seasonally adjusted paper P&L (cents/bu) of the forward-freight rule."""
    import plotly.graph_objects as go

    fig = go.Figure()
    style = [("Corn Illinois | spread", SERIES[0], None), ("Soybeans Illinois | spread", SERIES[1], None),
             ("Corn Illinois | interior basis", SERIES[2], "dot"), ("Soybeans Illinois | interior basis", SERIES[6], "dot"),
             ("Corn Nebraska (placebo) | spread", _RW_GREY, "dash")]
    for col, color, dash in style:
        if col in curves:
            s = curves[col].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s, name=col.replace(" | ", ", "),
                                     line=dict(color=color, width=1.8, dash=dash), hovertemplate="%{y:.0f}c"))
    _plotly_layout(fig, None, height=420)
    _add_drought_shapes(fig)
    fig.add_hline(y=0, line=dict(color=PALETTE["axis"], width=1))
    fig.update_layout(margin=dict(t=70), legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom"))
    fig.update_yaxes(title="Cumulative cents per bushel, before costs")
    return fig


def _simple_table(df: pd.DataFrame, cols: list[tuple[str, str, str]]) -> str:
    """cols = [(column, header, format)]; '' format = text."""
    head = "".join(f"<th>{html.escape(h)}</th>" for _c, h, _f in cols)
    body = []
    for r in df.to_dict("records"):
        tds = []
        for c, _h, f in cols:
            v = r.get(c)
            if f and v is not None and not (isinstance(v, float) and np.isnan(v)):
                tds.append(f"<td class='num'>{format(v, f)}</td>")
            else:
                tds.append(f"<td>{html.escape('' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f"<div class='scroll'><table class='tbl'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def _audit_tab_html(audit: Mapping, div) -> str:
    parts = []
    verdict = audit.get("verdict")
    if verdict:
        parts.append(f"<p class='lede'><b>Phase 2 verdict:</b> {html.escape(str(verdict))}</p>")
    if "placebo" in audit:
        parts.append("<h2>The forward curve is real; the price network only just clears a placebo</h2>"
                     "<p class='lede'>Blue is the skill the real features add. Grey is what 95% of fake features stay "
                     "under: the same series shifted 1 to 10 years in time, 200 times. Real has to clear grey.</p>"
                     + div(_fig_placebo(audit["placebo"])))
    if "stability" in audit:
        parts.append("<h2 style='margin-top:22px'>The price network's gain fades in the recent half</h2>"
                     "<p class='lede'>Skill added in each half of the 2010-2026 test period. The forward curve helps in "
                     "both. The price network adds little after 2018 and nothing at 4 weeks.</p>"
                     + div(_fig_halves(audit["stability"])))
    if "sensitivity" in audit:
        parts.append("<h2 style='margin-top:22px'>The price network is sensitive to how it is built</h2>"
                     "<p class='lede'>Skill the price network adds over the own forward slope when one design choice "
                     "is changed. A robust effect would survive these.</p>"
                     + _simple_table(audit["sensitivity"], [("variant", "Variant", ""), ("h1_gain", "1 wk gain", "+.3f"),
                                                            ("h1_p", "p", ".3f"), ("h2_gain", "2 wk gain", "+.3f"),
                                                            ("h2_p", "p", ".3f"), ("h4_gain", "4 wk gain", "+.3f"),
                                                            ("h4_p", "p", ".3f")]))
    if "money_cash" in audit:
        parts.append("<h2 style='margin-top:26px'>Freight reaches cash spreads, not futures, ETFs or stocks</h2>"
                     "<p class='lede'>How much freight information improves a 4-week forecast of each price, out of "
                     "sample. Flat prices and listed markets get nothing. The Illinois cash spread and interior basis "
                     "get a little.</p>" + div(_fig_tradability(audit["money_cash"], audit.get("money_listed"))))
    if "money_forward" in audit:
        parts.append("<h2 style='margin-top:22px'>The model does not beat the forward quote</h2>"
                     "<p class='lede'>A freight trade is done at the forward price. The model's forecast of the "
                     "St. Louis spot rate is no better than the forward quote itself, and buying forwards has earned "
                     "nothing on average.</p>"
                     + _simple_table(audit["money_forward"], [
                         ("forward", "Forward quote", ""), ("weeks_ahead", "Weeks ahead", "d"),
                         ("rmse_random_walk", "Error: no change", ".3f"), ("rmse_forward_quote", "Error: forward quote", ".3f"),
                         ("rmse_model", "Error: model", ".3f"), ("dm_p_model_vs_forward", "p (model vs forward)", ".2f"),
                         ("mean_long_forward_payoff", "Mean payoff, long forward", "+.3f"), ("t_stat_payoff", "t", ".2f")]))
    if "money_trade_curves" in audit:
        parts.append("<h2 style='margin-top:22px'>Paper result of the two cash trades</h2>"
                     "<p class='lede'>Rule: when forward freight is above spot, go long the Gulf-minus-interior spread "
                     "and short the interior basis for 4 weeks; reverse when it is below. Seasonal moves removed, signal "
                     "a week old. The rail-served Nebraska placebo earns part of the same, so not all of this is "
                     "river freight.</p>" + div(_fig_trade_curves(audit["money_trade_curves"])))
    if "money_trades" in audit:
        t = audit["money_trades"]
        parts.append(_simple_table(t, [("market", "Market", ""), ("trade", "Trade", ""), ("signal", "Signal", ""),
                                       ("hit_rate", "Hit rate", ".0%"), ("mean_c_bu", "Mean c/bu per trade", "+.1f"),
                                       ("adj_mean_c_bu", "Seasonally adjusted", "+.1f"), ("adj_t_stat", "t", ".1f"),
                                       ("mean_1st_half", "First half", "+.1f"), ("mean_2nd_half", "Second half", "+.1f"),
                                       ("adj_usd_per_barge_year", "$ per barge-year (adj.)", ",.0f")]))
        parts.append("<p class='muted'>Per 4-week trade, weekly overlapping, Newey-West t. One barge = 1,500 short tons, "
                     "13 trades a year. Before every cost: cash bid/ask, interest, demurrage, futures margin. These are "
                     "USDA state-average cash bids, so the trade needs physical grain and barge freight. Research on "
                     "historical data, not a trading rule or advice.</p>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Code tab: downloadable source bundle + plain-language guide
# ---------------------------------------------------------------------------
CODE_FILES: list[tuple[str, str]] = [
    ("README.md", "Project overview, data sources, publication-lag rules, limitations, latest results."),
    ("requirements.txt", "Exact package versions the results were produced with."),
    ("run.py", "The one command that runs everything: build the panel, backtest every model, apply the Phase 1 and "
               "Phase 2 gates, decompose where the skill comes from, run the pricing bridge, write SUMMARY.md and this "
               "dashboard."),
    ("barge/config.py", "Every constant in one place: data source ids, publication lags, drought windows, river stage "
                        "thresholds, benchmark tariffs, the spread pairs."),
    ("barge/data/fetch.py", "Downloads each public series (USDA barge rates, forward quotes, price spreads, lock tonnage, "
                            "inspections, diesel; USGS / USACE / NWS river stages) and caches it in data/raw."),
    ("barge/data/panel.py", "Builds the weekly table. Each row is a Friday and holds only what was public by that Friday, "
                            "using each series' publication lag. This is what stops look-ahead."),
    ("barge/data/synthetic.py", "Offline fallback data, clearly labelled synthetic. Not used in the reported results."),
    ("barge/data/__init__.py", "Data package exports."),
    ("barge/data/__main__.py", "`python -m barge.data` rebuilds the panel and prints coverage."),
    ("barge/network.py", "Two networks. (1) Capacity: a min-cost-flow model of the river (9 nodes) that turns stage, ice "
                         "and restrictions into lost capacity and a shadow price. (2) Price: the forward-minus-spot slope "
                         "at every origin, pooled into a system move, a St. Louis gap and a dispersion."),
    ("barge/models.py", "Feature builder and every model: RandomWalk, SeasonalNaive, AR2, InteractionOLS, ForwardOLS, "
                        "NetworkOLS, RidgeAll, SpikeSlabBSTS, GBMTabular, Prophet."),
    ("barge/backtest.py", "The honest test harness: expanding walk-forward, leave-one-drought-out, skill scores, the "
                          "Diebold-Mariano significance test, and a point-in-time assertion."),
    ("barge/bridge.py", "Pricing bridge: converts freight to $/bushel and tests whether it forecasts the Gulf-minus-interior "
                        "cash price spread."),
    ("barge/viz.py", "All figures and this dashboard."),
    ("barge/__init__.py", "Package marker."),
    ("research/overfit_checks.py", "Overfitting audit: 200-draw placebo test, stability over time, sensitivity to design "
                                   "choices, other origins as targets, multiple-comparison correction."),
    ("research/try_money.py", "Tradability: does freight forecast futures, ETFs, stocks, basis or spreads; does the model "
                              "beat the forward quote; paper backtest of the two cash trades."),
    ("research/fetch_yahoo.py", "Downloads the daily futures / ETF / stock closes that try_money.py needs."),
    ("research/make_standalone.py", "Inlines plotly.js so the dashboard is a single file that works offline."),
    ("tests/test_data.py", "Checks the panel against the raw files: every value appears only after its publication lag."),
    ("tests/test_backtest.py", "Checks the walk-forward never trains on the future and the DM test is correct."),
    ("tests/test_models.py", "Checks each model fits, predicts, and ignores columns it should ignore."),
    ("tests/test_network.py", "Checks the capacity model is monotone in river stage and conserves flow."),
    ("tests/test_bridge.py", "Checks the freight-to-$/bushel conversion and the bridge timing."),
    ("tests/test_viz.py", "Checks every figure and the dashboard render."),
    ("tests/test_integration.py", "End-to-end run on a small sample."),
    ("data/processed/panel.parquet", "The built weekly panel, so the pipeline runs without downloading anything."),
    ("data/processed/sources.json", "Where every panel column came from."),
    ("data/raw/ams_price_spreads.csv", "USDA interior and Gulf cash bids, needed by try_money.py."),
]

_CODE_STEPS = [
    ("Set up", "python3.12 -m venv .venv\n.venv/bin/pip install -r requirements.txt",
     "Creates an isolated Python 3.12 environment with the exact package versions used here."),
    ("Run the pipeline", ".venv/bin/python run.py --refresh",
     "Downloads every public series, builds the weekly panel, backtests all models, applies the gates and writes "
     "reports/SUMMARY.md and reports/dashboard.html. About 12 minutes. Drop --refresh to use the bundled panel and skip "
     "the download; add --quick for a 2-minute version."),
    ("Run the tests", ".venv/bin/python -m pytest -q",
     "104 tests. The important ones compare the panel with the raw files to prove no value is used before it was "
     "published (they need the --refresh download first)."),
    ("Run the overfitting audit", "PYTHONPATH=. .venv/bin/python research/overfit_checks.py 200",
     "Placebo test, stability and sensitivity checks. About 10 minutes on a laptop. Writes reports/audit/*.csv."),
    ("Run the tradability tests", ".venv/bin/python research/fetch_yahoo.py\nPYTHONPATH=. .venv/bin/python research/try_money.py",
     "Fetches futures, ETF and stock closes, then tests what freight can and cannot forecast and backtests the two cash "
     "trades. Writes reports/audit/*.csv."),
    ("Rebuild the dashboard", ".venv/bin/python run.py\n.venv/bin/python research/make_standalone.py",
     "The second run picks up the audit tables for the Robustness & tradability tab. make_standalone.py produces "
     "reports/dashboard_standalone.html, the single file you can share."),
]

_CODE_FLOW = [
    ("1. Collect", "Public weekly data: barge rates (spot, 1-month and 3-month forward) for 7 river origins, river "
                   "stages and stage forecasts, lock tonnage, export inspections, diesel, and interior and Gulf grain bids."),
    ("2. Align in time", "Everything is placed on a Friday calendar using its real publication lag. A row only contains "
                         "what you could have known that Friday. The tests enforce this."),
    ("3. Build features", "River: stage, forecast minimum stage, restrictions. Market: recent rate changes, seasonality, "
                          "exports. Forward curve: log(forward / spot). Networks: lost capacity from the flow model, and "
                          "the forward slope pooled across origins."),
    ("4. Forecast", "The target is the change in the log St. Louis rate over the next 1, 2 or 4 weeks. Ten models, from "
                    "'no change' up to ridge, Bayesian variable selection and gradient boosting."),
    ("5. Test honestly", "Walk-forward: train on the past, predict the next 13 weeks, move on, from 2010 to today. "
                         "Leave-one-drought-out: hide each drought (2012, 2022, 2023, 2024) and predict it."),
    ("6. Apply the gates", "Phase 1: does river x exports beat the baselines? Phase 2: does a network model beat the "
                           "simple model, in more than one drought, and does that survive a multiple-comparison "
                           "correction and a split of the sample?"),
    ("7. Audit and price it", "Placebo features, sensitivity checks, then the question that matters for trading: which "
                              "prices does freight information actually help forecast."),
]

_CODE_TERMS = [
    ("Skill", "1 minus (model squared error / squared error of predicting no change). 0 = no better than assuming the "
              "rate stays put; 0.2 = 20% less squared error."),
    ("Walk-forward", "The model is only ever trained on data older than the week it predicts."),
    ("Diebold-Mariano (DM) p-value", "Chance of seeing a gap this large between two models' errors if they were really "
                                     "equally good. Below 0.05 is the usual bar."),
    ("Holm correction", "Inflates p-values to account for having run many comparisons, so one lucky result does not pass."),
    ("Forward slope", "log(forward quote / spot rate). Positive means the barge market expects rates to rise."),
    ("Placebo test", "Re-run with the feature shifted years in time. A real signal must beat almost all such fakes."),
    ("Spread", "Gulf export bid minus the interior elevator bid for the same grain, in $/bushel."),
    ("Basis", "Local cash price minus the nearby futures price."),
]


def _code_bundle(root: Path) -> tuple[bytes, list[dict]]:
    """Zip the files in CODE_FILES that exist under ``root``; returns (zip bytes, per-file info)."""
    import io
    import zipfile

    buf, info = io.BytesIO(), []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel, desc in CODE_FILES:
            f = Path(root) / rel
            if not f.is_file():
                continue
            data = f.read_bytes()
            zi = zipfile.ZipInfo(f"barge-freight/{rel}", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, data)
            text = None
            if f.suffix in (".py", ".md", ".txt"):
                text = data.decode("utf-8", errors="replace")
            info.append({"path": rel, "desc": desc, "bytes": len(data), "text": text,
                         "lines": text.count("\n") + 1 if text is not None else None})
    return buf.getvalue(), info


def _code_tab_html(root) -> str:
    import base64

    blob, info = _code_bundle(Path(root))
    if not info:
        return ""
    b64 = base64.b64encode(blob).decode("ascii")
    n_py = sum(1 for i in info if i["path"].endswith(".py"))
    n_lines = sum(i["lines"] or 0 for i in info if i["path"].endswith(".py"))
    esc = html.escape
    parts = [
        "<h2>Everything needed to recreate this dashboard</h2>"
        "<p class='lede'>One download holds all the code, the tests, the exact package versions and the built data "
        f"panel: {len(info)} files, {n_py} Python files, {n_lines:,} lines. All data is public (USDA, USGS, USACE, NWS, "
        "Yahoo) and is re-downloaded by the code; no accounts or keys are needed.</p>"
        f"<p><button class='dl' onclick='dlCode()'>Download all code (.zip, {len(blob) / 1e6:.1f} MB)</button> "
        "<span class='muted'>Unzips to a folder called barge-freight.</span></p>"
        f"<script type='application/octet-stream' id='codezip'>{b64}</script>"
        "<script>function dlCode(){var b=atob(document.getElementById('codezip').textContent),n=b.length,"
        "u=new Uint8Array(n);for(var i=0;i<n;i++)u[i]=b.charCodeAt(i);var a=document.createElement('a');"
        "a.href=URL.createObjectURL(new Blob([u],{type:'application/zip'}));a.download='barge-freight-code.zip';"
        "document.body.appendChild(a);a.click();a.remove();}"
        "function cp(el){navigator.clipboard&&navigator.clipboard.writeText(el.previousElementSibling.textContent);"
        "el.textContent='Copied';setTimeout(function(){el.textContent='Copy'},1200);}</script>",
        "<h2 style='margin-top:24px'>Recreate it in six steps</h2>"
        "<p class='lede'>Run these from inside the unzipped folder, on a Mac or Linux terminal with Python 3.12. On "
        "Windows replace <code>.venv/bin/</code> with <code>.venv\\Scripts\\</code>.</p><ol class='steps'>",
    ]
    for title, cmd, why in _CODE_STEPS:
        parts.append(f"<li><b>{esc(title)}</b><div class='cmd'><pre>{esc(cmd)}</pre>"
                     f"<button class='copy' onclick='cp(this)'>Copy</button></div><p>{esc(why)}</p></li>")
    parts.append("</ol><p class='muted'>Numbers will move slightly when you run this later, because new weeks of data "
                 "will have been published. Steps 4 and 5 are optional: without them the Robustness & tradability tab "
                 "is simply left out.</p>")
    parts.append("<h2 style='margin-top:24px'>How it works, in order</h2><p class='lede'>What the code does from raw "
                 "data to verdict.</p><table class='tbl'><tbody>"
                 + "".join(f"<tr><td><b>{esc(a)}</b></td><td style='white-space:normal'>{esc(b)}</td></tr>"
                           for a, b in _CODE_FLOW) + "</tbody></table>")
    parts.append("<h2 style='margin-top:24px'>Terms used across the dashboard</h2><table class='tbl'><tbody>"
                 + "".join(f"<tr><td><b>{esc(a)}</b></td><td style='white-space:normal'>{esc(b)}</td></tr>"
                           for a, b in _CODE_TERMS) + "</tbody></table>")
    parts.append("<h2 style='margin-top:24px'>Every file, and what it is for</h2><p class='lede'>Click a file to read "
                 "its source here. The same files are in the download.</p>")
    for i in info:
        size = f"{i['lines']:,} lines" if i["lines"] else f"{i['bytes'] / 1e3:,.0f} KB"
        head = (f"<summary><code>{esc(i['path'])}</code> <span class='muted'>{size}</span>"
                f"<div class='fdesc'>{esc(i['desc'])}</div></summary>")
        if i["text"] is not None:
            parts.append(f"<details class='src'>{head}<pre>{esc(i['text'])}</pre></details>")
        else:
            parts.append(f"<details class='src nosrc'>{head}<p class='muted'>Data file: included in the download, "
                         "not shown here.</p></details>")
    return "".join(parts)


def _leaderboard_html(results) -> str:
    df = normalize_results(results)
    if df.empty or "skill_vs_rw" not in df:
        return "<p class='muted'>No backtest results supplied.</p>"
    sens = _network_sensitive(df)
    # Models that cannot use net_* have identical arms: keep one row, labelled n/a.
    # NetworkOLS without net_* is ForwardOLS by construction: drop that row.
    keep = df["model"].isin(sens) | (df["network"] == "without network")
    keep &= ~((df["model"] == "NetworkOLS") & (df["network"] == "without network"))
    df = df[keep].copy()
    df.loc[~df["model"].isin(sens), "network"] = "n/a"
    df["cell"] = df.apply(lambda r: f"{_scheme_title(r['scheme'])} h={int(r['horizon'])}", axis=1)
    piv = df.pivot_table(index=["model", "network"], columns="cell", values="skill_vs_rw", aggfunc="mean")
    piv["Mean"] = piv.mean(axis=1)
    # RMSE / direction for ONE stated cell (mixing horizons mixes scales).
    ref_cell = "Walk-forward h=1"
    extra = {}
    for m in ("directional_acc", "rmse"):
        if m in df:
            extra[m] = df[df["cell"] == ref_cell].groupby(["model", "network"])[m].mean()
    piv = piv.sort_values("Mean", ascending=False)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in piv.columns)
    head += "".join(f"<th>{'Dir. acc.' if m == 'directional_acc' else 'RMSE'}<br><span class='muted'>"
                    f"{ref_cell}</span></th>" for m in extra)
    rows = []
    for (m, n), r in piv.iterrows():
        cells = []
        for v in r.values:
            if not np.isfinite(v):
                cells.append("<td>-</td>")
                continue
            a = min(abs(v) / 0.3, 1.0) * 0.55
            bg = f"rgba(42,120,214,{a:.2f})" if v > 0 else f"rgba(227,73,72,{a:.2f})"
            cells.append(f"<td class='num' style='background:{bg}'>{v:+.3f}</td>")
        for mname, ser in extra.items():
            v = ser.get((m, n), np.nan)
            cells.append(f"<td class='num'>{(f'{v:.0%}' if mname == 'directional_acc' else f'{v:.4f}') if np.isfinite(v) else '-'}</td>")
        sw = f"<span class='sw' style='background:{model_color(m)}'></span>"
        nb = ("<span class='tag net'>+ network</span>" if n == "with network" else
              "<span class='tag'>n/a (no network inputs)</span>" if n == "n/a" else "<span class='tag'>base</span>")
        rows.append(f"<tr><td>{sw}{html.escape(m)}</td><td>{nb}</td>{''.join(cells)}</tr>")
    return (f"<table class='tbl'><thead><tr><th>Model</th><th>Features</th>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
            "<p class='muted'>Skill vs random walk = 1 - MSE/MSE<sub>RW</sub>. Blue = beats the random walk; "
            "red = worse. RMSE and directional accuracy are for walk-forward h=1 only; directional accuracy is "
            "undefined ('-') for the random walk, which never predicts a move. NetworkOLS without network "
            "features is identical to ForwardOLS and is not repeated. ForwardOLS = InteractionOLS + the "
            "St. Louis forward slope (public market data, not a network output).</p>")


def _provenance_html(panel: pd.DataFrame) -> str:
    src = dict(getattr(panel, "attrs", {}).get("sources", {}) or {})
    cols = list(dict.fromkeys(list(src) + [c for c in panel.columns if c not in src]))
    rows = []
    for c in cols:
        s = str(src.get(c, "undocumented"))
        kind = s.split(":")[0].lower() if s else "undocumented"
        cls = {"real": "real", "synthetic": "synth", "proxy": "proxy", "model": "model",
               "derived": "derived"}.get(kind, "undoc")
        detail = s.split(":", 1)[1] if ":" in s else ""
        if c in panel:
            nn = panel[c].notna()
            cov = (f"{panel.index[nn.to_numpy()].min():%Y-%m-%d} → {panel.index[nn.to_numpy()].max():%Y-%m-%d}"
                   if nn.any() else "empty")
            pct = f"{nn.mean():.0%}"
        else:
            cov, pct = "not in panel", "-"
        if detail.startswith("http"):
            d = html.escape(detail)
            detail_html = f"<a href='{d}' target='_blank' rel='noopener'>{d[:80]}{'...' if len(d) > 80 else ''}</a>"
        else:
            detail_html = html.escape(detail)
        rows.append(f"<tr><td><code>{html.escape(c)}</code></td><td><span class='tag {cls}'>{html.escape(kind)}</span>"
                    f"</td><td>{detail_html}</td><td>{cov}</td><td class='num'>{pct}</td></tr>")
    counts: dict = {}
    for c in cols:
        k = str(src.get(c, "undocumented")).split(":")[0].lower() or "undocumented"
        counts[k] = counts.get(k, 0) + 1
    names = {"real": "real", "proxy": "proxy", "model": "network-model", "derived": "derived",
             "synthetic": "synthetic"}
    parts = [f"{counts.get(k, 0)} {v}" for k, v in names.items()]
    parts += [f"{v} {k}" for k, v in counts.items() if k not in names]
    return (f"<p>{len(cols)} columns: {', '.join(parts)}.</p>"
            "<table class='tbl'><thead><tr><th>Column</th><th>Kind</th><th>Source / method</th><th>Coverage</th>"
            f"<th>Non-null</th></tr></thead><tbody>{''.join(rows)}</tbody></table>")


def _kpis(panel: pd.DataFrame, results) -> list[tuple[str, str, str]]:
    k = []
    rate = _num(panel, _RATE_COL).dropna()
    if len(rate):
        last = rate.iloc[-1]
        pct = (rate.iloc[-260:] <= last).mean() if len(rate) else np.nan
        chg = rate.iloc[-1] - rate.iloc[-2] if len(rate) > 1 else np.nan
        k.append(("St. Louis rate", f"{last:.0f}%", f"{chg:+.0f} pts w/w | {pct:.0%} pctile (5y)"))
    st = _num(panel, "stage_st_louis").dropna()
    if len(st):
        c7 = _num(panel, "stage_chg_7d_st_louis").dropna()
        k.append(("St. Louis stage", f"{st.iloc[-1]:.1f} ft",
                  f"{c7.iloc[-1]:+.1f} ft over 7 days" if len(c7) else f"week of {st.index[-1]:%d %b %Y}"))
    fc = _num(panel, "fcst_min_stage_st_louis").dropna()
    if len(fc):
        thr = _stage_threshold()
        k.append(("14-day forecast min", f"{fc.iloc[-1]:.1f} ft",
                  f"{fc.iloc[-1] - thr:+.1f} ft vs low-water line"))
    if "fwd1_slope" in panel:
        fs = _num(panel, "fwd1_slope").dropna()
        if len(fs):
            k.append(("1-month forward vs spot", f"{np.exp(fs.iloc[-1]) - 1:+.0%}",
                      "St. Louis; the market's own expected move"))
    if "net_capacity_reduction" in panel:
        cr = _num(panel, "net_capacity_reduction").dropna()
        if len(cr):
            k.append(("Network capacity lost", f"{cr.iloc[-1]:.0%}", "min-cost-flow model, this week"))
    df = normalize_results(results) if results is not None else pd.DataFrame()
    if not df.empty and "skill_vs_rw" in df:
        d = df[df["model"] != "RandomWalk"]
        if len(d):
            best = d.groupby("model")["skill_vs_rw"].mean().sort_values(ascending=False)
            k.append(("Best model (mean skill)", f"{best.iloc[0]:+.3f}", f"{best.index[0]} vs random walk"))
            piv = d.pivot_table(index=["model", "horizon", "scheme"], columns="network", values="skill_vs_rw")
            if {"with network", "without network"} <= set(piv.columns):
                diff = (piv["with network"] - piv["without network"]).dropna()
                diff = diff[diff.abs() > 1e-12]
                k.append(("Network uplift", f"{diff.median():+.3f}", f"median skill change, {(diff > 0).mean():.0%} cells improve"))
    return k


_DASH_CSS = """
:root{--surface:#fcfcfb;--page:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;
--border:rgba(11,11,11,.10);--blue:#2a78d6;--orange:#eb6834;--crit:#d03b3b;--good:#0ca30c;color-scheme:light}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);
font:14px/1.5 -apple-system,system-ui,"Segoe UI",Helvetica,Arial,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:24px 16px 48px}
header h1{font-size:22px;margin:0 0 4px;letter-spacing:-.01em}header p{margin:0;color:var(--ink2)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:20px 0}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kpi .l{font-size:12px;color:var(--ink2)}.kpi .v{font-size:24px;font-weight:650;margin:2px 0}
.kpi .s{font-size:12px;color:var(--muted)}
nav{display:flex;gap:4px;flex-wrap:wrap;border-bottom:1px solid var(--grid);margin-bottom:16px;position:sticky;
top:0;background:var(--page);z-index:5;padding-top:6px}
nav button{font:inherit;background:none;border:0;border-bottom:2px solid transparent;padding:8px 12px;
color:var(--ink2);cursor:pointer}nav button[aria-selected=true]{color:var(--ink);border-color:var(--blue);font-weight:600}
nav button:hover{color:var(--ink)}
section{display:none;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px}
section.on{display:block}section h2{font-size:17px;margin:0 0 4px}section .lede{margin:0 0 12px;color:var(--ink2)}
.tbl{border-collapse:collapse;width:100%;font-size:13px}.tbl th,.tbl td{padding:6px 8px;border-bottom:1px solid var(--grid);
text-align:left;vertical-align:top}.tbl th{color:var(--ink2);font-weight:600;position:sticky;top:0;background:var(--surface)}
.tbl td.num{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow-x:auto}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:middle}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:999px;background:#f0efec;color:var(--ink2)}
.tag.net{background:#cde2fb;color:#104281}.tag.real{background:#d6f0d6;color:#006300}
.tag.synth{background:#fbd9d9;color:#8f1f1f}.tag.proxy{background:#fdecc8;color:#7a5200}.tag.undoc{background:#eee;color:#555}
.tag.model{background:#e3defa;color:#3b2c99}.tag.derived{background:#dff3ee;color:#0b6650}
.dl{font:inherit;font-weight:600;padding:9px 16px;border-radius:8px;border:1px solid #184f95;background:#2a78d6;color:#fff;cursor:pointer}.dl:hover{background:#184f95}.steps{padding-left:22px}.steps li{margin:0 0 14px}.steps p{margin:6px 0 0;color:var(--ink2)}.cmd{position:relative;margin-top:6px}.cmd pre,.src pre{background:#f0efec;border:1px solid var(--grid);border-radius:8px;padding:10px 12px;margin:0;overflow-x:auto;font:12px/1.5 ui-monospace,Menlo,Consolas,monospace}.copy{position:absolute;top:6px;right:6px;font:11px inherit;padding:2px 8px;border:1px solid var(--axis);border-radius:6px;background:var(--surface);cursor:pointer}.src{border-bottom:1px solid var(--grid);padding:8px 0}.src summary{cursor:pointer}.src pre{margin-top:8px;max-height:480px;overflow:auto}.fdesc{color:var(--ink2);margin:2px 0 0 18px}
.muted{color:var(--muted);font-size:12px}.netsum{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-bottom:8px}
.netsum div{border:1px solid var(--grid);border-radius:8px;padding:8px 10px;font-size:13px}
.tbl td:first-child,.tbl td:nth-child(2){white-space:nowrap}
footer{margin-top:20px;color:var(--muted);font-size:12px}a{color:var(--blue)}
"""

_DASH_JS = """
(function(){const bs=[...document.querySelectorAll('nav button')];
function show(id){bs.forEach(b=>b.setAttribute('aria-selected',b.dataset.t===id));
document.querySelectorAll('section').forEach(s=>{s.classList.toggle('on',s.id===id);
if(s.id===id&&window.Plotly){s.querySelectorAll('.js-plotly-plot').forEach(p=>Plotly.Plots.resize(p));}});
try{history.replaceState(null,'','#'+id)}catch(e){}}
bs.forEach(b=>b.addEventListener('click',()=>show(b.dataset.t)));
const h=(location.hash||'').slice(1);show(bs.some(b=>b.dataset.t===h)?h:bs[0].dataset.t);})();
"""


def build_dashboard(panel: pd.DataFrame, results=None, preds: Mapping | None = None,
                    network_examples: Mapping | None = None, out="reports/dashboard.html",
                    inclusion_probs=None, title: str = "Mississippi grain barge freight - forecast dashboard",
                    horizon: int = 1, bridge: Mapping | None = None, audit: Mapping | None = None,
                    code_root=None) -> str:
    """Single self-contained plotly HTML (plotly.js from CDN) with tabs:
    Overview (KPIs + interactive rate/stage chart with range slider), Network,
    Leaderboard, Forecasts, Inclusion, Data provenance.

    ``preds``: model name -> DataFrame[pred, actual, fold].
    ``network_examples``: label -> DiGraph | panel row (Series) |
    {'graph': G, 'features': dict} | {'row': Series}.
    ``inclusion_probs``: pd.Series (or taken from ``results['inclusion_probs']``)."""
    import plotly.io as pio

    if inclusion_probs is None and isinstance(results, Mapping):
        inclusion_probs = results.get("inclusion_probs")
    if preds is None and isinstance(results, Mapping):
        preds = results.get("preds") or results.get("predictions")

    def div(fig):
        return pio.to_html(fig, include_plotlyjs=False, full_html=False, default_width="100%",
                           config={"displaylogo": False, "responsive": True})

    tabs: list[tuple[str, str, str]] = []
    # Overview
    kp = _kpis(panel, results)
    kpi_html = "".join(f"<div class='kpi'><div class='l'>{html.escape(a)}</div><div class='v'>{html.escape(b)}</div>"
                       f"<div class='s'>{html.escape(c)}</div></div>" for a, b, c in kp)
    ov = ("<h2>Rates rise when the river falls</h2><p class='lede'>Weekly St. Louis rate and river stage. "
          "Amber bands are the drought test windows; drag the slider or use the range buttons to zoom.</p>"
          + div(_fig_rate_stage(panel)))
    tabs.append(("overview", "Overview", ov))
    # Network
    if network_examples:
        try:
            nf, summ = _fig_networks(network_examples)
        except Exception as exc:  # pragma: no cover - defensive
            nf, summ = None, []
            net_err = html.escape(repr(exc))
        else:
            net_err = ""
        if nf is not None:
            cards = []
            for lab, nb, un, feats in summ:
                bits = [f"<b>{html.escape(str(lab))}</b>", f"binding edges: {nb}"]
                if un is not None and np.isfinite(un):
                    bits.append(f"unshipped: {_fmt_big(un)} t")
                for k_, fmt in (("capacity_reduction", "{:.0%}"), ("shadow_price", "${:.2f}/t"),
                                ("min_cost_shock", "{:+.2f} $/t")):
                    if k_ in feats and feats[k_] is not None and np.isfinite(feats[k_]):
                        bits.append(f"{k_.replace('_', ' ')}: {fmt.format(feats[k_])}")
                cards.append("<div>" + "<br>".join(bits) + "</div>")
            body = ("<h2>Low water turns river segments into bottlenecks</h2><p class='lede'>Min-cost flow of "
                    "grain to the Gulf. Line width = capacity, colour = utilization, red halo = binding edge. "
                    "Hover a segment midpoint for numbers.</p>"
                    f"<div class='netsum'>{''.join(cards)}</div>" + div(nf))
        else:
            body = f"<p class='muted'>Network examples could not be rendered. {net_err}</p>"
        tabs.append(("network", "Network", body))
    # Forward curve / price network / pricing bridge
    if bridge:
        try:
            btab = _bridge_tab_html(panel, bridge, div)
        except Exception as exc:  # pragma: no cover - defensive
            btab = f"<p class='muted'>Bridge figures could not be rendered. {html.escape(repr(exc))}</p>"
        if btab:
            tabs.append(("bridge", "Forward curve & price bridge", btab))
    if audit and any(k != "verdict" for k in audit):
        try:
            atab = _audit_tab_html(audit, div)
        except Exception as exc:  # pragma: no cover - defensive
            atab = f"<p class='muted'>Audit figures could not be rendered. {html.escape(repr(exc))}</p>"
        tabs.append(("audit", "Robustness & tradability", atab))
    # Leaderboard
    if results is not None:
        tabs.append(("leaderboard", "Model leaderboard",
                     "<h2>Which models beat the random walk?</h2><p class='lede'>Out-of-sample skill by model, "
                     "with and without network features, per horizon and validation scheme.</p>"
                     f"<div class='scroll'>{_leaderboard_html(results)}</div>"))
    # Forecasts
    if preds:
        tabs.append(("forecasts", "Forecast vs actual",
                     f"<h2>Leave-one-drought-out, {horizon}-week horizon</h2><p class='lede'>Predicted vs actual "
                     f"{horizon}-week change in log rate; one panel per held-out drought (each trained without "
                     "it). RidgeAll (the best model, uses the price network), NetworkOLS and ForwardOLS are shown; the "
                     "weaker models start hidden - click legend entries to toggle.</p>"
                     + div(_fig_forecasts(preds, horizon=horizon))))
    if inclusion_probs is not None and len(pd.Series(inclusion_probs)):
        tabs.append(("inclusion", "BSTS inclusion",
                     "<h2>What the Bayesian model keeps</h2><p class='lede'>Spike-and-slab posterior inclusion "
                     "probabilities. Orange = network features. Dashed line = 0.5 (median-probability model).</p>"
                     + div(_fig_inclusion(inclusion_probs))))
    if code_root is not None:
        try:
            ctab = _code_tab_html(code_root)
        except Exception as exc:  # pragma: no cover - defensive
            ctab = f"<p class='muted'>Code bundle could not be built. {html.escape(repr(exc))}</p>"
        if ctab:
            tabs.append(("code", "Code & how to recreate", ctab))
    tabs.append(("provenance", "Data provenance",
                 "<h2>Where every column comes from</h2><p class='lede'>From <code>panel.attrs['sources']</code>. "
                 "Every value in week t was public by Friday t (point-in-time).</p>"
                 f"<div class='scroll'>{_provenance_html(panel)}</div>"))

    import plotly

    pv = getattr(plotly, "__version__", "")
    try:
        from plotly.offline import get_plotlyjs_version

        pjs = get_plotlyjs_version()
    except Exception:  # pragma: no cover
        pjs = "2.35.2"
    nav = "".join(f"<button data-t='{tid}' role='tab'>{html.escape(lbl)}</button>" for tid, lbl, _ in tabs)
    secs = "".join(f"<section id='{tid}' role='tabpanel'>{body}</section>" for tid, _, body in tabs)
    idx = panel.index
    span = f"{idx.min():%d %b %Y} – {idx.max():%d %b %Y}" if len(idx) else ""
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Barge Freight Dashboard</title>
<script src="https://cdn.plot.ly/plotly-{pjs}.min.js" charset="utf-8"></script>
<style>{_DASH_CSS}</style></head><body><div class="wrap">
<header><h1>{html.escape(title)}</h1><p>USDA AMS downbound grain barge rates, 1-2 week ahead forecasts from river
conditions, the barge forward curve read across the origin network, and a min-cost-flow capacity model. Data {span}.</p></header>
<div class="kpis">{kpi_html}</div>
<nav role="tablist">{nav}</nav>{secs}
<footer>{html.escape(_footer_text(panel, list(panel.columns)))}<br>Generated by barge.viz (plotly {html.escape(pv)}).</footer>
</div><script>{_DASH_JS}</script></body></html>"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return str(out)


# --------------------------------------------------------------------------- #
# Convenience: render everything                                               #
# --------------------------------------------------------------------------- #
def _pick_rows(panel: pd.DataFrame):
    """Pick a representative normal-water week and the worst low-water week."""
    col = "fcst_min_stage_st_louis" if "fcst_min_stage_st_louis" in panel else "stage_st_louis"
    s = _num(panel, col)
    ice = _num(panel, "ice_closure").fillna(0)
    s_ok = s[(ice == 0)].dropna()
    if s_ok.empty:
        return None, None
    drought = panel.loc[s_ok.idxmin()]
    med = s_ok.median()
    normal = panel.loc[(s_ok - med).abs().idxmin()]
    return normal, drought


def render_all(panel: pd.DataFrame, results=None, preds: Mapping | None = None,
               inclusion_probs=None, out_dir="reports/figures", dashboard="reports/dashboard.html",
               horizon: int = 1, normal_week=None, drought_week=None, bridge: Mapping | None = None,
               audit: Mapping | None = None, code_root=None) -> dict[str, str]:
    """Render every figure that the supplied inputs allow; returns name -> path.
    Failures of individual plots are recorded as ``'ERROR: ...'`` instead of
    raising, so one broken upstream module does not block the rest."""
    out_dir = Path(out_dir)
    paths: dict[str, str] = {}

    def run(name, fn, *a, **kw):
        try:
            paths[name] = fn(*a, **kw)
        except Exception as exc:
            paths[name] = f"ERROR: {exc!r}"

    run("rates_vs_stage", plot_rates_vs_stage, panel, out_dir / "rates_vs_stage.png")
    run("stage_rate_scatter", plot_stage_rate_scatter, panel, out_dir / "stage_rate_scatter.png")
    run("feature_heatmap", plot_feature_heatmap, panel, out_dir / "feature_heatmap.png")
    run("capacity_curve", plot_capacity_curve, out_dir / "capacity_curve.png")
    normal, drought = _pick_rows(panel)
    # explicit example weeks (e.g. the Oct-2022 rate peak) override the automatic pick,
    # which takes the single lowest-stage week and can be a fully closed river
    if normal_week is not None:
        normal = panel.loc[pd.Timestamp(normal_week)]
    if drought_week is not None:
        drought = panel.loc[pd.Timestamp(drought_week)]
    net_examples = None
    if normal is not None:
        run("network_comparison", plot_network_comparison, normal, drought, out_dir / "network_comparison.png")
        net_examples = {f"Normal ({normal.name:%b %Y})": {"row": normal},
                        f"Low water ({drought.name:%b %Y})": {"row": drought}}
        try:
            from barge.network import build_graph  # type: ignore

            run("network_drought", plot_network, build_graph(drought), out_dir / "network_drought.png",
                f"Barge network in the week of {drought.name:%d %b %Y}")
        except Exception as exc:
            paths["network_drought"] = f"ERROR: {exc!r}"
    if results is not None:
        run("skill", plot_skill, results, out_dir / "skill.png")
    if preds:
        rates = _num(panel, _RATE_COL)
        run("forecasts", plot_forecasts, preds, out_dir / "forecasts.png", rates=rates, horizon=horizon)
    if inclusion_probs is not None:
        run("inclusion", plot_inclusion, inclusion_probs, out_dir / "inclusion.png")
    run("dashboard", build_dashboard, panel, results, preds, net_examples, dashboard,
        inclusion_probs=inclusion_probs, horizon=horizon, bridge=bridge, audit=audit, code_root=code_root)
    return paths
