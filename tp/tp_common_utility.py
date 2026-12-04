#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Common plotting and utility helpers shared by Total Protein TMT and Total Protein LFQ apps.

Keep app-specific statistical engines in their own launchers. This module is for
shared UI/download helpers, group label helpers, and reusable MA/volcano plots.
"""

import re
import uuid
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import figure_style
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt

try:
    from adjustText import adjust_text
    HAS_ADJUST_TEXT = True
except Exception:
    HAS_ADJUST_TEXT = False



# =============================================================================
# Hosted-safe download mode helpers
# =============================================================================
# The y axis the glycopeptide box plots use, and now the protein box plots too:
# zero at the bottom, 100 for the highest sample, and room above the data for a
# significance bar.
RELATIVE_ABUNDANCE_LIMITS = (0.0, 120.0)
RELATIVE_ABUNDANCE_TICKS = [0, 20, 40, 60, 80, 100]
RELATIVE_ABUNDANCE_LABEL = "Relative Abundance (%)"


def to_relative_abundance(values, is_log2: bool):
    """
    Rescale abundances so the highest one is 100 and everything else is its
    share of that, which is how the glycopeptide box plots are drawn.

    is_log2 must say whether the values are on a log2 scale, because a
    percentage of a logarithm is not a percentage of anything. On log2 data an
    eight-fold difference is three units, and dividing three by the largest log
    value describes no quantity at all. Log2 values are raised back to a linear
    scale first, then scaled, so the percentages mean what they appear to mean.
    Both proteome apps log2 by default, so this matters in the usual case.

    Returns the rescaled values, or None when there is nothing positive to scale
    against, so the caller can leave the plot on its original scale.
    """
    series = pd.Series(values, dtype="float64")

    linear = np.power(2.0, series) if is_log2 else series
    linear = linear.where(np.isfinite(linear))

    peak = linear.max()
    if not np.isfinite(peak) or peak <= 0:
        return None

    return linear / float(peak) * 100.0


def tp_values_are_log2() -> bool:
    """
    Whether the processed matrix is on a log2 scale.

    Both proteome apps offer a log2 step that is on by default, under a
    different session key in each.
    """
    for key in ("tp_pre_log2", "pre_log2"):
        if key in st.session_state:
            return bool(st.session_state[key])

    return True


def style_relative_abundance_axis(ax, show_ylabel: bool = True):
    """Zero at the bottom, 100 for the highest sample, ticks every 20."""
    ax.set_ylim(*RELATIVE_ABUNDANCE_LIMITS)
    ax.set_yticks(RELATIVE_ABUNDANCE_TICKS)
    ax.set_ylabel(
        RELATIVE_ABUNDANCE_LABEL if show_ylabel else "",
        fontweight=figure_style.LABEL_WEIGHT,
        fontsize=figure_style.AXIS_LABEL,
    )


def _tp_env_to_bool(value):
    if value is None:
        return None
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on", "hosted", "connect"}:
        return True
    if value in {"0", "false", "no", "n", "off", "local", "standalone"}:
        return False
    return None


def is_hosted_mode() -> bool:
    """True when the app is not running on the user's own computer.

    Delegates so every download button in the project answers this the same way.
    See download_utility.is_hosted_mode.
    """
    from download_utility import is_hosted_mode as _shared

    return _shared()


def get_save_mode() -> str:
    """How downloads should be delivered: dialog, browser, local or hybrid.

    Delegates so every download button in the project answers this the same way.
    See download_utility.get_save_mode.
    """
    from download_utility import get_save_mode as _shared

    return _shared()


# -----------------------------------------------------------------------------
# General helpers
# -----------------------------------------------------------------------------
def df_is_nonempty(df) -> bool:
    return isinstance(df, pd.DataFrame) and not df.empty


def safe_filename(filename: str) -> str:
    """Clean filename for Streamlit/browser or desktop app downloads."""
    filename = str(filename).strip()
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", filename)
    filename = filename.strip("_")
    return filename or "downloaded_file"


def get_downloads_dir() -> Path:
    """The folder a direct save writes to on this computer.

    Delegates so every direct save resolves its destination the same way, and so
    none can write to a server. See download_utility._get_downloads_dir.
    """
    from download_utility import _get_downloads_dir as _shared

    return _shared()


def save_bytes_to_downloads(data, filename: str) -> Path:
    """
    Save bytes directly to local Downloads in standalone mode.

    In hosted/RConnect mode, this renders a browser download button instead
    of writing to the Connect server/container.
    """
    filename = safe_filename(filename)

    if isinstance(data, BytesIO):
        data = data.getvalue()
    if isinstance(data, str):
        data = data.encode("utf-8")
    if not isinstance(data, (bytes, bytearray)):
        data = bytes(data)

    if is_hosted_mode():
        st.download_button(
            label=f"Download {filename}",
            data=data,
            file_name=filename,
            mime="application/octet-stream",
            key=f"hosted_download_{filename}_{uuid.uuid4().hex[:8]}",
            width="stretch",
        )
        st.info("Hosted mode detected: use the browser download button above. Direct server-side saving is disabled.")
        return Path(f"browser_download_ready/{filename}")

    outdir = get_downloads_dir()
    outpath = outdir / filename

    original_outpath = outpath
    counter = 1
    while outpath.exists():
        outpath = original_outpath.with_name(
            f"{original_outpath.stem}_{counter}{original_outpath.suffix}"
        )
        counter += 1

    outpath.write_bytes(data)
    return outpath


def figure_to_bytes(fig, fmt: str, dpi: int = 300) -> bytes:
    """Convert a matplotlib figure to bytes."""
    buf = BytesIO()
    fmt = fmt.lower()
    if fmt == "pdf":
        fig.savefig(buf, format="pdf", bbox_inches="tight")
    elif fmt == "svg":
        fig.savefig(buf, format="svg", bbox_inches="tight")
    else:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def add_figure_download_buttons_common(
    fig,
    base_filename: str,
    key_suffix: str = "",
    include_pdf: bool = True,
    save_to_downloads: bool = False,
):
    """
    Shared figure export buttons.

    save_to_downloads=False:
        browser-native st.download_button, useful for web Streamlit.
    save_to_downloads=True:
        desktop-app style save-to-Downloads buttons, useful for packaged apps.
    """
    if fig is None:
        return

    if not key_suffix:
        key_suffix = str(uuid.uuid4())[:8]

    base_filename = safe_filename(base_filename)
    png_bytes = figure_to_bytes(fig, "png")
    svg_bytes = figure_to_bytes(fig, "svg")
    pdf_bytes = figure_to_bytes(fig, "pdf") if include_pdf else None

    cols = st.columns(3 if include_pdf else 2)

    def _button(label, data, filename, mime, key, help_text):
        # Hosted/RConnect must always use browser download; direct save would write to server.
        if save_to_downloads and not is_hosted_mode():
            clicked = st.button(label, key=key, width="stretch", help=help_text)
            if clicked:
                try:
                    outpath = save_bytes_to_downloads(data, filename)
                    st.success(f"Saved {filename} to: {outpath}")
                except Exception as e:
                    st.error(f"Could not save {filename}: {e}")
        else:
            clicked = st.download_button(
                label=label,
                data=data,
                file_name=filename,
                mime=mime,
                key=key,
                width="stretch",
                help=help_text,
            )
            if clicked:
                st.success(f"Downloaded {filename}")

    with cols[0]:
        _button(
            "Download PNG",
            png_bytes,
            f"{base_filename}.png",
            "image/png",
            f"save_png_{base_filename}_{key_suffix}",
            "Save PNG file.",
        )

    with cols[1]:
        _button(
            "Download SVG",
            svg_bytes,
            f"{base_filename}.svg",
            "image/svg+xml",
            f"save_svg_{base_filename}_{key_suffix}",
            "Save SVG file.",
        )

    if include_pdf:
        with cols[2]:
            _button(
                "Download PDF",
                pdf_bytes,
                f"{base_filename}.pdf",
                "application/pdf",
                f"save_pdf_{base_filename}_{key_suffix}",
                "Save PDF file.",
            )


def add_plotly_html_download_button_common(
    fig,
    base_filename: str,
    key_suffix: str = "",
    save_to_downloads: bool = False,
):
    """Shared Plotly HTML export button."""
    if fig is None:
        return

    if not key_suffix:
        key_suffix = str(uuid.uuid4())[:8]

    base_filename = safe_filename(base_filename)

    try:
        html_bytes = fig.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8")
    except Exception as e:
        st.warning(f"Could not prepare interactive HTML export: {e}")
        return

    filename = f"{base_filename}.html"
    key = f"save_html_{base_filename}_{key_suffix}"

    if save_to_downloads and not is_hosted_mode():
        if st.button(
            "Download Interactive HTML",
            key=key,
            width="stretch",
            help="Save the interactive Plotly figure to your local Downloads folder.",
        ):
            try:
                outpath = save_bytes_to_downloads(html_bytes, filename)
                st.success(f"Saved HTML to: {outpath}")
            except Exception as e:
                st.error(f"Could not save HTML: {e}")
    else:
        clicked = st.download_button(
            label="Download Interactive HTML",
            data=html_bytes,
            file_name=filename,
            mime="text/html",
            key=key,
            width="stretch",
        )
        if clicked:
            st.success(f"Downloaded {filename}")


# -----------------------------------------------------------------------------
# Shared data / group helpers
# -----------------------------------------------------------------------------
def add_gene_id_and_row_id(
    raw_df: pd.DataFrame,
    accession_candidates: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Add GeneID and RowID using the same logic used by both Total Protein apps.
    """
    raw_df = raw_df.copy()
    accession_candidates = accession_candidates or [
        "Accession",
        "Master Protein Accessions",
        "Protein ID",
        "Protein.IDs",
    ]

    gene_col_match = next((c for c in raw_df.columns if re.search(r"(?i)^gene", str(c))), None)

    if gene_col_match:
        raw_df["GeneID"] = raw_df[gene_col_match]
    elif "Description" in raw_df.columns:
        raw_df["GeneID"] = raw_df["Description"].apply(
            lambda x: re.search(r"GN=([\w\-]+)", str(x)).group(1)
            if pd.notna(x) and re.search(r"GN=([\w\-]+)", str(x))
            else None
        )

    accession_col = next((c for c in accession_candidates if c in raw_df.columns), None)

    if "GeneID" in raw_df.columns and accession_col:
        raw_df["RowID"] = raw_df["GeneID"].astype(str) + "_" + raw_df[accession_col].astype(str)
    elif "GeneID" in raw_df.columns:
        raw_df["RowID"] = raw_df["GeneID"].astype(str)
    elif accession_col:
        raw_df["RowID"] = raw_df[accession_col].astype(str)
    else:
        raw_df["RowID"] = "Feature_" + raw_df.index.astype(str)

    return raw_df


def make_pretty_sample_labels(sample_cols: list, clean_func: Callable[[str], str]) -> dict:
    """Create unique display labels from raw sample column names."""
    pretty_labels = {}
    used_labels = set()

    for col in sample_cols:
        base_label = clean_func(col)
        if base_label in used_labels:
            i = 2
            new_label = f"{base_label} [{i}]"
            while new_label in used_labels:
                i += 1
                new_label = f"{base_label} [{i}]"
            base_label = new_label

        used_labels.add(base_label)
        pretty_labels[col] = base_label

    return pretty_labels


def get_pairwise_group_labels_common(
    ss,
    default_control: str = "Control",
    default_test: str = "Test",
) -> tuple[str, str]:
    """Return control/test labels using the selected global reference group."""
    # The pair that was actually tested (set when a pairwise test runs). Without
    # this, a 3-group study tested as B vs C was labelled "A vs B" in the plots.
    pair = ss.get("diff_pair_labels")
    if isinstance(pair, (tuple, list)) and len(pair) == 2 and all(pair):
        return str(pair[0]), str(pair[1])
    labels = ss.get("global_group_labels", []) or []
    control_idx = ss.get("global_control_group_idx", 0)

    if not labels:
        return default_control, default_test

    if control_idx >= len(labels):
        control_idx = 0

    control_label = labels[control_idx]
    test_candidates = [i for i in range(len(labels)) if i != control_idx]
    test_idx = test_candidates[0] if test_candidates else control_idx
    test_label = labels[test_idx]

    return control_label, test_label


def make_pairwise_sig_mask_common(
    res: pd.DataFrame,
    metric: str,
    alpha_thr: float,
    fc_thresh: float,
) -> pd.Series:
    """Create the same pairwise significance mask used across plots."""
    return (res[metric] <= alpha_thr) & (res["log2FC"].abs() >= fc_thresh)


# -----------------------------------------------------------------------------
# Shared MA / Volcano plots
# -----------------------------------------------------------------------------
def _prepare_volcano_df(res: pd.DataFrame, metric: str) -> pd.DataFrame:
    plot_df = res.copy()
    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    plot_df["log2FC"] = pd.to_numeric(plot_df["log2FC"], errors="coerce")
    plot_df = plot_df.dropna(subset=["log2FC", metric]).copy()
    plot_df["-log10(metric)"] = -np.log10(plot_df[metric].clip(lower=1e-300))
    return plot_df


def create_static_volcano_plot_common(
    res: pd.DataFrame,
    gene_col_name: Optional[str],
    metric: str,
    alpha_thr: float,
    fc_thresh: float,
    top_n_annot: int = 0,
    control_label: str = "Control",
    test_label: str = "Test",
    show_fc_lines: bool = False,
    show_title: bool = False,
    top_mode: str = "up-down",
):
    """Create a reusable static volcano plot for Total Protein TMT and LFQ."""
    plot_df = _prepare_volcano_df(res, metric)

    mask_up = (plot_df[metric] <= alpha_thr) & (plot_df["log2FC"] >= fc_thresh)
    mask_dn = (plot_df[metric] <= alpha_thr) & (plot_df["log2FC"] <= -fc_thresh)
    mask_sig = mask_up | mask_dn
    mask_ns = ~mask_sig

    # Sized as the glyco app sizes its volcano: wide enough for the gene labels
    # and taller as more are asked for, instead of a fixed canvas that crowds
    # them together.
    fig, ax = plt.subplots(figsize=(14.5, 8.5 + 0.14 * max(0, int(top_n_annot))))

    ax.scatter(
        plot_df.loc[mask_ns, "log2FC"],
        plot_df.loc[mask_ns, "-log10(metric)"],
        color="#bdbdbd",
        alpha=0.55,
        s=18,
        label="Not Significant",
    )
    ax.scatter(
        plot_df.loc[mask_up, "log2FC"],
        plot_df.loc[mask_up, "-log10(metric)"],
        color="#d62728",
        alpha=0.85,
        s=24,
        label="Up regulated",
    )
    ax.scatter(
        plot_df.loc[mask_dn, "log2FC"],
        plot_df.loc[mask_dn, "-log10(metric)"],
        color="#1f77b4",
        alpha=0.85,
        s=24,
        label="Down regulated",
    )

    ax.axhline(-np.log10(alpha_thr), color="black", linestyle="--", linewidth=1)
    if show_fc_lines:
        ax.axvline(fc_thresh, color="black", linestyle="--", linewidth=1)
        ax.axvline(-fc_thresh, color="black", linestyle="--", linewidth=1)

    # Labels placed as the glyco app places them: on an arc around the point
    # cloud, paired to the nearest free anchor so the leader lines do not cross,
    # and nudged apart so two labels cannot overlap. The previous version put
    # each label beside its own point, which piled them on top of each other and
    # over the legend whenever the top hits sat close together.
    if top_n_annot and top_n_annot > 0 and gene_col_name and gene_col_name in plot_df.columns:
        hits = figure_style.select_top_hits(
            plot_df, metric, "log2FC", alpha_thr, fc_thresh,
            int(top_n_annot), top_mode)
        hits = hits[hits[gene_col_name].astype(str).str.strip().str.lower().ne("nan")]
        hits = hits[hits[gene_col_name].astype(str).str.strip().ne("")]

        if not hits.empty:
            left, right, x_lo, x_hi, y_hi = figure_style.fan_anchors(
                hits, plot_df, "log2FC", "-log10(metric)", alpha_thr, int(top_n_annot))

            spacing = max(y_hi - float(plot_df["-log10(metric)"].min()), 1.0) * 0.045
            for side, align in ((left, "right"), (right, "left")):
                for row, anchor in side:
                    point = (float(row["log2FC"]), float(row["-log10(metric)"]))
                    text_y = figure_style.draw_leader(ax, point, anchor, spacing)
                    ax.text(
                        anchor[0], text_y, str(row[gene_col_name]).strip(),
                        fontsize=figure_style.ANNOTATION, fontweight="bold",
                        color="black", ha=align, va="bottom", zorder=6,
                    )

            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(0, y_hi)

    if show_title:
        ax.set_title(
            f"Volcano Plot ({metric} < {alpha_thr}, |log$_2$FC| > {fc_thresh})",
            fontsize=figure_style.PANEL_TITLE,
            fontweight="bold",
        )

    ax.set_xlabel(
        fr"log$_2$ fold-change ({test_label}/{control_label})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel(
        fr"$-$log$_{{10}}$ ({metric})",
        fontsize=12,
        fontweight="bold",
    )

    ax.grid(False)
    figure_style.style_axes(ax)
    ax.legend(frameon=False, fontsize=figure_style.LEGEND, loc="upper right")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    return fig


def create_interactive_volcano_plot_common(
    res: pd.DataFrame,
    sig_mask: pd.Series,
    gene_col_name: Optional[str],
    metric: str,
    alpha_thr: float,
    fc_thresh: float,
    control_label: str,
    test_label: str,
    show_fc_lines: bool = True,
):
    """Create a reusable interactive Plotly volcano plot."""
    plot_df = res.copy()
    plot_df["-log10(p)"] = -np.log10(
        pd.to_numeric(plot_df[metric], errors="coerce").clip(lower=1e-10)
    )
    plot_df["Sig"] = np.where(sig_mask, "Significant", "NS")

    x_axis_label = f"log<sub>2</sub> fold-change ({test_label}/{control_label})"
    y_axis_label = f"-log<sub>10</sub>({metric})"

    fig = px.scatter(
        plot_df,
        x="log2FC",
        y="-log10(p)",
        color="Sig",
        hover_data=[gene_col_name] if gene_col_name else [],
        color_discrete_map={"Significant": "#d62728", "NS": "#a9a9a9"},
        labels={"log2FC": x_axis_label, "-log10(p)": y_axis_label, "Sig": "Status"},
    )

    fig.add_hline(y=-np.log10(alpha_thr), line_dash="dash", line_color="black")
    if show_fc_lines:
        fig.add_vline(x=fc_thresh, line_dash="dash", line_color="black")
        fig.add_vline(x=-fc_thresh, line_dash="dash", line_color="black")

    fig.update_xaxes(title_text=x_axis_label, showgrid=False, zeroline=False)
    fig.update_yaxes(title_text=y_axis_label, showgrid=False, zeroline=False)
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=30, l=20, r=20, b=20),
        font=dict(size=12),
    )
    return fig


def _prepare_ma_df(res: pd.DataFrame, metric: str, mean_cols: list) -> pd.DataFrame:
    plot_df = res.copy()
    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    plot_df["log2FC"] = pd.to_numeric(plot_df["log2FC"], errors="coerce")

    for c in mean_cols:
        plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")

    plot_df["Average_Intensity"] = plot_df[mean_cols].mean(axis=1)
    plot_df = plot_df.dropna(subset=["Average_Intensity", "log2FC", metric]).copy()
    return plot_df


def create_static_ma_plot_common(
    res: pd.DataFrame,
    gene_col_name: Optional[str],
    metric: str,
    alpha_thr: float,
    fc_thresh: float,
    mean_cols: list,
    top_n_annot: int = 0,
    control_label: str = "Control",
    test_label: str = "Test",
    show_title: bool = False,
    top_mode: str = "up-down",
):
    """Create a reusable static MA plot for Total Protein TMT and LFQ."""
    plot_df = _prepare_ma_df(res, metric, mean_cols)
    sig_mask = (plot_df[metric] <= alpha_thr) & (plot_df["log2FC"].abs() >= fc_thresh)

    fig, ax = plt.subplots(figsize=(10.5, 7.0))

    ax.scatter(
        plot_df.loc[~sig_mask, "Average_Intensity"],
        plot_df.loc[~sig_mask, "log2FC"],
        alpha=0.35,
        color="#a9a9a9",
        s=20,
        label="Not Significant",
    )
    ax.scatter(
        plot_df.loc[sig_mask, "Average_Intensity"],
        plot_df.loc[sig_mask, "log2FC"],
        alpha=0.85,
        color="#d62728",
        s=24,
        label="Significant",
    )

    ax.axhline(0, color="black", lw=1)
    ax.axhline(fc_thresh, color="gray", linestyle="--", linewidth=0.9)
    ax.axhline(-fc_thresh, color="gray", linestyle="--", linewidth=0.9)

    if top_n_annot > 0 and gene_col_name and gene_col_name in plot_df.columns:
        # The same choosing the volcano does. Sorting on the metric and taking
        # the head, which is what this used to do, fills the labels with
        # whichever direction happens to carry the smallest p-values: on a
        # comparison with a strong up signal every label landed above the line
        # and the down side went unnamed.
        annot_df = figure_style.select_top_hits(
            plot_df, metric, "log2FC", alpha_thr, fc_thresh,
            int(top_n_annot), top_mode)
        texts = []

        for _, row in annot_df.iterrows():
            label = str(row.get(gene_col_name, "")).strip()
            if not label or label.lower() == "nan":
                continue

            txt = ax.text(
                row["Average_Intensity"],
                row["log2FC"],
                label,
                fontsize=figure_style.ANNOTATION,
                fontweight="bold",
                color="black",
            )
            texts.append(txt)

        if HAS_ADJUST_TEXT and texts:
            adjust_text(
                texts,
                ax=ax,
                arrowprops=dict(arrowstyle="-", color="black", lw=0.5, alpha=0.6),
            )

    if show_title:
        ax.set_title("MA Plot", fontsize=figure_style.PANEL_TITLE, fontweight="bold")

    ax.set_xlabel(
        r"Average Intensity (log$_2$)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel(
        fr"log$_2$ fold-change ({test_label}/{control_label})",
        fontsize=12,
        fontweight="bold",
    )

    ax.grid(False)
    figure_style.style_axes(ax)
    ax.legend(frameon=False, fontsize=figure_style.LEGEND, loc="best")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    return fig, plot_df


def create_interactive_ma_plot_common(
    res: pd.DataFrame,
    sig_mask: pd.Series,
    gene_col_name: Optional[str],
    metric: str,
    fc_thresh: float,
    mean_cols: list,
    control_label: str,
    test_label: str,
    show_title: bool = False,
):
    """Create a reusable interactive Plotly MA plot."""
    plot_df = _prepare_ma_df(res, metric, mean_cols)
    plot_df["Sig"] = np.where(sig_mask.loc[plot_df.index] if hasattr(sig_mask, "loc") else sig_mask, "Significant", "NS")

    x_axis_label = "Average Intensity (log<sub>2</sub>)"
    y_axis_label = f"log<sub>2</sub> fold-change ({test_label}/{control_label})"

    fig = px.scatter(
        plot_df,
        x="Average_Intensity",
        y="log2FC",
        color="Sig",
        hover_data=[gene_col_name] if gene_col_name else [],
        color_discrete_map={"Significant": "#d62728", "NS": "#a9a9a9"},
        labels={"Average_Intensity": x_axis_label, "log2FC": y_axis_label, "Sig": "Status"},
    )

    fig.add_hline(y=0, line_color="black")
    fig.add_hline(y=fc_thresh, line_dash="dash", line_color="gray")
    fig.add_hline(y=-fc_thresh, line_dash="dash", line_color="gray")

    fig.update_xaxes(title_text=x_axis_label, showgrid=False, zeroline=False)
    fig.update_yaxes(title_text=y_axis_label, showgrid=False, zeroline=False)

    layout_kwargs = dict(
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=40, l=20, r=20, b=20),
        font=dict(size=12),
    )
    if show_title:
        layout_kwargs["title"] = "MA Plot"

    fig.update_layout(**layout_kwargs)
    return fig


# =============================================================================
# Protein box plots (the "protein profile" panels)
# =============================================================================
# One implementation for both proteome apps, drawn the way the glyco app draws
# its glycopeptide box plots. The two apps had a copy each and the copies had
# drifted: the TMT one carried 12 point labels, the label-free one 9 point with
# a 7 point footer, and neither drew the grid as real axes.
#
# The grid matters more than the point sizes. Both apps used to render each
# protein as its own figure, save it to a PNG and paste the pictures into a
# second figure. matplotlib then scaled each picture to fit its cell, so the
# text came out at whatever size the cell happened to be: four proteins gave
# large labels, twelve gave small ones, and neither matched a glyco panel. Here
# the panels are axes in one figure, as they are in the glyco app, so 12 point
# is 12 point however many proteins are on the page.


def _protein_profile_panel_data(res, expr, gene_col_name, gene_name,
                                group_labels, group_samples, pretty_labels):
    """The values for one protein, as a long table with a Group column."""
    gene_rows = (
        res.loc[res[gene_col_name].astype(str) == str(gene_name), "RowID"]
        .dropna()
        .tolist()
    )
    valid_rows = [r for r in gene_rows if r in expr.index]
    if not valid_rows:
        return None, [], False

    plot_data = (
        expr.loc[valid_rows]
        .copy()
        .reset_index()
        .melt(id_vars="RowID", var_name="Sample", value_name="Abundance")
    )

    mapping = {}
    for grp_label, grp_cols in zip(group_labels, group_samples):
        for c in grp_cols:
            mapping[pretty_labels.get(c, c)] = grp_label

    plot_data["Group"] = plot_data["Sample"].map(mapping)
    plot_data = plot_data.dropna(subset=["Group"])
    if plot_data.empty:
        return None, [], False

    # Drawn as a share of the highest sample in the panel, so the scale reads
    # the same way as the glycopeptide box plots: the top point is 100% and the
    # axis starts at zero. Falls back to the raw values when there is nothing
    # positive to scale against.
    relative = to_relative_abundance(plot_data["Abundance"], is_log2=tp_values_are_log2())
    use_relative = relative is not None
    if use_relative:
        plot_data["Abundance"] = relative.to_numpy()

    unique_groups = [g for g in group_labels if g in plot_data["Group"].values]
    return plot_data, unique_groups, use_relative


def draw_protein_profile_axes(ax, res, expr, gene_col_name, gene_name,
                              group_labels, group_samples, pretty_labels,
                              palette=None, annotate_stats=True,
                              sig_metric=None, show_ylabel=True):
    """
    Draw one protein onto a given axes, glyco box plot conventions throughout.

    Returns True when something was drawn. Takes an axes rather than making its
    own figure so the single-protein view and the grid are the same drawing.
    """
    import seaborn as sns

    plot_data, unique_groups, use_relative = _protein_profile_panel_data(
        res, expr, gene_col_name, gene_name,
        group_labels, group_samples, pretty_labels,
    )
    if plot_data is None or not unique_groups:
        return False

    ax.grid(False)

    # The glyco box plots' own default pair, so an unconfigured proteome panel
    # comes up the same colours as an unconfigured glyco one.
    colours = {
        **figure_style.group_colors(unique_groups, figure_style.BOXPLOT_GROUP_COLORS),
        **(palette or {}),
    }

    # hue plus legend=False rather than a bare palette: seaborn 0.14 drops the
    # bare form, and 0.13 warns about it on every panel drawn.
    sns.boxplot(data=plot_data, x="Group", y="Abundance", hue="Group",
                palette=colours, legend=False, ax=ax,
                width=figure_style.BOX_WIDTH, fliersize=0, order=unique_groups)
    sns.stripplot(data=plot_data, x="Group", y="Abundance", color="black",
                  dodge=False, size=figure_style.BOX_STRIP_SIZE,
                  alpha=figure_style.BOX_STRIP_ALPHA, ax=ax,
                  jitter=figure_style.BOX_STRIP_JITTER, order=unique_groups)

    ax.set_title(str(gene_name), pad=14, fontweight=figure_style.LABEL_WEIGHT,
                 fontsize=figure_style.PANEL_TITLE)

    if use_relative:
        y_limits, y_ticks = RELATIVE_ABUNDANCE_LIMITS, RELATIVE_ABUNDANCE_TICKS
        y_label = RELATIVE_ABUNDANCE_LABEL
    else:
        y_limits, y_ticks = None, None
        y_label = "Normalized Abundance"

    figure_style.style_box_axis(
        ax,
        y_label=y_label,
        show_ylabel=show_ylabel,
        xticklabels=unique_groups,
        y_limits=y_limits,
        y_ticks=y_ticks,
        rotation=0,
    )

    # After the axis is styled, so the bracket is placed against the final
    # limits. The value is the one the results table holds, which is the one
    # the volcano plot reads, rather than a second test run here.
    if annotate_stats and len(unique_groups) >= 2:
        metric = sig_metric
        if metric is None:
            metric = "q-value" if "q-value" in res.columns else (
                "p-value" if "p-value" in res.columns else None)
        if metric and metric in res.columns:
            value = (
                res.loc[res[gene_col_name].astype(str) == str(gene_name), metric]
                .apply(pd.to_numeric, errors="coerce")
                .min()
            )
            figure_style.annotate_pair_significance(ax, value)

    return True


def create_protein_profile_figure_common(res, expr, gene_col_name, gene_name,
                                         group_labels, group_samples, pretty_labels,
                                         palette=None, annotate_stats=True,
                                         sig_metric=None,
                                         show_significance_legend=True):
    """One protein on its own, at the size one glyco box plot panel is drawn at."""
    fig, ax = plt.subplots(
        figsize=(figure_style.BOX_PANEL_WIDTH * 1.6, figure_style.BOX_PANEL_HEIGHT))

    drawn = draw_protein_profile_axes(
        ax, res, expr, gene_col_name, gene_name,
        group_labels, group_samples, pretty_labels,
        palette=palette, annotate_stats=annotate_stats,
        sig_metric=sig_metric, show_ylabel=True,
    )
    if not drawn:
        plt.close(fig)
        return None

    legend = (figure_style.significance_legend_text(sig_metric or "p-value")
              if show_significance_legend else None)
    figure_style.finalize_box_grid(fig, legend)
    return fig


def build_protein_profile_pages(res, expr, gene_col_name, gene_names,
                                group_labels, group_samples, pretty_labels,
                                palette=None, sig_metric=None,
                                cols_per_row=None, plots_per_page=None,
                                show_significance_legend=True):
    """
    The protein box plots as pages of real axes, five to a row and ten to a
    page, which is the glyco app's grid.

    Returns a list of figures, one per page. The caller shows them and puts the
    same figures in the PDF, so the screen and the download cannot disagree.
    """
    import math
    import matplotlib.gridspec as gridspec

    cols_per_row = int(cols_per_row or figure_style.BOX_COLS_PER_ROW)
    plots_per_page = int(plots_per_page or figure_style.BOX_PLOTS_PER_PAGE)
    legend = (figure_style.significance_legend_text(sig_metric or "p-value")
              if show_significance_legend else None)

    names = [g for g in gene_names if g is not None]
    pages = []

    for start in range(0, len(names), plots_per_page):
        page_names = names[start:start + plots_per_page]
        n_rows = math.ceil(len(page_names) / cols_per_row)

        fig = plt.figure(figsize=(cols_per_row * figure_style.BOX_PANEL_WIDTH,
                                  n_rows * figure_style.BOX_PANEL_HEIGHT))
        gs = gridspec.GridSpec(n_rows, cols_per_row, figure=fig)

        drew_any = False
        for idx, gene_name in enumerate(page_names):
            row, col = divmod(idx, cols_per_row)
            ax = fig.add_subplot(gs[row, col])
            drawn = draw_protein_profile_axes(
                ax, res, expr, gene_col_name, gene_name,
                group_labels, group_samples, pretty_labels,
                palette=palette, annotate_stats=True,
                sig_metric=sig_metric,
                # Only the first panel of a row carries the y title, as in the
                # glyco grid; repeating it five times across a row is what used
                # to squeeze the panels.
                show_ylabel=(col == 0),
            )
            if drawn:
                drew_any = True
            else:
                ax.axis("off")

        for k in range(len(page_names), n_rows * cols_per_row):
            fig.add_subplot(gs[k // cols_per_row, k % cols_per_row]).axis("off")

        if not drew_any:
            plt.close(fig)
            continue

        figure_style.finalize_box_grid(fig, legend)
        pages.append(fig)

    return pages


def build_profile_pdf_from_pages(pages) -> bytes:
    """The displayed pages as a PDF, so the file matches what is on screen."""
    from matplotlib.backends.backend_pdf import PdfPages

    if not pages:
        raise ValueError("No protein profile figures were available for PDF export.")

    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        for fig in pages:
            pdf.savefig(fig, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def select_top_profile_genes(res, gene_col_name, metric, top_n,
                             top_mode="up-down", fc_col="log2FC",
                             sig_mask=None):
    """
    Which proteins the box plot grid shows, chosen as the glyco app chooses the
    markers for its own grid.

    "up-down" splits the budget between the two directions. Without it a
    comparison where one direction dominates fills the whole grid with that
    direction, which is what the proteome apps did: they sorted on the metric
    and took the head.
    """
    frame = res if sig_mask is None else res.loc[sig_mask]
    frame = frame.dropna(subset=[gene_col_name, metric]).copy()
    if frame.empty:
        return []

    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.dropna(subset=[metric])

    # An ANOVA result has no fold change, so there is no up or down to split by
    # and the mode does not apply.
    if fc_col not in frame.columns or top_mode not in figure_style.TOP_HIT_MODES:
        ordered = frame.sort_values(metric)
    else:
        frame[fc_col] = pd.to_numeric(frame[fc_col], errors="coerce")
        frame = frame.dropna(subset=[fc_col])
        if frame.empty:
            return []
        if top_mode == "up":
            ordered = frame[frame[fc_col] > 0].sort_values(metric)
        elif top_mode == "down":
            ordered = frame[frame[fc_col] < 0].sort_values(metric)
        elif top_mode == "up-down":
            half, extra = top_n // 2, top_n % 2
            up = frame[frame[fc_col] > 0].sort_values(metric).head(half + extra)
            down = frame[frame[fc_col] < 0].sort_values(metric).head(half)
            ordered = pd.concat([up, down])
        else:
            ordered = frame.sort_values(metric)

    return (
        ordered[gene_col_name]
        .astype(str)
        .drop_duplicates()
        .head(int(top_n))
        .tolist()
    )


# =============================================================================
# Centralized browser-safe download overrides
# =============================================================================
try:
    from download_utility import (
        safe_filename,
        _safe_download_filename,
        coerce_to_bytes,
        _coerce_to_bytes,
        add_download_button,
        add_browser_download_button,
        add_direct_save_button,
        add_file_download_buttons,
        add_hosted_safe_file_download_button,
        add_bytes_download_button,
        add_bytes_download_button_tp,
        add_dataframe_download_buttons,
        add_matplotlib_download_buttons,
        add_plot_download_buttons,
        add_plotly_download_buttons,
        add_figure_download_buttons_tp,
        add_figure_download_buttons_tp_lf,
        add_plotly_html_download_button_tp,
        add_plotly_html_download_button_tp_lf,
        add_figure_download_buttons_common,
        add_plotly_html_download_button_common,
        save_profile_pdf_to_downloads_tp,
        save_profile_pdf_to_downloads_tp_lf,
        explain_download_location,
        _save_bytes_to_downloads,
        _save_file_to_downloads,
    )
except Exception:
    pass