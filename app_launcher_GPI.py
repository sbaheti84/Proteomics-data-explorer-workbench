#!/usr/bin/env python3
"""
Glyco-Proteome Integrator (GPI) — biologically safer integration workflow
----------------------------------------------------------------------------
"""

__author__ = "Saurabh Baheti: baheti.saurabh@mayo.edu"

import io
import re
import uuid
import math
import zipfile
import traceback
import base64
import datetime
import html as html_lib
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from download_utility import help_popover  # help text behind a small button
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
import plotly.express as px
from scipy.stats import pearsonr, spearmanr, fisher_exact
from io import BytesIO
# FIX: removed duplicate `import base64` that was here
import tempfile
from PIL import Image

import urllib3
from figure_utils import show_figure, close_figure, plot_help  # draw, free, explain
import occupancy  # glycopeptide abundance over a denominator from the same samples
import figure_style  # the shared figure conventions, read out of the glyco app
import example_data  # where the bundled example files live
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    from faq.faq_GPI import faq_section
except Exception:
    def faq_section():
        st.info("FAQ module was not found. The main GPI workflow is still available.")

# -----------------------------------------------------------------------------
# Global style
# -----------------------------------------------------------------------------
# The glyco app's own defaults: 12 point base rather than 11, and no grid.
# This app used to set a seaborn style of "whitegrid", which drew horizontal
# and vertical rules behind every plot in it. The glyco app draws axis lines
# and nothing else.
figure_style.apply_global_style()

try:
    from upsetplot import UpSet, from_contents
    HAVE_UPSET = True
except Exception:
    HAVE_UPSET = False

try:
    st.set_page_config(page_title="Glyco-Proteome Integrator | Mayo Clinic", layout="wide")
except Exception:
    pass

ss = st.session_state

# -----------------------------------------------------------------------------
# CSS
# -----------------------------------------------------------------------------
def inject_custom_css():
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {padding-top: 1.6rem !important; max-width: 1700px;}
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px !important;
            border: 1px solid #e0e6ed !important;
            background-color: #ffffff;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.02), 0 4px 12px rgba(0, 0, 0, 0.04) !important;
            transition: all 0.25s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
            padding: 10px !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.05), 0 12px 24px rgba(0, 90, 156, 0.10) !important;
            border-color: #005a9c !important;
        }
        h1, h2, h3, h4 {
            color: #005a9c !important;
            font-weight: 600 !important;
            letter-spacing: -0.3px !important;
        }
        .subtitle-text {
            color: #5f6368 !important;
            font-size: 1.0rem;
            font-weight: 400;
        }
        .small-note {
            color: #5f6368 !important;
            font-size: 0.88rem;
        }
        .stButton>button {
            border-radius: 8px;
            font-weight: 500;
            transition: all 0.2s ease;
        }
        .stButton>button:hover {
            box-shadow: 0 2px 6px rgba(0,0,0,0.08);
            transform: translateY(-1px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

inject_custom_css()

# -----------------------------------------------------------------------------
# State defaults
# -----------------------------------------------------------------------------
for _k in [
    "show_overview", "show_targeted", "show_occupancy", "show_advanced", "show_export",
    "upload_sig", "gpi_pdf_bytes", "gpi_zip_bytes"
]:
    if _k not in ss:
        ss[_k] = False if _k.startswith("show_") else None

def _reset_module_flags():
    for key in ["show_overview", "show_targeted", "show_occupancy",
                "show_advanced", "show_export"]:
        ss[key] = False

# -----------------------------------------------------------------------------
# Image Rendering Utilities (FIXED)
# -----------------------------------------------------------------------------
def find_glycan_image(glycan_str, img_dir):
    if not glycan_str or pd.isna(glycan_str): return None
    g_str = str(glycan_str).strip()
    
    candidates = [
        f"{g_str}.png",
        f"{g_str.replace(' ', '_')}.png",
        f"{g_str.replace(' ', '')}.png",
        f"Glycan_{g_str.replace(' ', '_')}.png"
    ]
    for c in candidates:
        p = img_dir / c
        if p.exists() and p.is_file():
            return p
    return None

def image_to_base64(img_path):
    if img_path and img_path.exists():
        with open(img_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        return f"data:image/png;base64,{encoded}"
    return ""

def format_structural_html_table(df, img_dir, gene_col, pep_col, lfc_col, metric_col, metric_label):
    html = [
        "<style>",
        ".gpi-table { width: 100%; border-collapse: collapse; table-layout: fixed; font-family: sans-serif; font-size: 0.86em; }",
        ".gpi-table th { background-color: #f8f9fa; border-bottom: 2px solid #dee2e6; padding: 8px; text-align: center; color: #495057; }",
        ".gpi-table td { border-bottom: 1px solid #e9ecef; padding: 8px; text-align: center; vertical-align: middle; overflow-wrap: anywhere; }",
        ".gpi-table th:nth-child(1), .gpi-table td:nth-child(1) { width: 6%; }",
        ".gpi-table th:nth-child(2), .gpi-table td:nth-child(2) { width: 12%; }",
        ".gpi-table th:nth-child(3), .gpi-table td:nth-child(3) { width: 48%; }",
        ".gpi-table th:nth-child(4), .gpi-table td:nth-child(4) { width: 11%; }",
        ".gpi-table th:nth-child(5), .gpi-table td:nth-child(5) { width: 10%; }",
        ".gpi-table th:nth-child(6), .gpi-table td:nth-child(6) { width: 13%; }",
        ".gpi-point { font-size: 1.1em; font-weight: bold; color: #111; }",
        ".gpi-peptide { font-family: monospace; font-size: 0.92em; color: #333; margin-top: 4px; line-height: 1.25; }",
        ".gpi-annotation { color: #555; font-size: 0.82em; margin-top: 3px; margin-bottom: 3px; font-weight: 600; }",
        ".gpi-glycan-text { color: #333; font-size: 0.84em; margin-top: 4px; margin-bottom: 3px; font-weight: 700; overflow-wrap: anywhere; }",
        ".gpi-sig-up { color: #d62728; font-weight: bold; }",
        ".gpi-sig-down { color: #1f77b4; font-weight: bold; }",
        ".gpi-glyco-img { max-height: 72px; max-width: 220px; display: block; margin: 0 auto 4px auto; }",
        ".gpi-gray { color: #888; font-size: 0.8em; }",
        "</style>",
        "<table class='gpi-table'>",
        "<thead><tr>",
        "<th>No.</th>",
        "<th>Gene Symbol</th>",
        "<th>Peptide / Glycan</th>",
        "<th>Prosite</th>",
        "<th>log2FC</th>",
        f"<th>{metric_label}</th>",
        "</tr></thead>",
        "<tbody>"
    ]

    for i, (_, row) in enumerate(df.iterrows(), start=1):
        point_num = row.get("Point_ID", i)

        try:
            point_num = int(point_num)
        except Exception:
            point_num = i

        gene_raw = str(row.get(gene_col, row.get("GeneKey", "Unknown")))
        pep_raw = str(row.get(pep_col, row.get("Peptide", "Unknown")))
        gene = html_lib.escape(gene_raw)
        pep = html_lib.escape(pep_raw)

        glycan = row.get(
            "Glycan(H,N,A,F)",
            row.get("Glycan", row.get("Glycan_Composition", ""))
        )
        glycan_raw = "" if pd.isna(glycan) else str(glycan)
        glycan_text = html_lib.escape(glycan_raw)

        site_raw = str(row.get("ProSites", row.get("Glycosite", "")))
        site = html_lib.escape(site_raw)

        lfc = float(row.get(lfc_col, 0.0))
        sig_val = float(row.get(metric_col, 1.0))
        sig_str = f"{sig_val:.2e}" if sig_val < 0.001 else f"{sig_val:.4f}"

        lfc_class = "gpi-sig-up" if lfc > 0 else "gpi-sig-down"
        lfc_str = f'<span class="{lfc_class}">{lfc:+.2f}</span>'

        img_path = find_glycan_image(glycan, img_dir)

        if img_path:
            b64 = image_to_base64(img_path)
            img_tag = f'<img src="{b64}" class="gpi-glyco-img">'
        else:
            img_tag = f'<span class="gpi-gray">[{glycan_text}]</span>' if glycan_text else ""

        pglyco_annotation_raw = str(row.get("P.Glyco.Site", row.get("pGlyco Annotation", row.get("GlycoAnnotation", ""))))
        pglyco_annotation = "" if pglyco_annotation_raw.lower() in ["nan", "none"] else html_lib.escape(pglyco_annotation_raw)

        pglyco_html = f'<div class="gpi-annotation"><b>pGlyco:</b> {pglyco_annotation}</div>' if pglyco_annotation else ""

        # IMPORTANT: keep this as a single non-indented HTML string.
        # Indented multi-line HTML inside a markdown-rendered table can be shown as literal code.
        # Display order: glycan image, glycan composition, pGlyco annotation, peptide sequence.
        pep_html = (
            f'<div class="gpi-glycan-wrap">{img_tag}</div>'
            f'<div class="gpi-glycan-text"><b></b> {glycan_text}</div>'
            f'{pglyco_html}'
            f'<div class="gpi-peptide">{pep}</div>'
        )

        html.append("<tr>")
        html.append(f"<td><span class='gpi-point'>{point_num}</span></td>")
        html.append(f"<td><strong>{gene}</strong></td>")
        html.append(f"<td>{pep_html}</td>")
        html.append(f"<td>{site}</td>")
        html.append(f"<td>{lfc_str}</td>")
        html.append(f"<td>{sig_str}</td>")
        html.append("</tr>")

    html.append("</tbody></table>")

    return "".join(html)

# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------
def _get_downloads_dir() -> Path:
    """The folder a direct save writes to on this computer.

    Delegates so every direct save resolves its destination the same way, and so
    none can write to a server. See download_utility._get_downloads_dir.
    """
    from download_utility import _get_downloads_dir as _shared

    return _shared()


def _safe_download_filename(filename: str) -> str:
    """Remove characters that break filenames on Windows/macOS/Linux."""
    filename = str(filename).strip()
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", filename)
    filename = filename.strip("_")
    return filename or "downloaded_file"


def _coerce_to_bytes(data):
    """Convert common file-like objects, strings, and paths to bytes."""
    if data is None:
        return None
    if isinstance(data, BytesIO):
        return data.getvalue()
    if isinstance(data, io.BytesIO):
        return data.getvalue()
    if isinstance(data, memoryview):
        return data.tobytes()
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, bytes):
        return data
    if isinstance(data, Path):
        return data.read_bytes()
    if isinstance(data, str):
        possible_path = Path(data).expanduser()
        if possible_path.exists() and possible_path.is_file():
            return possible_path.read_bytes()
        return data.encode("utf-8")
    try:
        return bytes(data)
    except Exception as e:
        raise TypeError(f"Cannot convert object of type {type(data)} to bytes: {e}")


def _save_bytes_to_downloads(data, filename: str) -> Path:
    """Save bytes directly to the local Downloads folder; avoids embedded-browser download failures."""
    data = _coerce_to_bytes(data)
    if data is None:
        raise ValueError("No file data was available to save.")

    outdir = _get_downloads_dir()
    filename = _safe_download_filename(filename)
    outpath = outdir / filename

    base_outpath = outpath
    counter = 1
    while outpath.exists():
        outpath = base_outpath.with_name(f"{base_outpath.stem}_{counter}{base_outpath.suffix}")
        counter += 1

    outpath.write_bytes(data)
    return outpath


def _dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Sheet1") -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buffer.getvalue()



def _stable_download_key(prefix: str, filename: str, suffix: str = "") -> str:
    """Create stable Streamlit keys for download buttons."""
    safe = _safe_download_filename(filename)
    suffix = _safe_download_filename(suffix) if suffix else "default"
    return f"{prefix}_{safe}_{suffix}"


def _browser_download_button(label: str, data, file_name: str, key: str, use_container_width: bool = True):
    """Browser-safe download button. This is the correct behavior for RConnect/Posit Connect."""
    file_bytes = _coerce_to_bytes(data)
    safe_name = _safe_download_filename(file_name)
    mime = _guess_mime_from_filename(safe_name) if "_guess_mime_from_filename" in globals() else None
    return st.download_button(
        label=label,
        data=file_bytes,
        file_name=safe_name,
        mime=mime,
        key=key,
        width=("stretch" if use_container_width else "content"),
    )


def _show_plot_export_buttons() -> bool:
    """Return True only when optional per-plot exports are enabled.

    Default is False to keep the UI aligned with GlycoExplorer: data tables
    get CSV/Excel downloads, while every plot does not add extra export
    buttons below it. Set GPI_SHOW_PLOT_EXPORTS=1 to enable plot HTML/PNG/SVG/PDF
    buttons for debugging or figure export.
    """
    import os
    env_value = str(os.environ.get("GPI_SHOW_PLOT_EXPORTS", "")).strip().lower()
    if env_value in {"1", "true", "yes", "y", "on"}:
        return True
    return bool(st.session_state.get("show_plot_export_buttons", False))


def add_dataframe_download_buttons(df: pd.DataFrame, base_filename: str, key_suffix: str = ""):
    """GE-style CSV/Excel downloads for dataframes.

    RConnect/Posit Connect should use browser downloads only. The previous
    version also exposed local desktop save expanders in hybrid mode, which
    cluttered the UI and created the duplicate download sections seen under
    each plot. This version intentionally shows only the two data exports,
    matching the GlycoExplorer matrix/results pattern.
    """
    if df is None or df.empty:
        return

    base_filename = _safe_download_filename(base_filename).rsplit(".", 1)[0]
    suffix = key_suffix or base_filename
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    excel_bytes = _dataframe_to_excel_bytes(df, sheet_name=base_filename[:31])

    c1, c2 = st.columns(2)
    with c1:
        _browser_download_button(
            "Download CSV",
            csv_bytes,
            f"{base_filename}.csv",
            key=_stable_download_key("download_csv", base_filename, suffix),
        )
    with c2:
        _browser_download_button(
            "Download Excel",
            excel_bytes,
            f"{base_filename}.xlsx",
            key=_stable_download_key("download_xlsx", base_filename, suffix),
        )

def add_bytes_download_button(label: str, data, file_name: str, key_suffix: str = "", use_container_width: bool = True):
    """Single browser download helper for generated files.

    This avoids local/server save buttons. In hosted mode this is the only
    correct behavior; in local browser mode it also keeps the UI consistent
    with GlycoExplorer.
    """
    safe_name = _safe_download_filename(file_name)
    suffix = key_suffix or safe_name
    return _browser_download_button(
        label,
        data,
        safe_name,
        key=_stable_download_key("download_file", safe_name, suffix),
        use_container_width=use_container_width,
    )

def add_plot_download_buttons(fig, base_filename: str = "plot"):
    """Optional PNG/SVG/PDF downloads for Matplotlib figures.

    Disabled by default to avoid stacking plot-export buttons under every
    visualization. Enable with GPI_SHOW_PLOT_EXPORTS=1 if figure-file export
    buttons are needed.
    """
    if not _show_plot_export_buttons():
        return

    base_filename = _safe_download_filename(base_filename).rsplit(".", 1)[0]

    png_buf = io.BytesIO()
    svg_buf = io.BytesIO()
    pdf_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_buf, format="svg", bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_buf, format="pdf", bbox_inches="tight", facecolor="white")

    with st.expander("Download plot files", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            add_bytes_download_button("Download PNG", png_buf.getvalue(), f"{base_filename}.png", key_suffix=f"{base_filename}_png")
        with c2:
            add_bytes_download_button("Download SVG", svg_buf.getvalue(), f"{base_filename}.svg", key_suffix=f"{base_filename}_svg")
        with c3:
            add_bytes_download_button("Download PDF", pdf_buf.getvalue(), f"{base_filename}.pdf", key_suffix=f"{base_filename}_pdf")

def add_plotly_download_buttons(fig, base_filename: str = "interactive_plot"):
    """Optional self-contained Plotly HTML download.

    Disabled by default because the underlying table CSV/Excel is usually the
    useful export, and this keeps the app visually consistent with GlycoExplorer.
    Enable with GPI_SHOW_PLOT_EXPORTS=1 when users need an offline interactive
    HTML plot.
    """
    if not _show_plot_export_buttons():
        return

    base_filename = _safe_download_filename(base_filename).rsplit(".", 1)[0]
    html_bytes = fig.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8")
    with st.expander("Download plot file", expanded=False):
        add_bytes_download_button("Download Interactive HTML", html_bytes, f"{base_filename}.html", key_suffix=f"{base_filename}_html")


def show_plot(fig_plotly, base_filename: str, static_builder=None,
              key: str = None, label: str = "Plot type", help: dict = None):
    """
    One interactive plot and its static twin, chosen the way the glyco app
    lets you choose between them.

    An interactive plot is a web page. Turning one into an image needs a
    browser installed next to the app, which is not there on the hosted site
    or in the packaged builds, so an interactive plot cannot be put in a paper.
    Static is therefore the default, as it is on the glyco volcano, and the
    interactive one is there for looking around in.

    static_builder is called only when the static view is showing, so the
    matplotlib figure is not built for a plot nobody is looking at.
    """
    widget_key = f"plot_mode_{key or base_filename}"

    mode = "Interactive"
    if static_builder is not None:
        mode = st.radio(
            label,
            ["Static", "Interactive"],
            index=0,
            horizontal=True,
            key=widget_key,
            help=("Static is a matplotlib figure and can be saved as PNG, SVG "
                  "or PDF. Interactive is a Plotly chart with hover and zoom."),
        )

    if mode == "Static" and static_builder is not None:
        try:
            fig_static = static_builder()
        except Exception as exc:
            fig_static = None
            st.warning(f"Could not draw the static version: {exc}")
        if fig_static is not None:
            show_figure(fig_static)
            add_plot_download_buttons(fig_static, base_filename)
            if help:
                plot_help(**help)
            return
        st.caption("Falling back to the interactive version.")

    figure_style.style_plotly(fig_plotly)
    st.plotly_chart(fig_plotly, width="stretch", config={"displaylogo": False})
    add_plotly_download_buttons(fig_plotly, base_filename)
    if help:
        plot_help(**help)


@st.cache_data(show_spinner=False)
def read_table(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.DataFrame()
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file)
        if name.endswith(".tsv") or name.endswith(".txt"):
            return pd.read_csv(uploaded_file, sep="\t")
        return pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Error reading '{uploaded_file.name}': {e}")
        return pd.DataFrame()

def safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def clean_tmt_sample(col: str) -> str:
    """Normalize common intensity column labels to comparable sample/channel names."""
    if col is None:
        return col
    s = str(col)
    s = re.sub(r"(?i)abundances?\s*\(grouped\):?", "", s)
    s = re.sub(r"(?i)abundances?:?", "", s)
    s = re.sub(r"(?i)reporter\s*", "", s)
    s = re.sub(r"(?i)^lfq[._\- ]?intensity[._\- :]?", "", s)
    s = re.sub(r"(?i)^pg\.quantity[._\- :]?", "", s)
    s = re.sub(r"(?i)^quantity[._\- :]?", "", s)
    s = re.sub(r"(?i)^intensity[._\- :]?", "", s)
    s = s.replace(":", "").strip()
    m = re.search(r"(12[6-9]|13[0-4])[NC]?", s)
    if m:
        return m.group(0)
    return s

def detect_gene_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["GeneID", "Genes", "Gene", "Gene Symbol", "GeneSymbol", "Gene Names"]:
        if c in df.columns:
            return c
    return None

def detect_log2fc_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if re.search(r"(?i)log2\s*fc|log2fc|log\s*2\s*fold", str(c)):
            return c
    return None

def detect_p_col(df: pd.DataFrame) -> Optional[str]:
    # FIX: use re.search instead of re.fullmatch to catch "P.Value", "p_value", etc.
    for c in df.columns:
        if re.search(r"(?i)^p[._\- ]?val", str(c).strip()):
            return c
    return None

def detect_q_col(df: pd.DataFrame) -> Optional[str]:
    # FIX: broadened pattern to catch adj_p_val, q_value, adj.P.Val (limma), etc.
    for c in df.columns:
        if re.search(r"(?i)(q[._\- ]?val|fdr|adj[._]?p)", str(c).strip()):
            return c
    return None

def detect_intensity_cols(df: pd.DataFrame) -> List[str]:
    """Auto-detect TMT, LFQ, Spectronaut, DIA-NN, and generic abundance columns.

    The older version only caught reporter channels and generic abundance columns.
    This broader detector supports common label-free formats while avoiding
    statistical columns such as log2FC, p-values, q-values, scores, and ratios.
    """
    cols = []
    exclude_patterns = [
        r"(?i)log2", r"(?i)fold", r"(?i)^p[._\- ]?val", r"(?i)^q[._\- ]?val",
        r"(?i)adj[._\- ]?p", r"(?i)fdr", r"(?i)ratio", r"(?i)score",
        r"(?i)prob", r"(?i)confid", r"(?i)error", r"(?i)cv$", r"(?i)percent",
        # Proteome Discoverer writes "Abundances (Grouped) CV [%]: 126" next to
        # "Abundances (Grouped): 126". Both carry the channel in the name, and the
        # earlier "cv$" and "percent" patterns miss them: the name ends in the
        # channel rather than in CV, and the sign is "[%]" rather than the word.
        r"(?i)\bcv\b", r"(?i)\[%\]", r"(?i)occupancy",
        r"(?i)found\s+in\s+sample", r"(?i)^#", r"(?i)theo\.",
    ]
    include_patterns = [
        r"(?i)abundance",
        r"(?i)^lfq[._\- ]?intensity",
        r"(?i)lfq[._\- ]?intensity",
        r"(?i)^intensity[._\- :]",
        r"(?i)^quantity[._\- :]",
        r"(?i)^(pg\.)?quantity",
        r"(?i)^ms[0-9]*[._\- ]?area",
        r"(?i)^reporter",
        r"(?i)^channel",
        r"(?i)^sample[._\- ].*(intensity|quantity|abundance)",
    ]
    # A channel written as the whole column name ("128C"), and a channel written at
    # the end of a sample name ("C1-2180-126", "M7-1927-134"). The second shape is
    # what a renamed results table looks like after samples are labelled, and it was
    # previously not detected at all: such a file reported zero quantitation columns,
    # which silently emptied every view that divides glyco by protein.
    bare_channel = re.compile(r"(12[6-9]|13[0-5])[NC]?")
    trailing_channel = re.compile(r"(?:^|[-_.:\s])(12[6-9]|13[0-5])[NC]?$")

    trailing_hits = []
    for c in df.columns:
        s_col = str(c).strip()
        if any(re.search(pat, s_col) for pat in exclude_patterns):
            continue
        if bare_channel.fullmatch(s_col):
            cols.append(c)
            continue
        if any(re.search(pat, s_col) for pat in include_patterns):
            vals = pd.to_numeric(df[c], errors="coerce")
            if vals.notna().sum() > 0:
                cols.append(c)
            continue
        if trailing_channel.search(s_col):
            vals = pd.to_numeric(df[c], errors="coerce")
            if vals.notna().sum() > 0:
                trailing_hits.append(c)

    # Only trusted as a set. One column happening to end in a number in that range
    # is more likely a coincidence than a labelled reporter channel, and a real
    # plex always has several.
    if len(trailing_hits) >= 3:
        cols.extend(trailing_hits)

    cols = list(dict.fromkeys(cols))
    if cols:
        return cols

    # Nothing in the names identified a sample. An analysed table is usually
    # renamed to whatever the sample sheet called the samples, which can be
    # anything at all, so the last resort is to find the columns by what they
    # hold. This is a suggestion rather than an answer: callers put it in front of
    # the user to confirm instead of relying on it.
    try:
        return list(occupancy.find_abundance_columns(df))
    except Exception:
        return []

# The names a glycopeptide backbone sequence is exported under. Kept in one place
# because several modules need the same answer: a file that names the column
# "Peptide_N" was previously read as having no peptide column at all, which left
# the site-occupancy denominator with nothing to match on and no error to show.
PEPTIDE_COL_CANDIDATES = [
    "Peptide", "Peptide_N", "Peptide N", "PeptideN",
    "Annotated Sequence", "Sequence", "Peptide Sequence",
    "Stripped Sequence", "Backbone", "Backbone Peptide",
]

# The names a protein accession is exported under, same reasoning.
PROTEIN_COL_CANDIDATES = [
    "Accession", "Protein", "Proteins", "Protein Accessions",
    "Master Protein Accessions", "Protein Accession", "Protein ID",
]


def detect_feature_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def split_gene_tokens(value: object) -> List[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    tokens = re.split(r"[;,|/]", text)
    out = []
    for tok in tokens:
        tok = str(tok).strip().upper()
        if tok and tok != "NAN":
            out.append(tok)
    return list(dict.fromkeys(out))

def choose_primary_gene(value: object) -> Optional[str]:
    toks = split_gene_tokens(value)
    return toks[0] if toks else None

def standardize_gene(df: pd.DataFrame, gene_col: Optional[str]) -> pd.DataFrame:
    out = df.copy()
    if gene_col and gene_col in out.columns:
        out["GeneTokens"] = out[gene_col].apply(split_gene_tokens)
        out["GeneKey"] = out[gene_col].apply(choose_primary_gene)
        out["GeneMultiplicity"] = out["GeneTokens"].apply(len)
        out["HasMultiGeneAssignment"] = out["GeneMultiplicity"] > 1
    else:
        out["GeneTokens"] = [[] for _ in range(len(out))]
        out["GeneKey"] = np.nan
        out["GeneMultiplicity"] = 0
        out["HasMultiGeneAssignment"] = False
    return out


def detect_glycosite_col(df: pd.DataFrame) -> Optional[str]:
    """Find a likely glycosite/localization column for site-level roll-up."""
    candidates = [
        "ProSites", "ProSite", "Glycosite", "GlycoSite", "Glycosylation Site",
        "Site", "Position", "Positions", "P.Glyco.Site", "GlycoSite_Position",
        "Protein Position", "Modified.Site", "Modified Site",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if re.search(r"(?i)(pro.?site|glyco.?site|glycosylation.*site|modified.*site|site.*position)", str(c)):
            return c
    return None


def _clean_site_value(value: object) -> str:
    """
    One site, written once.

    Search engines list a position per matching protein accession, so a
    peptide that maps to two accessions of the same protein comes through as
    "226;226" and a site picker fills up with 226;226, 1328;1328, 1391;1391.
    The repeats say nothing about the biology: it is one asparagine. Repeated
    positions are collapsed and the order of genuinely different ones is kept,
    so a peptide carrying two real sites still reads "226;310".
    """
    if pd.isna(value):
        return "UnknownSite"
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "na"}:
        return "UnknownSite"
    text = re.sub(r"\s+", "", text)

    parts = [p for p in re.split(r"[;,/|]", text) if p]
    unique = list(dict.fromkeys(parts))
    return ";".join(unique) if unique else text


GPI_DEFAULT_GROUP_LABELS = ("Control", "Test")

GLYCAN_ALL_LABEL = "All glycans at this site (summed)"

# One set of colours for the whole app, picked by the user. The glyco app lets
# the colours be chosen on each plot; here the same three statuses appear on
# the volcano, the waterfall and the evidence plot, and the same two groups on
# every box plot, so they are chosen once and every plot reads the answer
# rather than asking the same question six times.
GPI_DEFAULT_COLORS = {
    "group1": figure_style.BOXPLOT_GROUP_COLORS[0],
    "group2": figure_style.BOXPLOT_GROUP_COLORS[1],
    "up": "#d62728",
    "down": "#1f77b4",
    "ns": "#cccccc",
    "scale": "coolwarm",
}

GPI_COLOR_SCALES = ["coolwarm", "RdBu_r", "bwr", "PiYG", "viridis", "magma"]

# Taken from the glyco app, which reads these codes the same way:
#   four numbers  -> Hex HexNAc NeuAc Fuc
#   five numbers  -> Hex HexNAc NeuAc Fuc NeuGc
GLYCAN_RESIDUE_ORDER_4 = ["Hex", "HexNAc", "NeuAc", "Fuc"]
GLYCAN_RESIDUE_ORDER_5 = ["Hex", "HexNAc", "NeuAc", "Fuc", "NeuGc"]


def gpi_colors() -> dict:
    """The colours every plot in this app draws with."""
    stored = ss.get("gpi_colors") or {}
    return {**GPI_DEFAULT_COLORS, **{k: v for k, v in stored.items() if v}}


def gpi_status_colors() -> dict:
    """The three significance statuses, under every name the plots use."""
    chosen = gpi_colors()
    return {
        "Significant glyco up": chosen["up"],
        "Significant glyco down": chosen["down"],
        "Up regulated": chosen["up"],
        "Down regulated": chosen["down"],
        "Not significant": chosen["ns"],
        "Non Significant": chosen["ns"],
    }


def format_glycan_label(value: object, keep_code: bool = True) -> str:
    """
    A glycan composition written so it can be read.

    The search output gives a run of counts, "2 2 0 0", which says nothing
    unless you already know what each position counts. The glyco app reads
    them as Hex, HexNAc, NeuAc, Fuc and a fifth for NeuGc, so the same order
    is used here: "2 2 0 0" becomes Hex2HexNAc2. Anything that is not a run of
    numbers is left exactly as it came.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "na"}:
        return ""

    parts = text.replace(",", " ").replace("-", " ").split()
    if not all(p.isdigit() for p in parts) or len(parts) not in (4, 5):
        return text

    order = GLYCAN_RESIDUE_ORDER_4 if len(parts) == 4 else GLYCAN_RESIDUE_ORDER_5
    counts = [int(p) for p in parts]
    named = "".join(f"{name}{count}" for name, count in zip(order, counts) if count > 0)
    if not named:
        return text
    return f"{named} ({text})" if keep_code else named


def gpi_group_labels() -> list:
    """
    What the two groups are called, as the user named them.

    This app used to call them Control and Test everywhere, in the pickers and
    on every plot, without ever asking. That is wrong whenever the comparison
    is not a control and a treatment, which is most of them: patient and
    healthy, wild type and knockout, before and after. The glyco app asks for
    a label beside each group's columns; this does the same, and every plot
    reads the answer from here.
    """
    stored = ss.get("gpi_group_labels") or list(GPI_DEFAULT_GROUP_LABELS)
    first = str(stored[0]).strip() or GPI_DEFAULT_GROUP_LABELS[0]
    second = str(stored[1]).strip() or GPI_DEFAULT_GROUP_LABELS[1]
    return [first, second]


def gpi_groups(channels=None) -> dict:
    """
    The two groups, as set once for the whole app.

    Falls back to the first half and second half of the channels so a plot
    still draws before the setup block has been opened, rather than quietly
    collapsing every sample into one box as it used to.
    """
    labels = gpi_group_labels()
    stored = ss.get("gpi_groups") or {}
    channels = list(channels or stored.get("channels") or [])

    first = [c for c in (stored.get("first") or []) if not channels or c in channels]
    second = [c for c in (stored.get("second") or []) if not channels or c in channels]

    if (not first or not second) and channels:
        half = max(1, len(channels) // 2)
        first = first or channels[:half]
        second = second or [c for c in channels[half:] if c not in first]

    return {"labels": labels, "first": first, "second": second}


def render_group_and_color_setup(channels, key_prefix: str = "gpi_setup"):
    """
    Groups and colours for the whole app, asked once.

    They used to be asked twice and assumed a third time: the normalization
    step had its own pair of channel pickers, the abundance plot had another,
    and everything else just called the groups Control and Test. Setting them
    in one place is the shape the glyco app's first step has.
    """
    channels = list(channels or [])
    current = gpi_groups(channels)
    chosen = gpi_colors()

    with st.expander("Groups & plot colours", expanded=False):
        st.caption(
            "Set once, used by every plot in this app: the box plots, the "
            "volcano, the waterfall and the evidence plot."
        )

        name_cols = st.columns(2)
        with name_cols[0]:
            first_label = st.text_input("Group 1 label", value=current["labels"][0],
                                        key=f"{key_prefix}_g1_label")
        with name_cols[1]:
            second_label = st.text_input("Group 2 label", value=current["labels"][1],
                                         key=f"{key_prefix}_g2_label")
        ss["gpi_group_labels"] = [
            str(first_label).strip() or GPI_DEFAULT_GROUP_LABELS[0],
            str(second_label).strip() or GPI_DEFAULT_GROUP_LABELS[1],
        ]
        labels = gpi_group_labels()

        if channels:
            chan_cols = st.columns(2)
            with chan_cols[0]:
                first = st.multiselect(
                    f"{labels[0]} channels", channels,
                    default=[c for c in current["first"] if c in channels],
                    key=f"{key_prefix}_g1_channels",
                )
            with chan_cols[1]:
                second = st.multiselect(
                    f"{labels[1]} channels", [c for c in channels if c not in first],
                    default=[c for c in current["second"] if c in channels and c not in first],
                    key=f"{key_prefix}_g2_channels",
                )
            ss["gpi_groups"] = {"channels": channels, "first": first, "second": second}
            if not first or not second:
                st.info("Pick at least one channel for each group.")

        st.markdown("**Plot colours**")
        colour_cols = st.columns(5)
        picked = {}
        for column, (field, caption) in zip(colour_cols, [
            ("group1", labels[0]),
            ("group2", labels[1]),
            ("up", "Significant up"),
            ("down", "Significant down"),
            ("ns", "Not significant"),
        ]):
            with column:
                picked[field] = st.color_picker(caption, chosen[field],
                                                key=f"{key_prefix}_color_{field}")

        picked["scale"] = st.selectbox(
            "Colour scale for fold-change maps",
            GPI_COLOR_SCALES,
            index=(GPI_COLOR_SCALES.index(chosen["scale"])
                   if chosen["scale"] in GPI_COLOR_SCALES else 0),
            key=f"{key_prefix}_color_scale",
            help="Used where a plot colours points by a number rather than by "
                 "a category, such as the glycoform map.",
        )
        ss["gpi_colors"] = picked

    return gpi_groups(channels)


# gpi_group_label_inputs is gone: the labels are set in one place,
# render_group_and_color_setup, rather than in each panel.


def format_site_label(value: object, prefix: str = "Asn") -> str:
    """
    A site written the way it should be read, wherever it is shown.

    The repeat-collapsing also happens in add_glycosite_key, which is what the
    grouping uses. It is repeated here because the frame reaching a plot may
    have been built and cached before that cleaning existed: a cached table is
    not rebuilt when a helper it called changes. Doing it again at the moment
    of display costs nothing and cannot be stale.
    """
    cleaned = _clean_site_value(value)
    if cleaned == "UnknownSite":
        return cleaned
    parts = []
    for part in cleaned.split(";"):
        part = part.strip()
        if not part:
            continue
        parts.append(part if part[:1].isalpha() else f"{prefix}{part}")
    return ";".join(parts) if parts else cleaned


def add_glycosite_key(df: pd.DataFrame, site_col: Optional[str], peptide_col: Optional[str] = None) -> pd.DataFrame:
    """Create a biologically safer gene+site grouping key.

    If no site column is present, the function falls back to peptide sequence so
    glycopeptide-level heterogeneity is still not collapsed directly into gene.
    """
    out = df.copy()
    if site_col and site_col in out.columns:
        site_vals = out[site_col].apply(_clean_site_value)
    elif peptide_col and peptide_col in out.columns:
        site_vals = out[peptide_col].astype(str).str.strip().replace({"": "UnknownPeptide", "nan": "UnknownPeptide"})
    else:
        site_vals = pd.Series(["UnknownSite"] * len(out), index=out.index)
    out["Glycosite"] = site_vals
    out["GlycositeKey"] = out["GeneKey"].astype(str).str.upper().str.strip() + "|" + out["Glycosite"].astype(str)
    out.loc[out["GeneKey"].isna(), "GlycositeKey"] = np.nan
    return out


def _is_glycopeptide_row(row: pd.Series) -> bool:
    """Conservative detector to exclude non-glycopeptides from ratio matrices."""
    glyco_cols = [
        "Glycan(H,N,A,F)", "Glycan", "Glycan_Composition", "GlycoAnnotation",
        "pGlyco Annotation", "P.Glyco.Site", "Glycosite", "ProSites"
    ]
    for c in glyco_cols:
        if c in row.index:
            val = row.get(c)
            if pd.notna(val) and str(val).strip().lower() not in {"", "nan", "none", "unglycosylated", "unmodified"}:
                return True
    return False


def filter_glycopeptide_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    mask = df.apply(_is_glycopeptide_row, axis=1)
    # If no rows can be confidently classified, keep the table and let the warning explain the limitation.
    return df.loc[mask].copy() if mask.any() else df.copy()



def median_center_intensity_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Median-center sample/channel intensity columns on log2 scale, then return linear scale.

    Kept for backward compatibility. New ratio functions use scale-aware log2 matrices
    directly through `to_log2_intensity_matrix`.
    """
    x = df.apply(pd.to_numeric, errors="coerce").astype(float)
    x = x.where(x > 0)
    logx = np.log2(x)
    centered = logx.subtract(logx.median(axis=0, skipna=True), axis=1)
    return np.power(2.0, centered)


def _numeric_values_from_columns(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    """Flatten numeric values from selected columns."""
    if df is None or df.empty or not cols:
        return pd.Series(dtype=float)
    available = [c for c in cols if c in df.columns]
    if not available:
        return pd.Series(dtype=float)
    raw = pd.Series(df[available].to_numpy().ravel())
    vals = pd.to_numeric(raw, errors="coerce")
    vals = vals.replace([np.inf, -np.inf], np.nan).dropna()
    return vals.astype(float)


def infer_intensity_scale(df: pd.DataFrame, int_cols: List[str]) -> str:
    """Infer whether intensity columns are raw/linear or already log2-like.

    Why this matters:
    - Total-protein tables from many pipelines often export log2-normalized channel values.
    - Glycopeptide tools often export raw/linear abundance.
    - Direct log2(glyco / protein) is invalid when the two tables are on different scales.

    Returns one of: "linear/raw", "log2-like", "ambiguous", "not detected".
    """
    vals = _numeric_values_from_columns(df, int_cols)
    if vals.empty:
        return "not detected"

    vals_nonzero = vals[vals != 0]
    if vals_nonzero.empty:
        return "ambiguous"

    q99 = float(vals_nonzero.quantile(0.99))
    q95 = float(vals_nonzero.quantile(0.95))
    med = float(vals_nonzero.median())
    vmax = float(vals_nonzero.max())
    vmin = float(vals_nonzero.min())
    frac_zero = float((vals == 0).mean())

    # Log2-normalized proteomics/TMT channels commonly sit in roughly 0-35.
    if (vmax <= 60 and q99 <= 45 and -10 <= vmin <= 45 and 0 <= med <= 30):
        return "log2-like"

    # Raw/linear abundance usually has a wider upper tail and can include zeros.
    if vmax > 100 or q99 > 60 or q95 > 50 or frac_zero > 0.005:
        return "linear/raw"

    return "ambiguous"


def intensity_scale_qc_table(
    glyco_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    g_int_cols: List[str],
    p_int_cols: List[str],
) -> pd.DataFrame:
    """Summarize intensity-column scale and distribution for QC display."""
    rows = []
    for label, df, cols in [
        ("Glycoproteome", glyco_df, g_int_cols),
        ("Total protein", prot_df, p_int_cols),
    ]:
        vals = _numeric_values_from_columns(df, cols)
        if vals.empty:
            rows.append({
                "Dataset": label,
                "Intensity columns": 0,
                "Inferred scale": "not detected",
                "Min": np.nan,
                "Median": np.nan,
                "Q99": np.nan,
                "Max": np.nan,
                "Zero values": 0,
                "Missing values": np.nan,
            })
            continue
        total_cells = len(cols) * len(df) if df is not None and not df.empty else len(vals)
        rows.append({
            "Dataset": label,
            "Intensity columns": len(cols),
            "Inferred scale": infer_intensity_scale(df, cols),
            "Min": float(vals.min()),
            "Median": float(vals.median()),
            "Q99": float(vals.quantile(0.99)),
            "Max": float(vals.max()),
            "Zero values": int((vals == 0).sum()),
            "Missing values": int(max(total_cells - vals.shape[0], 0)),
        })
    return pd.DataFrame(rows)


def _resolve_intensity_scale(df: pd.DataFrame, int_cols: List[str], scale_hint: str = "auto") -> str:
    hint = str(scale_hint or "auto").strip().lower()
    if hint in {"linear", "raw", "linear/raw", "raw/linear"}:
        return "linear/raw"
    if hint in {"log2", "log2-like", "log2_like", "logged", "log"}:
        return "log2-like"
    inferred = infer_intensity_scale(df, int_cols)
    if inferred == "ambiguous":
        # Safer default for abundance-style columns. The QC panel will still warn the user.
        return "linear/raw"
    return inferred


def to_log2_intensity_matrix(
    df: pd.DataFrame,
    int_cols: List[str],
    scale_hint: str = "auto",
    min_intensity: float = 0.0,
    median_center: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """Return a sample/channel log2-intensity matrix with cleaned sample names.

    The returned values are always log2-like. If the input appears linear/raw,
    values <= min_intensity are set to missing before log2 transformation. If the
    input appears log2-like, the values are kept on their original log2 scale.

    This prevents invalid ratios when glyco abundance is raw but total protein is
    already log2-normalized.
    """
    if df is None or df.empty or not int_cols:
        return pd.DataFrame(), "not detected"

    available = [c for c in int_cols if c in df.columns]
    if not available:
        return pd.DataFrame(), "not detected"

    native = df[available].apply(pd.to_numeric, errors="coerce").astype(float)
    native = native.replace([np.inf, -np.inf], np.nan)
    native.columns = [clean_tmt_sample(c) for c in native.columns]
    # Collapse duplicate cleaned channels if labels normalize to the same value.
    native = native.T.groupby(level=0).mean().T

    scale = _resolve_intensity_scale(df, int_cols, scale_hint=scale_hint)
    if scale == "log2-like":
        logx = native.copy()
        # For log2-like data, min_intensity is not applied as a raw abundance cutoff.
        # Non-finite values are already missing.
    elif scale == "linear/raw":
        cutoff = float(min_intensity or 0.0)
        logx = native.where(native > cutoff)
        logx = np.log2(logx)
    else:
        return pd.DataFrame(index=df.index), scale

    if median_center and not logx.empty:
        logx = logx.subtract(logx.median(axis=0, skipna=True), axis=1)

    return logx, scale


def build_differential_qc_table(
    glyco_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    g_gene_col: str,
    g_lfc_col: str,
    g_metric_col: str,
    p_gene_col: str,
    p_lfc_col: str,
    p_metric_col: str,
    glyco_alpha: float,
    prot_alpha: float,
    glyco_lfc_thr: float,
    prot_lfc_thr: float,
) -> pd.DataFrame:
    """Compact QC summary for differential-result inputs."""
    def _one(label, df, gene_col, lfc_col, metric_col, alpha, lfc_thr):
        lfc = safe_numeric(df[lfc_col]) if lfc_col in df.columns else pd.Series(dtype=float)
        metric = safe_numeric(df[metric_col]) if metric_col in df.columns else pd.Series(dtype=float)
        metric_sig = metric <= alpha
        full_sig = metric_sig & (lfc.abs() >= lfc_thr)
        return {
            "Dataset": label,
            "Rows": int(df.shape[0]),
            "Unique proteins/genes": int(df[gene_col].dropna().astype(str).str.upper().nunique()) if gene_col in df.columns else 0,
            "Metric column": metric_col,
            "log2FC median": float(lfc.median()) if lfc.notna().any() else np.nan,
            "log2FC Q05": float(lfc.quantile(0.05)) if lfc.notna().any() else np.nan,
            "log2FC Q95": float(lfc.quantile(0.95)) if lfc.notna().any() else np.nan,
            f"Metric <= alpha": int(metric_sig.sum()),
            f"Metric <= alpha (%)": float(metric_sig.mean() * 100) if len(metric_sig) else np.nan,
            f"Metric + |log2FC| cutoff": int(full_sig.sum()),
            f"Metric + |log2FC| cutoff (%)": float(full_sig.mean() * 100) if len(full_sig) else np.nan,
            "Significant up": int((full_sig & (lfc > 0)).sum()),
            "Significant down": int((full_sig & (lfc < 0)).sum()),
        }

    return pd.DataFrame([
        _one("Glycoproteome", glyco_df, g_gene_col, g_lfc_col, g_metric_col, glyco_alpha, glyco_lfc_thr),
        _one("Total protein", prot_df, p_gene_col, p_lfc_col, p_metric_col, prot_alpha, prot_lfc_thr),
    ])


def add_evidence_ranking_columns(merged_gene: pd.DataFrame) -> pd.DataFrame:
    """Add practical prioritization columns for review.

    The score is not a statistical p-value. It is a triage score that prioritizes:
    stronger glyco-protein delta, stronger glyco evidence, more supporting
    glycopeptides, and better directional consistency.
    """
    df = merged_gene.copy()
    if df.empty:
        return df

    g_metric = safe_numeric(df.get("metric_glyco_best", np.nan)).clip(lower=1e-300)
    p_metric = safe_numeric(df.get("metric_prot_best", np.nan)).clip(lower=1e-300)
    glyco_support = safe_numeric(df.get("glyco_significant_peptides", 0)).fillna(0)
    glyco_cons = safe_numeric(df.get("glyco_consistency", 0)).fillna(0)
    abs_delta = safe_numeric(df.get("Abs_Delta_log2FC", np.nan))
    abs_glyco = safe_numeric(df.get("log2FC_glyco", np.nan)).abs()

    neglog_glyco = (-np.log10(g_metric)).replace([np.inf, -np.inf], np.nan).fillna(0)
    df["Evidence_Score"] = (
        abs_delta.fillna(abs_glyco).fillna(0)
        * neglog_glyco
        * np.log1p(glyco_support)
        * glyco_cons.clip(lower=0, upper=1)
    )
    df["Protein_Context_Strength"] = np.where(
        safe_numeric(df.get("log2FC_prot", np.nan)).notna(),
        -np.log10(p_metric),
        np.nan,
    )

    df["Evidence_Tier"] = "Tier 4 - background / not prioritized"
    high_glyco_bio = df.get("Integration_Priority", "").astype(str).str.contains(
        "High glyco-biology priority", case=False, na=False
    )
    matched_protein = safe_numeric(df.get("log2FC_prot", np.nan)).notna()
    enough_support = glyco_support >= 2
    strong_delta = abs_delta >= 1.0
    consistent = glyco_cons >= 0.67

    df.loc[high_glyco_bio & matched_protein & enough_support & strong_delta & consistent, "Evidence_Tier"] = (
        "Tier 1 - glyco-specific/discordant with protein context"
    )
    df.loc[high_glyco_bio & enough_support & consistent & (df["Evidence_Tier"] == "Tier 4 - background / not prioritized"), "Evidence_Tier"] = (
        "Tier 2 - glyco-priority, needs targeted review"
    )
    df.loc[
        df.get("Biological_Interpretation", "").astype(str).str.contains("Protein-abundance driven|Protein-dominant|matches protein trend", case=False, na=False),
        "Evidence_Tier"
    ] = "Tier 3 - mostly protein-abundance explained"
    df.loc[
        df.get("Biological_Interpretation", "").astype(str).str.contains("Protein-only", case=False, na=False),
        "Evidence_Tier"
    ] = "Protein-only context"

    return df

def compute_significance_flags(df: pd.DataFrame, lfc_col: str, metric_col: str, alpha: float, lfc_thr: float) -> pd.Series:
    return (safe_numeric(df[lfc_col]).abs() >= lfc_thr) & (safe_numeric(df[metric_col]) <= alpha)

def majority_direction(values: pd.Series) -> str:
    vals = safe_numeric(values).dropna()
    if vals.empty:
        return "No data"
    pos = (vals > 0).sum()
    neg = (vals < 0).sum()
    if pos == neg:
        return "Mixed"
    return "Up" if pos > neg else "Down"

def directional_consistency(values: pd.Series) -> float:
    vals = safe_numeric(values).dropna()
    if vals.empty:
        return np.nan
    pos = (vals > 0).sum()
    neg = (vals < 0).sum()
    if pos + neg == 0:
        return np.nan
    return max(pos, neg) / (pos + neg)

def _direction_from_counts(n_obs: pd.Series, pos: pd.Series, neg: pd.Series) -> pd.Series:
    """Vectorized majority_direction(): 'No data' / 'Mixed' / 'Up' / 'Down'."""
    out = np.where(pos > neg, "Up", np.where(neg > pos, "Down", "Mixed"))
    out = np.where(n_obs.to_numpy() == 0, "No data", out)
    return pd.Series(out, index=n_obs.index)


def _consistency_from_counts(n_obs: pd.Series, pos: pd.Series, neg: pd.Series) -> pd.Series:
    """Vectorized directional_consistency()."""
    tot = (pos + neg).astype(float)
    val = np.maximum(pos, neg) / tot.where(tot > 0)
    return val.where(n_obs > 0)


def _signed_counts(values: pd.Series, keys: pd.Series, index: pd.Index):
    """Per-group number of non-missing, positive and negative values."""
    df = pd.DataFrame({"k": keys.to_numpy(), "v": values.to_numpy()})
    grp = df.groupby("k", sort=True)["v"]
    n_obs = grp.count().reindex(index, fill_value=0)
    pos = df.assign(v=df["v"] > 0).groupby("k", sort=True)["v"].sum().reindex(index, fill_value=0)
    neg = df.assign(v=df["v"] < 0).groupby("k", sort=True)["v"].sum().reindex(index, fill_value=0)
    return n_obs, pos.astype(int), neg.astype(int)


def summarize_site_level_glyco(
    df: pd.DataFrame,
    gene_col: str,
    lfc_col: str,
    metric_col: str,
    peptide_col: Optional[str],
    alpha: float,
    lfc_thr: float,
) -> pd.DataFrame:
    """Summarize glycopeptides at gene+glycosite level before gene roll-up.

    Vectorized (pandas groupby) version of the earlier per-group apply. Same
    output columns and values, but about 100x faster: the earlier version took
    ~30 s for 20,000 glycopeptides and ran again on every click.
    """
    if "GeneKey" not in df.columns:
        df = standardize_gene(df, gene_col)
    if "GlycositeKey" not in df.columns:
        df = add_glycosite_key(df, detect_glycosite_col(df), peptide_col)

    g = df.dropna(subset=["GeneKey", "GlycositeKey"]).copy()
    g = g[g["GeneKey"].astype(str).str.strip() != ""]
    if g.empty:
        return pd.DataFrame()
    g[lfc_col] = safe_numeric(g[lfc_col])
    g[metric_col] = safe_numeric(g[metric_col])
    g["Sig_this_row"] = compute_significance_flags(g, lfc_col, metric_col, alpha, lfc_thr)
    feat_col = peptide_col if peptide_col else gene_col
    if "Glycosite" not in g.columns:
        g["Glycosite"] = "UnknownSite"

    key = g["GlycositeKey"]
    grp = g.groupby("GlycositeKey", sort=True)
    idx = grp.size().index
    sig = g[g["Sig_this_row"]]
    sig_grp = sig.groupby("GlycositeKey", sort=True)

    n_sig = sig_grp.size().reindex(idx, fill_value=0)
    med_all = grp[lfc_col].median()
    med_sig = sig_grp[lfc_col].median().reindex(idx)
    n_all, pos_all, neg_all = _signed_counts(g[lfc_col], key, idx)
    n_s, pos_s, neg_s = _signed_counts(sig[lfc_col], sig["GlycositeKey"], idx)
    use_sig = n_sig > 0

    firsts = grp[["GeneKey", gene_col, "Glycosite"]].first()
    out = pd.DataFrame({
        "Gene": firsts["GeneKey"],
        "GeneName_glyco": firsts[gene_col],
        "GlycositeKey": idx.astype(str),
        "Glycosite": firsts["Glycosite"],
        "site_log2FC_glyco": med_sig.where(use_sig, med_all),
        "site_metric_glyco_best": grp[metric_col].min(),
        "site_metric_glyco_median": grp[metric_col].median(),
        "site_glycopeptide_count": grp.size().astype(int),
        "site_unique_features": g[feat_col].astype(str).groupby(key, sort=True).nunique().astype(int),
        "site_significant_peptides": n_sig.astype(int),
        "site_direction": _direction_from_counts(
            n_s.where(use_sig, n_all), pos_s.where(use_sig, pos_all), neg_s.where(use_sig, neg_all)
        ),
        "site_consistency": _consistency_from_counts(n_all, pos_all, neg_all),
        "site_consistency_sig": _consistency_from_counts(n_s, pos_s, neg_s).where(use_sig),
        "site_multi_gene_rows": grp["HasMultiGeneAssignment"].sum().astype(int),
        "site_has_multigene_assignment": grp["HasMultiGeneAssignment"].any().astype(bool),
    }, index=idx)
    return out.reset_index(drop=True)


def summarize_gene_level_glyco(
    df: pd.DataFrame,
    gene_col: str,
    lfc_col: str,
    metric_col: str,
    peptide_col: Optional[str],
    alpha: float,
    lfc_thr: float,
) -> pd.DataFrame:
    """Roll site-level summaries up to gene-level without hiding site heterogeneity (vectorized)."""
    site_df = summarize_site_level_glyco(df, gene_col, lfc_col, metric_col, peptide_col, alpha, lfc_thr)
    if site_df.empty:
        return site_df
    site_df["Site_sig"] = compute_significance_flags(site_df, "site_log2FC_glyco", "site_metric_glyco_best", alpha, lfc_thr)

    key = site_df["Gene"]
    grp = site_df.groupby("Gene", sort=True)
    idx = grp.size().index
    sig = site_df[site_df["Site_sig"]]
    sig_grp = sig.groupby("Gene", sort=True)
    n_sig = sig_grp.size().reindex(idx, fill_value=0)
    use_sig = n_sig > 0
    lfc = "site_log2FC_glyco"
    med_all = grp[lfc].median()
    med_sig = sig_grp[lfc].median().reindex(idx)
    n_all, pos_all, neg_all = _signed_counts(site_df[lfc], key, idx)
    n_s, pos_s, neg_s = _signed_counts(sig[lfc], sig["Gene"], idx)

    dirs = site_df["site_direction"].astype(str)
    has_up = (dirs == "Up").groupby(key, sort=True).any()
    has_down = (dirs == "Down").groupby(key, sort=True).any()
    has_mixed = (dirs == "Mixed").groupby(key, sort=True).any()

    out = pd.DataFrame({
        "Gene": idx.astype(str),
        "GeneName_glyco": grp["GeneName_glyco"].first(),
        "log2FC_glyco": med_sig.where(use_sig, med_all),
        "log2FC_glyco_mean_all": grp[lfc].mean(),
        "log2FC_glyco_median_all": med_all,
        "metric_glyco_best": grp["site_metric_glyco_best"].min(),
        "metric_glyco_median": grp["site_metric_glyco_best"].median(),
        "glyco_site_count": grp["GlycositeKey"].nunique().astype(int),
        "glyco_site_keys": grp["GlycositeKey"].apply(lambda s: "; ".join(s.astype(str).head(20))),
        "glyco_site_direction_mixed": ((has_up & has_down) | has_mixed).astype(bool),
        "glyco_peptide_count": grp["site_glycopeptide_count"].sum().astype(int),
        "glyco_unique_features": grp["site_unique_features"].sum().astype(int),
        "glyco_significant_peptides": grp["site_significant_peptides"].sum().astype(int),
        "glyco_significant_sites": sig_grp["GlycositeKey"].nunique().reindex(idx, fill_value=0).astype(int),
        "glyco_direction": _direction_from_counts(
            n_s.where(use_sig, n_all), pos_s.where(use_sig, pos_all), neg_s.where(use_sig, neg_all)
        ),
        "glyco_consistency": _consistency_from_counts(n_all, pos_all, neg_all),
        "glyco_consistency_sig": _consistency_from_counts(n_s, pos_s, neg_s).where(use_sig),
        "glyco_multi_gene_rows": grp["site_multi_gene_rows"].sum().astype(int),
        "glyco_has_multigene_assignment": grp["site_has_multigene_assignment"].any().astype(bool),
    }, index=idx)
    return out.reset_index(drop=True)

def summarize_gene_level_prot(
    df: pd.DataFrame,
    gene_col: str,
    lfc_col: str,
    metric_col: str,
    protein_col: Optional[str],
    alpha: float,
    lfc_thr: float,
) -> pd.DataFrame:
    """Fast vectorized protein-level gene summary for large TP tables."""
    if "GeneKey" not in df.columns:
        df = standardize_gene(df, gene_col)

    p = df.dropna(subset=["GeneKey"]).copy()
    p = p[p["GeneKey"].astype(str).str.strip() != ""]
    if p.empty:
        return pd.DataFrame()

    p[lfc_col] = safe_numeric(p[lfc_col])
    p[metric_col] = safe_numeric(p[metric_col])
    p["Sig_this_row"] = compute_significance_flags(p, lfc_col, metric_col, alpha, lfc_thr)
    feat_col = protein_col if protein_col and protein_col in p.columns else gene_col

    grouped = p.groupby("GeneKey", dropna=True, sort=False)
    out = grouped.agg(
        GeneName_prot=(gene_col, "first"),
        log2FC_prot_mean_all=(lfc_col, "mean"),
        log2FC_prot_median_all=(lfc_col, "median"),
        metric_prot_best=(metric_col, "min"),
        metric_prot_median=(metric_col, "median"),
        prot_feature_count=(lfc_col, "size"),
        prot_unique_features=(feat_col, pd.Series.nunique),
        prot_significant_features=("Sig_this_row", "sum"),
    ).reset_index().rename(columns={"GeneKey": "Gene"})

    sig_median = p[p["Sig_this_row"]].groupby("GeneKey", sort=False)[lfc_col].median()
    out["log2FC_prot"] = out["Gene"].map(sig_median).combine_first(out["log2FC_prot_median_all"])

    all_pos = grouped[lfc_col].apply(lambda x: (safe_numeric(x) > 0).sum())
    all_neg = grouped[lfc_col].apply(lambda x: (safe_numeric(x) < 0).sum())
    sig_grouped = p[p["Sig_this_row"]].groupby("GeneKey", dropna=True, sort=False)
    sig_pos = sig_grouped[lfc_col].apply(lambda x: (safe_numeric(x) > 0).sum()) if p["Sig_this_row"].any() else pd.Series(dtype=float)
    sig_neg = sig_grouped[lfc_col].apply(lambda x: (safe_numeric(x) < 0).sum()) if p["Sig_this_row"].any() else pd.Series(dtype=float)

    def _direction_for_gene(gene: str) -> str:
        sp = int(sig_pos.get(gene, 0))
        sn = int(sig_neg.get(gene, 0))
        if sp + sn == 0:
            sp = int(all_pos.get(gene, 0))
            sn = int(all_neg.get(gene, 0))
        if sp + sn == 0:
            return "No data"
        if sp == sn:
            return "Mixed"
        return "Up" if sp > sn else "Down"

    def _consistency_for_gene(gene: str) -> float:
        ap = int(all_pos.get(gene, 0))
        an = int(all_neg.get(gene, 0))
        if ap + an == 0:
            return np.nan
        return max(ap, an) / (ap + an)

    out["prot_direction"] = out["Gene"].astype(str).map(_direction_for_gene)
    out["prot_consistency"] = out["Gene"].astype(str).map(_consistency_for_gene)
    return out

def classify_concordance(row: pd.Series) -> str:
    sg = bool(row.get("Sig_glyco", False))
    sp = bool(row.get("Sig_prot", False))
    dg = row.get("glyco_direction", "No data")
    dp = row.get("prot_direction", "No data")

    if sg and sp:
        if dg == "Up" and dp == "Up":
            return "Concordant Up"
        if dg == "Down" and dp == "Down":
            return "Concordant Down"
        if dg == "Up" and dp == "Down":
            return "Discordant: Glyco Up / Protein Down"
        if dg == "Down" and dp == "Up":
            return "Discordant: Glyco Down / Protein Up"
        return "Both Significant (Mixed Direction)"
    if sg:
        if pd.isna(row.get("log2FC_prot", np.nan)):
            # The protein is not in the protein table: protein abundance cannot be ruled out.
            return f"Glyco-only, protein not measured {dg}" if dg in {"Up", "Down"} else "Glyco-only, protein not measured"
        return f"Glyco-specific {dg}" if dg in {"Up", "Down"} else "Glyco-specific"
    if sp:
        return f"Protein-specific {dp}" if dp in {"Up", "Down"} else "Protein-specific"
    return "Non-significant"

def color_map_status() -> Dict[str, str]:
    return {
        "Concordant Up": "#1b9e77",
        "Concordant Down": "#66a61e",
        "Discordant: Glyco Up / Protein Down": "#d95f02",
        "Discordant: Glyco Down / Protein Up": "#7570b3",
        "Both Significant (Mixed Direction)": "#e7298a",
        "Glyco-specific Up": "#1f78b4",
        "Glyco-specific Down": "#a6cee3",
        "Protein-specific Up": "#e41a1c",
        "Protein-specific Down": "#fbb4ae",
        "Glyco-specific": "#1f78b4",
        "Glyco-only, protein not measured Up": "#6a9fc8",
        "Glyco-only, protein not measured Down": "#c6dbef",
        "Glyco-only, protein not measured": "#6a9fc8",
        "Protein-specific": "#e41a1c",
        "Non-significant": "#999999",
    }


def build_long_ratio_df(
    glyco_sub: pd.DataFrame,
    prot_sub: pd.DataFrame,
    g_int_cols: List[str],
    p_int_cols: List[str],
    min_intensity: float = 1.0,
    median_center: bool = False,
    glycopeptide_only: bool = True,
    glyco_scale: str = "auto",
    protein_scale: str = "auto",
) -> pd.DataFrame:
    """Build a channel-wise scale-aware log2 glyco-minus-protein table.

    Older versions calculated log2(mean glyco abundance / mean protein abundance)
    directly. That is unsafe when one input is raw/linear and the other is already
    log2-normalized. This function first puts both matrices on log2 scale, then
    subtracts protein from glyco.
    """
    if glyco_sub.empty or prot_sub.empty or not g_int_cols or not p_int_cols:
        return pd.DataFrame()

    g_use = filter_glycopeptide_rows(glyco_sub) if glycopeptide_only else glyco_sub.copy()
    if g_use.empty:
        return pd.DataFrame()

    g_log, g_scale_used = to_log2_intensity_matrix(
        g_use, g_int_cols, scale_hint=glyco_scale, min_intensity=min_intensity, median_center=median_center
    )
    p_log, p_scale_used = to_log2_intensity_matrix(
        prot_sub, p_int_cols, scale_hint=protein_scale, min_intensity=min_intensity, median_center=median_center
    )

    if g_log.empty or p_log.empty:
        return pd.DataFrame()

    mean_g = g_log.mean(axis=0, skipna=True)
    mean_p = p_log.mean(axis=0, skipna=True)

    shared = [c for c in mean_g.index if c in mean_p.index]
    rows = []
    for ch in shared:
        gv, pv = mean_g[ch], mean_p[ch]
        if pd.isna(gv) or pd.isna(pv):
            continue
        rows.append({
            "Sample": ch,
            "Glyco_log2_signal": float(gv),
            "Protein_log2_signal": float(pv),
            "log2Ratio": float(gv - pv),
            "Glyco_input_scale": g_scale_used,
            "Protein_input_scale": p_scale_used,
            "Median_centered": bool(median_center),
        })
    return pd.DataFrame(rows)


def build_global_ratio_matrix(
    merged_gene: pd.DataFrame,
    glyco_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    g_int_cols: List[str],
    p_int_cols: List[str],
    min_intensity: float = 1.0,
    median_center: bool = False,
    glycopeptide_only: bool = True,
    glyco_scale: str = "auto",
    protein_scale: str = "auto",
) -> pd.DataFrame:
    """Fast gene x sample scale-aware log2(Glyco) - log2(Protein) matrix.

    This is not absolute glycan occupancy. It is a relative signal ratio after
    both tables are converted to a comparable log2 scale.
    """
    if merged_gene.empty or glyco_df.empty or prot_df.empty or not g_int_cols or not p_int_cols:
        return pd.DataFrame()

    g_use = filter_glycopeptide_rows(glyco_df) if glycopeptide_only else glyco_df.copy()
    p_use = prot_df.copy()
    if g_use.empty or p_use.empty or "GeneKey" not in g_use.columns or "GeneKey" not in p_use.columns:
        return pd.DataFrame()

    def _gene_log_mean_matrix(df: pd.DataFrame, int_cols: List[str], scale_hint: str) -> pd.DataFrame:
        logx, _scale_used = to_log2_intensity_matrix(
            df, int_cols, scale_hint=scale_hint, min_intensity=min_intensity, median_center=median_center
        )
        if logx.empty:
            return pd.DataFrame()
        logx["GeneKey"] = df["GeneKey"].astype(str).values
        return logx.groupby("GeneKey", dropna=True, sort=False).mean(numeric_only=True)

    g_mean = _gene_log_mean_matrix(g_use, g_int_cols, glyco_scale)
    p_mean = _gene_log_mean_matrix(p_use, p_int_cols, protein_scale)

    if g_mean.empty or p_mean.empty:
        return pd.DataFrame()

    candidate_genes = set(merged_gene["Gene"].dropna().astype(str))
    shared_genes = [g for g in g_mean.index.astype(str) if g in p_mean.index.astype(str) and g in candidate_genes]
    shared_cols = [c for c in g_mean.columns if c in p_mean.columns]
    if not shared_genes or not shared_cols:
        return pd.DataFrame()

    g_sub = g_mean.loc[shared_genes, shared_cols].astype(float)
    p_sub = p_mean.loc[shared_genes, shared_cols].astype(float)
    ratio = (g_sub - p_sub).dropna(axis=0, how="all")
    ratio.index.name = "Gene"
    return ratio

def build_ratio_consistency_table(ratio_mat: pd.DataFrame) -> pd.DataFrame:
    if ratio_mat is None or ratio_mat.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=ratio_mat.index)
    out["mean_log2Ratio"] = ratio_mat.mean(axis=1, skipna=True)
    out["median_log2Ratio"] = ratio_mat.median(axis=1, skipna=True)
    out["sd_log2Ratio"] = ratio_mat.std(axis=1, skipna=True)
    out["cv_abs_log2Ratio"] = out["sd_log2Ratio"] / out["mean_log2Ratio"].abs().replace(0, np.nan)
    out["n_samples"] = ratio_mat.notna().sum(axis=1)
    out["n_up_samples"] = (ratio_mat > 0).sum(axis=1)
    out["n_down_samples"] = (ratio_mat < 0).sum(axis=1)
    denom = (out["n_up_samples"] + out["n_down_samples"]).replace(0, np.nan)
    out["sample_direction_consistency"] = out[["n_up_samples", "n_down_samples"]].max(axis=1) / denom
    out["sample_direction"] = np.where(out["n_up_samples"] > out["n_down_samples"], "Up", np.where(out["n_down_samples"] > out["n_up_samples"], "Down", "Mixed"))
    return out.reset_index().rename(columns={"index": "Gene"})


def parse_gene_set_file(uploaded_file) -> Dict[str, set]:
    """Parse GMT or two-column CSV/TSV gene set files."""
    if uploaded_file is None:
        return {}
    raw = uploaded_file.getvalue().decode("utf-8", errors="ignore")
    gene_sets: Dict[str, set] = {}
    name = uploaded_file.name.lower()
    if name.endswith(".gmt"):
        for line in raw.splitlines():
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                gene_sets[parts[0]] = {g.strip().upper() for g in parts[2:] if g.strip()}
    else:
        sep = "\t" if name.endswith((".tsv", ".txt")) else ","
        df = pd.read_csv(io.StringIO(raw), sep=sep)
        if df.shape[1] >= 2:
            set_col, gene_col = df.columns[:2]
            for set_name, sub in df.groupby(set_col):
                gene_sets[str(set_name)] = {str(g).strip().upper() for g in sub[gene_col].dropna() if str(g).strip()}
    return {k: v for k, v in gene_sets.items() if v}



def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Monotonic Benjamini-Hochberg FDR correction."""
    p = pd.to_numeric(p_values, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna()
    if valid.empty:
        return out
    order = valid.sort_values().index
    ranked = valid.loc[order].to_numpy()
    m = float(len(ranked))
    q = ranked * m / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out.loc[order] = np.clip(q, 0, 1)
    return out


def run_simple_fisher_enrichment(selected_genes: set, background_genes: set, gene_sets: Dict[str, set]) -> pd.DataFrame:
    selected_genes = {g.upper() for g in selected_genes if g}
    background_genes = {g.upper() for g in background_genes if g}
    if not selected_genes or not background_genes or not gene_sets:
        return pd.DataFrame()
    rows = []
    for name, genes in gene_sets.items():
        gs = {g.upper() for g in genes} & background_genes
        if not gs:
            continue
        a = len(selected_genes & gs)
        b = len(selected_genes - gs)
        c = len(gs - selected_genes)
        d = max(len(background_genes - selected_genes - gs), 0)
        if a == 0:
            continue
        odds, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append({
            "GeneSet": name,
            "Overlap": a,
            "SetSizeInBackground": len(gs),
            "SelectedGenes": len(selected_genes),
            "OddsRatio": odds,
            "p_value": pval,
            "Genes": ";".join(sorted(selected_genes & gs)),
        })
    out = pd.DataFrame(rows).sort_values("p_value") if rows else pd.DataFrame()
    if not out.empty:
        out["FDR_BH"] = benjamini_hochberg(out["p_value"])
    return out

def create_side_by_side_waterfall_html_table_export(
    wfl,
    disp_df,
    html_table,
    g_lfc_col,
    metric_col,
    sig_alpha,
    log2fc_thr,
    img_dir=None,
    gene_col=None,
    pep_col=None
):
    from io import BytesIO
    import base64
    import textwrap
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont
    import pandas as pd
    import numpy as np

    # -----------------------------
    # 1. Create waterfall plot PNG
    # -----------------------------
    fig, ax = plt.subplots(figsize=(8, 7))

    color_map = {
        **gpi_status_colors(),
    }

    for status, sub in wfl.groupby("Status"):
        ax.scatter(
            sub["Rank"],
            sub[g_lfc_col],
            s=22,
            alpha=0.85,
            color=color_map.get(status, "#999999"),
            label=status
        )

    label_df = wfl.dropna(subset=["Point_ID"]).copy()

    if not label_df.empty:
        # Move numeric labels to the side of each point so they do not cover the dot.
        x_span = max(float(wfl["Rank"].max() - wfl["Rank"].min()), 1.0)
        x_offset = x_span * 0.05

        for _, row in label_df.iterrows():
            x0 = row["Rank"]
            y0 = row[g_lfc_col]
            x1 = x0 + x_offset

            ax.plot([x0, x1], [y0, y0], color="gray", linewidth=0.6, alpha=0.8)
            ax.text(
                x1,
                y0,
                str(int(row["Point_ID"])),
                fontsize=figure_style.WATERFALL_POINT_ID,
                ha="left",
                va="center",
                fontweight="bold",
                color="black",
            )

    ax.axhline(0, color="black", linewidth=1)
    ax.axhline(log2fc_thr, color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(-log2fc_thr, color="gray", linestyle="--", linewidth=0.8)

    ax.set_title(
        f"Glycopeptide ({metric_col} < {sig_alpha}, |log2FC| > {log2fc_thr})"
    )
    ax.set_xlabel("Glycopeptide Rank")
    ax.set_ylabel("log$_2$ Fold-Change")
    # Axis lines only. This plot used to turn the top and right spines on, so
    # it sat in a full box while the glyco waterfall did not.
    figure_style.clean_spines(ax)
    figure_style.style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    plot_png = BytesIO()
    fig.savefig(plot_png, format="png", dpi=300, bbox_inches="tight")
    plot_png.seek(0)
    plt.close(fig)

    plot_img = Image.open(plot_png).convert("RGB")

    # -----------------------------
    # 2. Build table as image
    # -----------------------------
    table_df = disp_df.copy()

    W = 1500
    row_h = 205
    header_h = 60
    pad = 18

    table_h = header_h + max(1, len(table_df)) * row_h + 40
    table_img = Image.new("RGB", (W, table_h), "white")
    draw = ImageDraw.Draw(table_img)

    try:
        font = ImageFont.truetype("Arial.ttf", 24)
        font_bold = ImageFont.truetype("Arial Bold.ttf", 26)
        font_small = ImageFont.truetype("Arial.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
        font_bold = ImageFont.load_default()
        font_small = ImageFont.load_default()

    cols = {
        "No.": 70,
        "Gene": 170,
        "Peptide / Glycan": 650,
        "Prosite": 180,
        "log2FC": 130,
        metric_col: 190,
    }

    x_positions = {}
    x = pad
    for c, width in cols.items():
        x_positions[c] = x
        x += width

    # Header
    draw.rectangle([0, 0, W, header_h], fill="#f8f9fa")

    for c, xpos in x_positions.items():
        draw.text((xpos, 18), c, fill="#495057", font=font_bold)

    y = header_h

    for _, row in table_df.iterrows():
        draw.line((0, y, W, y), fill="#e9ecef", width=2)

        point_num = int(row.get("Point_ID", 0)) if pd.notna(row.get("Point_ID", np.nan)) else ""
        gene_raw = str(row.get(gene_col, row.get("GeneKey", "Unknown")))
        pep_raw = str(row.get(pep_col, row.get("Peptide", "Unknown")))
        gene = html_lib.escape(gene_raw)
        pep = html_lib.escape(pep_raw)
        site_raw = str(row.get("ProSites", row.get("Glycosite", "")))
        site = html_lib.escape(site_raw)

        lfc = float(row.get(g_lfc_col, 0.0))
        sig_val = float(row.get(metric_col, 1.0))

        glycan = row.get(
            "Glycan(H,N,A,F)",
            row.get("Glycan", row.get("Glycan_Composition", ""))
        )
        glycan_text = "" if pd.isna(glycan) else str(glycan)

        lfc_color = "#d62728" if lfc > 0 else "#1f77b4"

        draw.text((x_positions["No."], y + 45), str(point_num), fill="black", font=font_bold)
        draw.text((x_positions["Gene"], y + 45), gene, fill="black", font=font_bold)

        pglyco_annotation = str(row.get("P.Glyco.Site", row.get("pGlyco Annotation", row.get("GlycoAnnotation", ""))))
        if pglyco_annotation.lower() in ["nan", "none"]:
            pglyco_annotation = ""

        # Glycan image first
        glycan_x = x_positions["Peptide / Glycan"]
        if img_dir is not None:
            img_path = find_glycan_image(glycan, img_dir)
            if img_path:
                try:
                    gly_img = Image.open(img_path).convert("RGBA")
                    gly_img.thumbnail((210, 58))
                    table_img.paste(gly_img, (glycan_x, y + 8), gly_img)
                except Exception:
                    pass

        # Glycan composition second, from glyco input table
        glycan_lines = textwrap.wrap(f"Glycan: {glycan_text}", width=54)
        for j, line in enumerate(glycan_lines[:2]):
            draw.text(
                (glycan_x, y + 70 + j * 22),
                line,
                fill="#333333",
                font=font_small
            )

        # pGlyco annotation third
        pglyco_y = y + 118
        if pglyco_annotation:
            pglyco_lines = textwrap.wrap(f"pGlyco: {pglyco_annotation}", width=54)
            for j, line in enumerate(pglyco_lines[:1]):
                draw.text(
                    (glycan_x, pglyco_y + j * 22),
                    line,
                    fill="#666666",
                    font=font_small
                )

        # Peptide name fourth
        pep_lines = textwrap.wrap(pep, width=54)
        for j, line in enumerate(pep_lines[:2]):
            draw.text(
                (glycan_x, y + 145 + j * 24),
                line,
                fill="black",
                font=font_small
            )

        draw.text((x_positions["Prosite"], y + 85), site, fill="black", font=font)
        draw.text((x_positions["log2FC"], y + 85), f"{lfc:+.2f}", fill=lfc_color, font=font_bold)
        draw.text((x_positions[metric_col], y + 85), f"{sig_val:.2e}", fill="black", font=font)

        y += row_h

    draw.line((0, y, W, y), fill="#e9ecef", width=2)

    # -----------------------------
    # 3. Combine side-by-side
    # -----------------------------
    target_h = max(plot_img.height, table_img.height)

    plot_ratio = target_h / plot_img.height
    plot_resized = plot_img.resize(
        (int(plot_img.width * plot_ratio), target_h)
    )

    table_ratio = target_h / table_img.height
    table_resized = table_img.resize(
        (int(table_img.width * table_ratio), target_h)
    )

    gap = 40
    combined_w = plot_resized.width + table_resized.width + gap
    combined_h = target_h

    combined = Image.new("RGB", (combined_w, combined_h), "white")
    combined.paste(plot_resized, (0, 0))
    combined.paste(table_resized, (plot_resized.width + gap, 0))

    png_out = BytesIO()
    combined.save(png_out, format="PNG", dpi=(300, 300))
    png_out.seek(0)

    # -----------------------------
    # 4. SVG fallback as embedded PNG
    # -----------------------------
    png_b64 = base64.b64encode(png_out.getvalue()).decode("utf-8")

    svg_text = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{combined_w}" height="{combined_h}">
        <image href="data:image/png;base64,{png_b64}" width="{combined_w}" height="{combined_h}"/>
    </svg>
    """

    return png_out.getvalue(), svg_text.encode("utf-8")


# -----------------------------------------------------------------------------
# Glycoprotein-first interpretation helpers
# -----------------------------------------------------------------------------
GPI_TARGET_VIEWS = [
    "Glycopeptide evidence",
    "Protein vs glycopeptide",
    "Abundance by site",
    "Protein-normalized ratios",
    "Integrated summary",
    "Site-glycan matrix",
    "Raw tables",
]


def build_protein_vs_glycopeptide_figure(
    merged_gene: pd.DataFrame,
    glyco_df: pd.DataFrame,
    g_lfc_col: str,
    g_metric_col: str,
    highlight_genes=None,
    label_n: int = 12,
    label_by: str = "divergence",
    glyco_alpha: float = 0.05,
    x_limits=None,
):
    """
    Every glycopeptide against the fold change of the protein it came from.

    One dot per glycopeptide. Its height is that glycopeptide's own log2 fold
    change; its left-right position is the fold change of its parent protein.
    So each protein is a vertical column of dots, and the column says how much
    its glycopeptides disagree with it.

    A column sitting well above or below the zero line while its protein is at
    zero is glycosylation changing without the protein changing, which is the
    whole point of the comparison. A column that tracks the diagonal is a
    protein change that the glycopeptides merely follow.

    Returns (figure, table) or (None, empty) when nothing can be plotted.
    """
    if merged_gene.empty or glyco_df.empty or "GeneKey" not in glyco_df.columns:
        return None, pd.DataFrame()

    protein_fc = (
        merged_gene.dropna(subset=["log2FC_prot"])
        .drop_duplicates(subset=["Gene"])
        .set_index("Gene")
    )
    if protein_fc.empty:
        return None, pd.DataFrame()

    points = glyco_df[glyco_df["GeneKey"].isin(protein_fc.index)].copy()
    points["Glyco_log2FC"] = safe_numeric(points[g_lfc_col])
    points["Metric"] = (safe_numeric(points[g_metric_col])
                        if g_metric_col in points.columns else np.nan)
    points["Protein_log2FC"] = points["GeneKey"].map(protein_fc["log2FC_prot"])
    points["Gene"] = points["GeneKey"].map(
        protein_fc["DisplayGeneName"]
        if "DisplayGeneName" in protein_fc.columns else protein_fc.index.to_series()
    ).fillna(points["GeneKey"])
    points = points.dropna(subset=["Glyco_log2FC", "Protein_log2FC"])
    if points.empty:
        return None, pd.DataFrame()

    fig, ax = plt.subplots(figsize=(12.0, 7.5))
    figure_style.clean_spines(ax)
    ax.axhline(0, color="#777777", ls="--", lw=1.1)
    ax.axvline(0, color="#777777", ls="--", lw=1.1)

    ax.scatter(points["Protein_log2FC"], points["Glyco_log2FC"],
               s=22, color="#1a1a1a", alpha=0.75, edgecolors="none", zorder=2)

    # Which genes get named. Divergence is the default because a column far
    # from the diagonal is what the plot is for; the other two are there for
    # when the question is about the strongest evidence or the widest spread.
    summary = (
        points.groupby("Gene")
        .agg(Protein_log2FC=("Protein_log2FC", "first"),
             Glyco_median=("Glyco_log2FC", "median"),
             Glyco_max=("Glyco_log2FC", "max"),
             Glyco_min=("Glyco_log2FC", "min"),
             Glycopeptides=("Glyco_log2FC", "size"),
             Best_metric=("Metric", "min"))
        .reset_index()
    )
    summary["Divergence"] = (summary["Glyco_median"] - summary["Protein_log2FC"]).abs()
    summary["Spread"] = summary["Glyco_max"] - summary["Glyco_min"]

    if highlight_genes:
        wanted = {str(g) for g in highlight_genes}
        chosen = summary[summary["Gene"].astype(str).isin(wanted)]
    elif label_by == "evidence":
        chosen = summary.sort_values("Best_metric", na_position="last").head(label_n)
    elif label_by == "spread":
        chosen = summary.sort_values("Spread", ascending=False).head(label_n)
    else:
        chosen = summary.sort_values("Divergence", ascending=False).head(label_n)

    if not chosen.empty:
        # Labels along the top on a dashed leader, as in the figure this plot
        # was asked to reproduce. They are laid out left to right in x order
        # and stacked in two rows so neighbouring names cannot touch.
        chosen = chosen.sort_values("Protein_log2FC").reset_index(drop=True)
        y_top = float(points["Glyco_log2FC"].max())
        y_bottom = float(points["Glyco_log2FC"].min())
        span = (y_top - y_bottom) or 1.0

        for position, row in chosen.iterrows():
            tier = position % 2
            label_y = y_top + span * (0.10 + 0.09 * tier)
            anchor_y = float(
                points.loc[points["Gene"] == row["Gene"], "Glyco_log2FC"].max())
            ax.plot([row["Protein_log2FC"], row["Protein_log2FC"]],
                    [anchor_y + span * 0.02, label_y - span * 0.025],
                    color="#d62728", ls="--", lw=1.0, zorder=1)
            ax.text(row["Protein_log2FC"], label_y, str(row["Gene"]),
                    ha="center", va="bottom", rotation=0,
                    fontsize=figure_style.ANNOTATION,
                    fontweight=figure_style.LABEL_WEIGHT, color="black")

        ax.set_ylim(y_bottom - span * 0.08, y_top + span * 0.30)

    if x_limits:
        ax.set_xlim(*x_limits)

    ax.set_xlabel("log$_2$ fold-change protein", fontsize=figure_style.AXIS_LABEL,
                  fontweight=figure_style.LABEL_WEIGHT)
    ax.set_ylabel("log$_2$ fold-change glycopeptide",
                  fontsize=figure_style.AXIS_LABEL,
                  fontweight=figure_style.LABEL_WEIGHT)
    ax.set_title("Protein levels vs glycopeptide levels",
                 fontsize=figure_style.FIGURE_TITLE,
                 fontweight=figure_style.LABEL_WEIGHT, pad=14)
    figure_style.style_axes(ax)
    fig.tight_layout()

    table = summary.sort_values("Divergence", ascending=False)
    return fig, table


def detect_glycan_col(df: pd.DataFrame) -> Optional[str]:
    """Find a likely glycan composition/structure column."""
    candidates = [
        "Glycan(H,N,A,F)", "Glycan", "Glycan_Composition", "Glycan Composition",
        "GlycoAnnotation", "pGlyco Annotation", "P.Glyco.Annotation", "Structure",
        "GlycanStructure", "Glycan Structure",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if re.search(r"(?i)(glycan|glyco.*annotation|composition|structure)", str(c)):
            return c
    return None



def add_biological_interpretation_columns(merged_gene: pd.DataFrame, delta_thr: float = 0.5) -> pd.DataFrame:
    """Add protein-normalized biological interpretation classes.

    Main rule:
    - Start from glyco evidence.
    - Use total protein as context, not as a replacement for site/glycoform evidence.
    - Do not call a protein-only event "mixed-site behavior"; mixed-site behavior is
      relevant only when glyco evidence itself is significant.
    """
    df = merged_gene.copy()
    if df.empty:
        return df

    df["Protein_Normalized_Delta_log2FC"] = safe_numeric(df.get("Delta_log2FC", np.nan))
    df["Abs_Protein_Normalized_Delta"] = df["Protein_Normalized_Delta_log2FC"].abs()

    def _dir_label(direction: object, fallback_lfc: object = np.nan) -> str:
        d = str(direction) if pd.notna(direction) else "No data"
        if d in {"Up", "Down"}:
            return d
        try:
            x = float(fallback_lfc)
            if x > 0:
                return "Up"
            if x < 0:
                return "Down"
        except Exception:
            pass
        return "No data"

    def _interpret(row: pd.Series) -> str:
        sg = bool(row.get("Sig_glyco", False))
        sp = bool(row.get("Sig_prot", False))
        dg = _dir_label(row.get("glyco_direction"), row.get("log2FC_glyco"))
        dp = _dir_label(row.get("prot_direction"), row.get("log2FC_prot"))
        delta = row.get("Protein_Normalized_Delta_log2FC", np.nan)
        abs_delta = abs(delta) if pd.notna(delta) else np.nan
        glyco_lfc = row.get("log2FC_glyco", np.nan)
        prot_lfc = row.get("log2FC_prot", np.nan)
        mixed_site = bool(row.get("glyco_site_direction_mixed", False))

        if sg and sp:
            if dg == dp and dg in {"Up", "Down"}:
                if pd.notna(abs_delta) and abs_delta <= delta_thr:
                    base = f"Protein-abundance driven {dg}"
                elif pd.notna(glyco_lfc) and pd.notna(prot_lfc) and abs(float(glyco_lfc)) > abs(float(prot_lfc)):
                    base = f"Glyco-enriched beyond protein {dg}"
                else:
                    base = f"Protein-dominant concordant {dg}"
            elif dg in {"Up", "Down"} and dp in {"Up", "Down"} and dg != dp:
                base = f"Discordant glyco/protein: Glyco {dg} / Protein {dp}"
            else:
                base = "Both significant with mixed/unclear direction"
        elif sg:
            d = f" {dg}" if dg in {"Up", "Down"} else ""
            if pd.isna(prot_lfc):
                # Not in the protein table: we cannot tell whether the protein changed.
                base = f"Glyco change, protein not measured{d}"
            elif pd.notna(abs_delta) and abs_delta <= delta_thr:
                # The protein moved by about the same amount, just not significantly.
                base = f"Glyco change matches protein trend{d}"
            else:
                base = f"Glycosylation-specific{d}"
        elif sp:
            base = f"Protein-only {dp}" if dp in {"Up", "Down"} else "Protein-only"
        else:
            base = "Not significant"

        if sg and mixed_site and base != "Not significant":
            base = f"{base} | mixed-site behavior"
        return base

    df["Biological_Interpretation"] = df.apply(_interpret, axis=1)
    df["Integration_Priority"] = "Lower priority"
    df.loc[
        df["Biological_Interpretation"].str.contains(
            "Glycosylation-specific|Discordant|Glyco-enriched|mixed-site",
            case=False,
            na=False,
        ),
        "Integration_Priority",
    ] = "High glyco-biology priority"
    df.loc[
        df["Biological_Interpretation"].str.contains("Protein-abundance driven|matches protein trend", case=False, na=False),
        "Integration_Priority",
    ] = "Protein-abundance explained"
    df.loc[
        df["Biological_Interpretation"].str.contains("protein not measured", case=False, na=False),
        "Integration_Priority",
    ] = "High glyco-biology priority (no protein data)"
    df.loc[
        df["Biological_Interpretation"].str.contains("Protein-only", case=False, na=False),
        "Integration_Priority",
    ] = "Protein-only context"
    return df

def build_glycoproteome_first_feature_table(
    glyco_df: pd.DataFrame,
    g_gene_col: str,
    g_peptide_col: Optional[str],
    g_lfc_col: str,
    g_metric_col: str,
    glyco_alpha: float,
    glyco_lfc_thr: float,
) -> pd.DataFrame:
    """Prepare a glycopeptide/glycosite-first table for display and export."""
    if glyco_df.empty:
        return pd.DataFrame()
    out = glyco_df.copy()
    if "GeneKey" not in out.columns:
        out = standardize_gene(out, g_gene_col)
    if "GlycositeKey" not in out.columns:
        out = add_glycosite_key(out, detect_glycosite_col(out), g_peptide_col)

    out[g_lfc_col] = safe_numeric(out[g_lfc_col])
    out[g_metric_col] = safe_numeric(out[g_metric_col])
    out["Glyco_Significant"] = (out[g_lfc_col].abs() >= glyco_lfc_thr) & (out[g_metric_col] <= glyco_alpha)
    out["Glyco_Feature_Direction"] = np.where(out[g_lfc_col] > 0, "Up", np.where(out[g_lfc_col] < 0, "Down", "No change"))
    out["Glyco_Feature_Class"] = "Not significant"
    out.loc[out["Glyco_Significant"] & (out[g_lfc_col] > 0), "Glyco_Feature_Class"] = "Significant glycopeptide up"
    out.loc[out["Glyco_Significant"] & (out[g_lfc_col] < 0), "Glyco_Feature_Class"] = "Significant glycopeptide down"
    out["neg_log10_metric"] = -np.log10(out[g_metric_col].clip(lower=1e-300))
    return out


def add_protein_context_to_glycoform_table(
    feature_df: pd.DataFrame,
    merged_gene: Optional[pd.DataFrame],
    g_lfc_col: str,
    delta_thr: float = 0.5,
) -> pd.DataFrame:
    """Add row-level total-protein context to each glycoform/glycopeptide row.

    One total-protein log2FC is mapped to all glyco rows from the same GeneKey.
    The row-level normalized effect is:
        Glyco_minus_Protein_log2FC = glyco_log2FC - total_protein_log2FC
    This preserves many glycoforms per protein while still accounting for protein abundance.
    """
    out = feature_df.copy()
    out["Total_Protein_log2FC"] = np.nan
    out["Total_Protein_metric_best"] = np.nan
    out["Total_Protein_Significant"] = False
    out["Total_Protein_Direction"] = "No protein context"
    out["Glyco_minus_Protein_log2FC"] = np.nan
    out["Abs_Glyco_minus_Protein_log2FC"] = np.nan
    out["Protein_Context_Interpretation"] = "No matched total protein"

    if merged_gene is None or merged_gene.empty or "Gene" not in merged_gene.columns or "log2FC_prot" not in merged_gene.columns:
        return out

    mg = merged_gene.dropna(subset=["Gene"]).copy()
    if mg.empty:
        return out

    mg["Gene"] = mg["Gene"].astype(str).str.upper().str.strip()
    mg = mg.drop_duplicates(subset=["Gene"], keep="first").set_index("Gene")
    gene_key = out.get("GeneKey", pd.Series(index=out.index, dtype=object)).astype(str).str.upper().str.strip()

    out["Total_Protein_log2FC"] = gene_key.map(safe_numeric(mg["log2FC_prot"]))
    if "metric_prot_best" in mg.columns:
        out["Total_Protein_metric_best"] = gene_key.map(safe_numeric(mg["metric_prot_best"]))
    if "Sig_prot" in mg.columns:
        out["Total_Protein_Significant"] = gene_key.map(mg["Sig_prot"].astype(bool)).fillna(False).astype(bool)
    if "prot_direction" in mg.columns:
        out["Total_Protein_Direction"] = gene_key.map(mg["prot_direction"].astype(str)).fillna("No protein context")

    out["Glyco_minus_Protein_log2FC"] = safe_numeric(out[g_lfc_col]) - safe_numeric(out["Total_Protein_log2FC"])
    out["Abs_Glyco_minus_Protein_log2FC"] = out["Glyco_minus_Protein_log2FC"].abs()

    def _sign(x: object) -> int:
        try:
            v = float(x)
        except Exception:
            return 0
        if v > 0:
            return 1
        if v < 0:
            return -1
        return 0

    def _interpret(row: pd.Series) -> str:
        glyco_lfc = row.get(g_lfc_col, np.nan)
        prot_lfc = row.get("Total_Protein_log2FC", np.nan)
        delta = row.get("Glyco_minus_Protein_log2FC", np.nan)
        glyco_sig = bool(row.get("Glyco_Significant", False))
        prot_sig = bool(row.get("Total_Protein_Significant", False))

        if pd.isna(prot_lfc):
            return "No matched total protein"
        if glyco_sig and not prot_sig:
            if pd.notna(delta) and abs(float(delta)) <= delta_thr:
                return "Glyco change matches protein trend"
            return "Glycosylation-specific after protein check"
        if prot_sig and not glyco_sig:
            return "Protein-only context"
        if not glyco_sig and not prot_sig:
            return "Not significant with protein context"

        gs = _sign(glyco_lfc)
        ps = _sign(prot_lfc)
        if gs != 0 and ps != 0 and gs != ps:
            return "Discordant glyco/protein"
        if pd.notna(delta) and abs(float(delta)) <= delta_thr:
            return "Protein-abundance driven"
        if pd.notna(glyco_lfc) and pd.notna(prot_lfc) and abs(float(glyco_lfc)) > abs(float(prot_lfc)):
            return "Glyco-enriched beyond protein"
        return "Protein-dominant concordant"

    out["Protein_Context_Interpretation"] = out.apply(_interpret, axis=1)
    return out


def render_glycoproteome_first_summary(
    glyco_df: pd.DataFrame,
    g_gene_col: str,
    g_peptide_col: Optional[str],
    g_lfc_col: str,
    g_metric_col: str,
    glyco_alpha: float,
    glyco_lfc_thr: float,
    glycan_image_dir: Path,
    merged_gene: Optional[pd.DataFrame] = None,
):
    """Module 1: start with glycoprotein/glycopeptide evidence before protein integration."""
    st.markdown("### Glycoproteome-first discovery")
    help_popover(
        "Start here: identify altered glycopeptides, glycans, and glycosites before asking whether total protein abundance explains the signal.", label="About this view"
    )
    feature_df = build_glycoproteome_first_feature_table(
        glyco_df, g_gene_col, g_peptide_col, g_lfc_col, g_metric_col, glyco_alpha, glyco_lfc_thr
    )
    feature_df = add_protein_context_to_glycoform_table(feature_df, merged_gene, g_lfc_col, delta_thr=float(ss.get("gpi_delta_thr", 0.5)))
    if feature_df.empty:
        st.info("No glycoproteome rows are available after parsing.")
        return

    glycan_col = detect_glycan_col(feature_df)
    sig_df = feature_df[feature_df["Glyco_Significant"]].copy()
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Glycopeptide rows", f"{feature_df.shape[0]:,}")
    m2.metric("Glycoprotein IDs", f"{feature_df['GeneKey'].dropna().nunique():,}")
    m3.metric("Glycosites", f"{feature_df['GlycositeKey'].dropna().nunique():,}" if "GlycositeKey" in feature_df.columns else "NA")
    m4.metric("Significant glycopeptides", f"{sig_df.shape[0]:,}")
    m5.metric("Significant glycoproteins", f"{sig_df['GeneKey'].dropna().nunique():,}")
    m6.metric("Rows with protein context", f"{feature_df['Total_Protein_log2FC'].notna().sum():,}")

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([0.5, 0.5], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Top glycoproteins by significant glycopeptide support")
            if sig_df.empty:
                st.info("No glycopeptides pass the current glyco thresholds.")
            else:
                support = (
                    sig_df.groupby("GeneKey", dropna=True)
                    .agg(
                        significant_glycopeptides=(g_lfc_col, "size"),
                        median_glyco_log2FC=(g_lfc_col, "median"),
                        median_protein_log2FC=("Total_Protein_log2FC", "median"),
                        median_glyco_minus_protein=("Glyco_minus_Protein_log2FC", "median"),
                        best_metric=(g_metric_col, "min"),
                        glycosites=("GlycositeKey", pd.Series.nunique),
                    )
                    .reset_index()
                    .sort_values(["significant_glycopeptides", "best_metric"], ascending=[False, True])
                )
                support_max = int(len(support))
                if support_max > 1:
                    support_n = st.slider(
                        "Proteins to show",
                        min_value=1,
                        max_value=min(support_max, 100),
                        value=min(25, support_max),
                        key="glyco_first_support_n",
                        help=f"{support_max} proteins have at least one significant glycopeptide.",
                    )
                else:
                    support_n = support_max
                support = support.head(int(support_n))
                fig_support = px.bar(
                    support.iloc[::-1],
                    x="significant_glycopeptides",
                    y="GeneKey",
                    orientation="h",
                    hover_data=["median_glyco_log2FC", "median_protein_log2FC", "median_glyco_minus_protein", "best_metric", "glycosites"],
                    labels={"GeneKey": "Protein/gene ID", "significant_glycopeptides": "Significant glycopeptides"},
                    height=max(420, 20 * len(support)),
                )
                fig_support.update_layout(plot_bgcolor="white", paper_bgcolor="white")
                show_plot(
                    fig_support, "glycoproteome_first_top_supported_proteins",
                    help=dict(
                        what_it_shows="Proteins ranked by how many of their glycopeptides "
                                      "pass the significance and fold-change thresholds set above.",
                        how_it_is_made=[
                            "Every glycopeptide row is tested against the chosen "
                            "significance column and the log2FC cutoff.",
                            "The passing rows are counted per protein.",
                            "Ties are broken by that protein's smallest significance value.",
                        ],
                        formula="significant_glycopeptides = count of rows where\n"
                                "    metric <= alpha  AND  |log2FC| >= cutoff",
                        read_it_as="A long bar is a protein where many glycopeptides moved, "
                                   "not necessarily one where they moved far.",
                        caveat="A protein with many identified glycopeptides has more chances "
                               "to score here than one with two, so this is partly a measure "
                               "of how well the protein was covered.",
                    ),
                    static_builder=lambda: figure_style.static_bar(
                        support.iloc[::-1], "GeneKey", "significant_glycopeptides",
                        horizontal=True, xlabel="Significant glycopeptides",
                        ylabel="Protein/gene ID"),
                )
                add_dataframe_download_buttons(support, "glycoproteome_first_top_supported_proteins", key_suffix="glyco_first_support")

    with right:
        with st.container(border=True):
            st.markdown("#### Glycosite-centric glycoform map")
            help_popover(
                "This view avoids collapsing by glycan composition alone. Each point keeps the protein, site, peptide, and glycan annotation context. "
                "When a matching total-protein row exists, the same total-protein log2FC is mapped to every glycoform from that gene, and the app calculates Glyco minus Protein log2FC for each row.", label="How to read this plot"
            )

            if glycan_col and glycan_col in feature_df.columns:
                plot_df = feature_df.copy()
                plot_df[g_lfc_col] = safe_numeric(plot_df[g_lfc_col])
                plot_df[g_metric_col] = safe_numeric(plot_df[g_metric_col])
                plot_df["neg_log10_metric"] = -np.log10(plot_df[g_metric_col].clip(lower=1e-300))

                # Compact display labels for dense glycoproteomics data.
                plot_df["SiteDisplay"] = (
                    plot_df["GeneKey"].fillna("Unknown").astype(str)
                    + " | "
                    + plot_df.get("Glycosite", pd.Series("UnknownSite", index=plot_df.index)).fillna("UnknownSite").astype(str)
                )
                if g_peptide_col and g_peptide_col in plot_df.columns:
                    pep_short = plot_df[g_peptide_col].fillna("").astype(str).str.replace(r"\s+", "", regex=True).str.slice(0, 34)
                    plot_df["SiteDisplay"] = plot_df["SiteDisplay"] + " | " + pep_short

                # Named residues rather than a bare run of counts: "2 2 0 0"
                # says nothing unless you already know what each position is.
                plot_df["GlycanDisplay"] = (
                    plot_df[glycan_col]
                    .apply(lambda v: format_glycan_label(v, keep_code=False))
                    .replace("", np.nan)
                    .fillna("Unknown glycan annotation")
                    .astype(str)
                )
                plot_df["Significance"] = np.where(plot_df["Glyco_Significant"], "Significant", "Not significant")
                plot_df["GlycoformKey"] = plot_df["SiteDisplay"] + " | " + plot_df["GlycanDisplay"]

                # Default to significant features. If nothing passes thresholds, show strongest rows.
                default_sig_only = bool(plot_df["Glyco_Significant"].any())
                show_sig_only = st.checkbox(
                    "Show significant glycoforms only",
                    value=default_sig_only,
                    key="glycoform_map_sig_only",
                )
                max_points = st.slider(
                    "Maximum glycoforms to display",
                    min_value=25,
                    max_value=500,
                    value=150,
                    step=25,
                    key="glycoform_map_max_points",
                )
                color_options = ["Glyco log2FC"]
                if plot_df["Glyco_minus_Protein_log2FC"].notna().any():
                    color_options.append("Glyco minus protein log2FC")
                color_mode = st.radio(
                    "Color points by",
                    color_options,
                    horizontal=True,
                    key="glycoform_map_color_mode",
                )
                color_col = "Glyco_minus_Protein_log2FC" if color_mode == "Glyco minus protein log2FC" else g_lfc_col
                color_label = "Glyco minus protein log2FC" if color_col == "Glyco_minus_Protein_log2FC" else "Glyco log2FC"

                plot_df_view = plot_df[plot_df["Glyco_Significant"]].copy() if show_sig_only else plot_df.copy()
                plot_df_view = (
                    plot_df_view.sort_values(
                        ["Glyco_Significant", "neg_log10_metric", g_lfc_col],
                        ascending=[False, False, False],
                        na_position="last",
                    )
                    .head(max_points)
                )

                if plot_df_view.empty:
                    st.info("No glycoform rows are available under the current display settings.")
                else:
                    hover_cols = [
                        c for c in [
                            "GeneKey", g_gene_col, "Glycosite", "GlycositeKey", g_peptide_col,
                            glycan_col, "GlycoformKey", g_lfc_col, "Total_Protein_log2FC",
                            "Glyco_minus_Protein_log2FC", "Total_Protein_metric_best",
                            "Total_Protein_Significant", "Total_Protein_Direction",
                            "Protein_Context_Interpretation", g_metric_col,
                            "Glyco_Feature_Class", "Glyco_Significant"
                        ] if c and c in plot_df_view.columns
                    ]
                    fig_glycoform = px.scatter(
                        plot_df_view,
                        x="GlycanDisplay",
                        y="SiteDisplay",
                        size="neg_log10_metric",
                        color=color_col,
                        symbol="Significance",
                        hover_data=hover_cols,
                        labels={
                            "GlycanDisplay": "Glycan annotation / reported composition",
                            "SiteDisplay": "Protein | glycosite | peptide",
                            g_lfc_col: "Glyco log2FC",
                            "Glyco_minus_Protein_log2FC": "Glyco minus protein log2FC",
                            "Total_Protein_log2FC": "Total protein log2FC",
                            "neg_log10_metric": "-log10 significance",
                            color_col: color_label,
                        },
                        height=max(520, min(1400, 20 * plot_df_view["SiteDisplay"].nunique() + 240)),
                    )
                    fig_glycoform.update_layout(
                        plot_bgcolor="white",
                        paper_bgcolor="white",
                        xaxis_tickangle=45,
                        margin=dict(l=10, r=10, t=40, b=120),
                    )
                    show_plot(
                        fig_glycoform, "glycosite_centric_glycoform_map",
                        help=dict(
                            what_it_shows="Which glycans were seen on which site, with the "
                                          "colour giving the size of the change and the dot "
                                          "size giving how significant it was.",
                            how_it_is_made=[
                                "One row per protein, glycosite and peptide; one column per "
                                "glycan composition.",
                                "A dot exists only where that glycan was identified on that site.",
                                "Colour is the log2 fold change, on a scale centred at zero.",
                                "Dot size is -log10 of the significance value.",
                            ],
                            formula="colour = log2FC        (or glyco minus protein log2FC)\n"
                                    "size   = -log10(metric)",
                            read_it_as="A row with one strongly coloured dot among pale ones is "
                                       "a site where a single glycoform changed. A row coloured "
                                       "throughout is a site that changed whatever the glycan.",
                            caveat="An empty cell means that glycan was not identified on that "
                                   "site, which is not the same as it being absent.",
                        ),
                        # The colour here is a fold change, so it gets a
                        # colour bar. Drawn as categories it produced one key
                        # entry per point and the key swallowed the figure.
                        static_builder=lambda: figure_style.static_scatter(
                            # Sorted so the glycans run in a sensible order
                            # along the bottom instead of the order the rows
                            # happen to arrive in.
                            plot_df_view.sort_values(["SiteDisplay", "GlycanDisplay"]),
                            "GlycanDisplay", "SiteDisplay",
                            color=color_col, size="neg_log10_metric",
                            xlabel="Glycan annotation / reported composition",
                            ylabel="Protein | glycosite | peptide",
                            legend_title=color_label,
                            cmap=gpi_colors()["scale"],
                            rotate_xticks=45,
                            tick_size=7 if plot_df_view["SiteDisplay"].nunique() > 25 else 9,
                            size_range=(12, 110),
                            figsize=(
                                max(9.0, 0.34 * plot_df_view["GlycanDisplay"].nunique() + 5.0),
                                max(5.0, 0.26 * plot_df_view["SiteDisplay"].nunique() + 2.5))),
                    )

                    export_cols = [
                        c for c in [
                            "GeneKey", g_gene_col, "Glycosite", "GlycositeKey", g_peptide_col,
                            glycan_col, "GlycanDisplay", "GlycoformKey", g_lfc_col,
                            "Total_Protein_log2FC", "Glyco_minus_Protein_log2FC",
                            "Abs_Glyco_minus_Protein_log2FC", "Total_Protein_metric_best",
                            "Total_Protein_Significant", "Total_Protein_Direction",
                            "Protein_Context_Interpretation", g_metric_col,
                            "neg_log10_metric", "Glyco_Feature_Class", "Glyco_Significant"
                        ] if c and c in plot_df_view.columns
                    ]
                    add_dataframe_download_buttons(
                        plot_df_view[export_cols],
                        "glycosite_centric_glycoform_map_data",
                        key_suffix="glycoform_map_data",
                    )

                st.markdown("##### Site-level glycoform diversity summary")
                site_diversity = (
                    plot_df.groupby(["GeneKey", "Glycosite"], dropna=False)
                    .agg(
                        glycoform_rows=(g_lfc_col, "size"),
                        unique_glycan_annotations=("GlycanDisplay", pd.Series.nunique),
                        significant_glycoforms=("Glyco_Significant", "sum"),
                        median_glyco_log2FC=(g_lfc_col, "median"),
                        median_total_protein_log2FC=("Total_Protein_log2FC", "median"),
                        median_glyco_minus_protein=("Glyco_minus_Protein_log2FC", "median"),
                        best_metric=(g_metric_col, "min"),
                    )
                    .reset_index()
                    .sort_values(["significant_glycoforms", "unique_glycan_annotations", "best_metric"], ascending=[False, False, True])
                    .head(50)
                )
                st.dataframe(site_diversity, width="stretch", hide_index=True)
                add_dataframe_download_buttons(site_diversity, "site_level_glycoform_diversity_summary", key_suffix="site_diversity")
            else:
                st.info(
                    "No glycan annotation/structure column was detected. The glycopeptide and glycosite evidence table is still available below."
                )

    with st.container(border=True):
        st.markdown("#### Glycopeptide / glycosite evidence table")
        search_text = st.text_input("Search protein/gene, peptide, glycan, or glycosite", value="", key="glyco_first_search")
        view = feature_df.copy()
        if search_text.strip():
            q = search_text.strip()
            mask = pd.Series(False, index=view.index)
            for c in ["GeneKey", g_gene_col, g_peptide_col, "Glycosite", "GlycositeKey", glycan_col]:
                if c and c in view.columns:
                    mask = mask | view[c].astype(str).str.contains(q, case=False, na=False)
            view = view[mask]
        keep_cols = [
            c for c in [
                "GeneKey", g_gene_col, g_peptide_col, "Glycosite", "GlycositeKey", glycan_col,
                g_lfc_col, "Total_Protein_log2FC", "Glyco_minus_Protein_log2FC",
                "Abs_Glyco_minus_Protein_log2FC", "Protein_Context_Interpretation",
                g_metric_col, "Glyco_Feature_Class", "Glyco_Significant", "neg_log10_metric"
            ] if c and c in view.columns
        ]
        view = view.sort_values(["Glyco_Significant", g_metric_col, g_lfc_col], ascending=[False, True, False], na_position="last")
        st.dataframe(view[keep_cols].head(300), width="stretch", hide_index=True)
        add_dataframe_download_buttons(view[keep_cols], "glycoproteome_first_feature_table", key_suffix="glyco_first_features")


def render_protein_matching_qc(glyco_df: pd.DataFrame, prot_df: pd.DataFrame, merged_gene: pd.DataFrame):
    """Module 2: check whether glycoproteome IDs and total protein IDs are matched enough for integration."""
    st.markdown("### Protein data matching and integration QC")
    help_popover("Before interpretation, confirm that the glycoproteome and total protein tables overlap well and are matched by the expected identifier.", label="About this view")

    glyco_ids = set(glyco_df.get("GeneKey", pd.Series(dtype=str)).dropna().astype(str))
    prot_ids = set(prot_df.get("GeneKey", pd.Series(dtype=str)).dropna().astype(str))
    overlap = glyco_ids & prot_ids
    glyco_only = glyco_ids - prot_ids
    prot_only = prot_ids - glyco_ids
    overlap_rate = len(overlap) / max(len(glyco_ids), 1)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Glycoprotein IDs", f"{len(glyco_ids):,}")
    m2.metric("Total protein IDs", f"{len(prot_ids):,}")
    m3.metric("Matched IDs", f"{len(overlap):,}")
    m4.metric("Glyco-only IDs", f"{len(glyco_only):,}")
    m5.metric("Glyco match rate", f"{overlap_rate * 100:.1f}%")

    if overlap_rate < 0.50:
        st.warning(
            "The glyco-to-protein overlap is below 50%. Check whether both tables use the same gene symbol/accession convention before relying on integrated calls."
        )
    elif overlap_rate < 0.75:
        st.info("The overlap is moderate. Integrated results are useful, but glyco-only rows should be interpreted separately.")
    else:
        st.success("The overlap looks strong enough for protein-context integration.")

    left, right = st.columns([0.45, 0.55], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Identifier overlap")
            counts = pd.DataFrame({
                "Category": ["Matched glyco+protein", "Glyco-only", "Protein-only"],
                "Count": [len(overlap), len(glyco_only), len(prot_only)],
            })
            fig, ax = plt.subplots(figsize=(6.5, 4.4))
            ax.bar(counts["Category"], counts["Count"])
            ax.set_ylabel("Protein/gene IDs")
            ax.set_title("GPI input overlap", pad=12)
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
            figure_style.clean_spines(ax)
            figure_style.style_axes(ax)
            plt.tight_layout()
            show_figure(fig)
            add_plot_download_buttons(fig, "gpi_input_overlap_qc")

    with right:
        with st.container(border=True):
            st.markdown("#### Mapping caution flags")
            n_multi_glyco = int(glyco_df.get("HasMultiGeneAssignment", pd.Series(dtype=bool)).fillna(False).sum()) if "HasMultiGeneAssignment" in glyco_df.columns else 0
            n_multi_prot = int(prot_df.get("HasMultiGeneAssignment", pd.Series(dtype=bool)).fillna(False).sum()) if "HasMultiGeneAssignment" in prot_df.columns else 0
            n_mixed_sites = int(merged_gene.get("glyco_site_direction_mixed", pd.Series(dtype=bool)).fillna(False).sum()) if "glyco_site_direction_mixed" in merged_gene.columns else 0
            qc = pd.DataFrame({
                "Check": [
                    "Glyco rows with multiple gene assignments",
                    "Protein rows with multiple gene assignments",
                    "Integrated proteins with mixed glycosite direction",
                    "Integrated proteins with both glyco and protein log2FC",
                ],
                "Count": [n_multi_glyco, n_multi_prot, n_mixed_sites, int(merged_gene.dropna(subset=["log2FC_glyco", "log2FC_prot"]).shape[0])],
                "Interpretation": [
                    "Review if high; these can dilute gene/protein-level rollups.",
                    "Review if high; protein groups may map to multiple genes.",
                    "Biologically important; do not collapse these too aggressively.",
                    "Rows available for direct glyco-vs-protein fold-change comparison.",
                ],
            })
            st.dataframe(qc, width="stretch", hide_index=True)
            add_dataframe_download_buttons(qc, "gpi_mapping_qc", key_suffix="mapping_qc")

    with st.container(border=True):
        st.markdown("#### Example IDs by category")
        def _preview_ids(values, n=50):
            vals = sorted(list(values))[:n]
            return vals + [""] * (n - len(vals))

        example_df = pd.DataFrame({
            "Matched glyco+protein": _preview_ids(overlap),
            "Glyco-only": _preview_ids(glyco_only),
            "Protein-only": _preview_ids(prot_only),
        })
        st.dataframe(example_df, width="stretch", hide_index=True)


def render_protein_normalized_integration_overview(
    merged_gene: pd.DataFrame,
    glyco_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    g_int_cols: List[str],
    p_int_cols: List[str],
    glyco_lfc_thr: float,
    prot_lfc_thr: float,
    min_intensity_ratio: float,
    median_center_ratio: bool,
):
    """Module 3: protein-normalized integrated interpretation and visualization."""
    st.markdown("### Protein-normalized glycoprotein integration")
    help_popover(
        "This section asks whether glyco changes are explained by total protein abundance or remain glycosylation-specific after protein context.", label="About this view"
    )

    if "Biological_Interpretation" not in merged_gene.columns:
        merged_gene = add_biological_interpretation_columns(merged_gene)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Integrated protein IDs", f"{merged_gene.shape[0]:,}")
    c6.metric("Glyco, no protein data", f"{merged_gene['Biological_Interpretation'].str.contains('protein not measured', na=False).sum():,}",
              help="Glyco changed, but the gene is not in the protein table.")
    c2.metric("Glycosylation-specific", f"{merged_gene['Biological_Interpretation'].str.contains('Glycosylation-specific', na=False).sum():,}")
    c3.metric("Glyco-enriched", f"{merged_gene['Biological_Interpretation'].str.contains('Glyco-enriched', na=False).sum():,}")
    c4.metric("Discordant", f"{merged_gene['Biological_Interpretation'].str.contains('Discordant', na=False).sum():,}")
    c5.metric("Protein-driven", f"{merged_gene['Biological_Interpretation'].str.contains('Protein-abundance driven', na=False).sum():,}")

    left, right = st.columns([0.42, 0.58], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Biological interpretation distribution")
            counts = merged_gene["Biological_Interpretation"].fillna("Not significant").value_counts().reset_index()
            counts.columns = ["Biological_Interpretation", "Count"]
            counts = counts.sort_values("Count", ascending=True)
            fig_counts = px.bar(
                counts,
                x="Count",
                y="Biological_Interpretation",
                orientation="h",
                labels={"Biological_Interpretation": "Interpretation"},
                height=max(450, 24 * len(counts)),
            )
            fig_counts.update_layout(plot_bgcolor="white", paper_bgcolor="white")
            show_plot(
                fig_counts, "gpi_biological_interpretation_distribution",
                help=dict(
                    what_it_shows="How many proteins fell into each interpretation class once "
                                  "the glyco and protein results were compared.",
                    how_it_is_made=[
                        "Each protein's glyco result and protein result are each called "
                        "significant or not, using their own thresholds.",
                        "The two calls and their directions decide the class: protein-only, "
                        "glycosylation-specific, glyco-enriched beyond protein, discordant, "
                        "or not significant.",
                    ],
                    formula="glycosylation-specific : glyco significant AND protein not\n"
                            "protein-only           : protein significant AND glyco not\n"
                            "glyco-enriched         : both significant, same sign,\n"
                            "                         |log2FC glyco| > |log2FC protein|\n"
                            "discordant             : both significant, opposite signs",
                    caveat="The classes depend entirely on the two thresholds. A protein just "
                           "under one of them is called not significant with no hedging.",
                ),
                static_builder=lambda: figure_style.static_bar(
                    counts, "Biological_Interpretation", "Count",
                    horizontal=True, xlabel="Count", ylabel="Interpretation"),
            )

    with right:
        with st.container(border=True):
            st.markdown("#### Glyco vs total protein fold-change")
            df_scatter = merged_gene.dropna(subset=["log2FC_glyco", "log2FC_prot"]).copy()
            if df_scatter.empty:
                st.warning("Insufficient overlap to generate the global glyco-vs-protein scatter.")
            else:
                hover_cols = [
                    c for c in [
                        "Gene", "DisplayGeneName", "Biological_Interpretation", "Status",
                        "Delta_log2FC", "glyco_peptide_count", "glyco_significant_peptides",
                        "glyco_consistency", "metric_glyco_best", "metric_prot_best"
                    ] if c in df_scatter.columns
                ]
                fig_sc = px.scatter(
                    df_scatter,
                    x="log2FC_prot",
                    y="log2FC_glyco",
                    color="Biological_Interpretation",
                    size="glyco_peptide_count" if "glyco_peptide_count" in df_scatter.columns else None,
                    hover_data=hover_cols,
                    labels={"log2FC_prot": "Total protein log<sub>2</sub>FC", "log2FC_glyco": "Glyco log<sub>2</sub>FC"},
                    height=560,
                )
                fig_sc.add_vline(x=0, line_dash="dash", line_color="gray")
                fig_sc.add_hline(y=0, line_dash="dash", line_color="gray")
                fig_sc.add_vline(x=prot_lfc_thr, line_dash="dot", line_color="#444")
                fig_sc.add_vline(x=-prot_lfc_thr, line_dash="dot", line_color="#444")
                fig_sc.add_hline(y=glyco_lfc_thr, line_dash="dot", line_color="#444")
                fig_sc.add_hline(y=-glyco_lfc_thr, line_dash="dot", line_color="#444")
                fig_sc.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=25, b=20, l=10, r=10))
                show_plot(
                    fig_sc, "gpi_protein_normalized_scatter",
                    help=dict(
                        what_it_shows="Each protein's glyco fold change against its total "
                                      "protein fold change, coloured by the class it was given.",
                        how_it_is_made=[
                            "One dot per protein, not per glycopeptide.",
                            "The glyco value is that protein's summarised glyco fold change; "
                            "the protein value comes from the total protein table.",
                            "Dot size, where shown, is how many glycopeptides supported it.",
                            "The dotted lines are the two fold-change cutoffs; the dashed "
                            "lines are no change.",
                        ],
                        formula="x = log2FC(protein)\ny = log2FC(glyco)",
                        read_it_as="Dots on the diagonal are proteins whose glycopeptides "
                                   "track the protein. Dots high above the x axis with x near "
                                   "zero are glycosylation changing on its own.",
                        caveat="This is one dot per protein, so a protein whose glycoforms "
                               "disagree is shown as their summary. Use the protein versus "
                               "glycopeptide view to see them separately.",
                    ),
                    static_builder=lambda: figure_style.static_scatter(
                        df_scatter, "log2FC_prot", "log2FC_glyco",
                        color="Biological_Interpretation",
                        size=("glyco_peptide_count"
                              if "glyco_peptide_count" in df_scatter.columns else None),
                        color_map=figure_style.categorical_colors(
                            df_scatter["Biological_Interpretation"]),
                        xlabel="Total protein log$_2$FC", ylabel="Glyco log$_2$FC",
                        legend_title="Biological interpretation",
                        hlines=(0, glyco_lfc_thr, -glyco_lfc_thr),
                        vlines=(0, prot_lfc_thr, -prot_lfc_thr)),
                )

                cor_df = df_scatter[["log2FC_prot", "log2FC_glyco"]].dropna()
                if cor_df.shape[0] > 2:
                    r_pear, p_pear = pearsonr(cor_df["log2FC_prot"], cor_df["log2FC_glyco"])
                    r_spear, p_spear = spearmanr(cor_df["log2FC_prot"], cor_df["log2FC_glyco"])
                    st.caption(
                        f"Pearson r = **{r_pear:.3f}** (p = **{p_pear:.2e}**) | "
                        f"Spearman ρ = **{r_spear:.3f}** (p = **{p_spear:.2e}**)."
                    )

    with st.container(border=True):
        st.markdown("#### Protein-normalized delta ranking")
        rank = merged_gene.dropna(subset=["Protein_Normalized_Delta_log2FC"]).copy()
        rank = rank.sort_values("Abs_Protein_Normalized_Delta", ascending=False).head(40)
        if rank.empty:
            st.info("No protein-normalized delta values are available.")
        else:
            fig_delta = px.bar(
                rank.iloc[::-1],
                x="Protein_Normalized_Delta_log2FC",
                y="Gene",
                color="Biological_Interpretation",
                orientation="h",
                hover_data=[c for c in ["DisplayGeneName", "log2FC_glyco", "log2FC_prot", "metric_glyco_best", "metric_prot_best"] if c in rank.columns],
                labels={"Protein_Normalized_Delta_log2FC": "Glyco log<sub>2</sub>FC - total protein log<sub>2</sub>FC", "Gene": "Protein/gene ID"},
                height=max(500, 20 * len(rank)),
            )
            fig_delta.add_vline(x=0, line_dash="dash", line_color="black")
            fig_delta.update_layout(plot_bgcolor="white", paper_bgcolor="white")
            show_plot(
                fig_delta, "gpi_protein_normalized_delta_ranking",
                help=dict(
                    what_it_shows="Proteins ranked by how far their glyco change sits from "
                                  "their protein change.",
                    how_it_is_made=[
                        "The protein's fold change is subtracted from its glyco fold change.",
                        "Both are log2 values, so the subtraction is a ratio of ratios.",
                    ],
                    formula="delta = log2FC(glyco) - log2FC(protein)\n"
                            "      = log2( glyco ratio / protein ratio )",
                    read_it_as="A bar to the right is glycosylation rising faster than the "
                               "protein; to the left, the protein rising faster than its "
                               "glycosylation.",
                    caveat="A large delta built from two small, noisy fold changes is not "
                           "more reliable than a small one built from two solid ones.",
                ),
                static_builder=lambda: figure_style.static_bar(
                    rank.iloc[::-1], "Gene", "Protein_Normalized_Delta_log2FC",
                    horizontal=True,
                    color_map=figure_style.categorical_colors(
                        rank["Biological_Interpretation"]) if "Biological_Interpretation" in rank.columns else None,
                    xlabel="Glyco log$_2$FC - total protein log$_2$FC",
                    ylabel="Protein/gene ID"),
            )

    with st.container(border=True):
        st.markdown("#### Integrated interpretation table")
        status_options = sorted(merged_gene["Biological_Interpretation"].dropna().astype(str).unique().tolist())
        default_status = [s for s in status_options if s != "Not significant"] or status_options
        selected_status = st.multiselect(
            "Interpretation classes to show",
            options=status_options,
            default=default_status,
            key="gpi_biological_interpretation_filter",
        )
        search = st.text_input("Search protein/gene in integrated table", value="", key="gpi_bio_interpretation_search")
        view = merged_gene.copy()
        if selected_status:
            view = view[view["Biological_Interpretation"].isin(selected_status)]
        if search.strip():
            q = search.strip()
            view = view[
                view["Gene"].astype(str).str.contains(q, case=False, na=False) |
                view["DisplayGeneName"].astype(str).str.contains(q, case=False, na=False)
            ]
        cols = [
            c for c in [
                "Gene", "DisplayGeneName", "Biological_Interpretation", "Integration_Priority", "Status",
                "log2FC_glyco", "log2FC_prot", "Protein_Normalized_Delta_log2FC",
                "Abs_Protein_Normalized_Delta", "metric_glyco_best", "metric_prot_best",
                "glyco_site_count", "glyco_significant_sites", "glyco_peptide_count",
                "glyco_significant_peptides", "glyco_consistency", "glyco_site_direction_mixed",
                "glyco_direction", "prot_direction", "glyco_has_multigene_assignment"
            ] if c in view.columns
        ]
        view = view.sort_values("Abs_Protein_Normalized_Delta", ascending=False, na_position="last")
        st.dataframe(view[cols].head(500), width="stretch", hide_index=True)
        add_dataframe_download_buttons(view[cols], "gpi_protein_normalized_integrated_table", key_suffix="bio_interpretation_table")

    with st.container(border=True):
        st.markdown("#### Optional channel-level log2 glyco signal - log2 protein signal heatmap")
        ratio_mat = build_global_ratio_matrix(
            merged_gene,
            glyco_df,
            prot_df,
            g_int_cols,
            p_int_cols,
            min_intensity=min_intensity_ratio,
            median_center=median_center_ratio,
            glycopeptide_only=True,
        )
        if ratio_mat.empty:
            st.info("No matched intensity columns are available for channel-level protein-normalized ratio heatmap.")
        else:
            top_n = st.slider("Top N proteins for ratio heatmap", 10, 100, 30, 5, key="bio_ratio_heatmap_top_n")
            ranking = ratio_mat.abs().mean(axis=1).sort_values(ascending=False).head(top_n).index
            ratio_top = ratio_mat.loc[ranking]
            fig_ratio, ax_ratio = plt.subplots(figsize=(9, max(4.8, 0.28 * len(ratio_top))))
            sns.heatmap(ratio_top.fillna(0), cmap="vlag", center=0, ax=ax_ratio, cbar_kws={"label": "log2 glyco signal - log2 protein signal", "shrink": 0.65})
            ax_ratio.set_title("Relative glyco-to-protein ratio map", pad=12)
            ax_ratio.set_xlabel("Sample/channel")
            ax_ratio.set_ylabel("Protein/gene ID")
            plt.tight_layout()
            show_figure(fig_ratio)
            add_plot_download_buttons(fig_ratio, "gpi_protein_normalized_ratio_heatmap")
            help_popover("This is a relative signal ratio, not absolute glycan occupancy. Use it as supporting evidence only.", label="How to read this plot")


def render_differential_input_qc(
    glyco_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    g_gene_col: str,
    g_lfc_col: str,
    g_metric_col: str,
    p_gene_col: str,
    p_lfc_col: str,
    p_metric_col: str,
    g_int_cols: List[str],
    p_int_cols: List[str],
    glyco_alpha: float,
    prot_alpha: float,
    glyco_lfc_thr: float,
    prot_lfc_thr: float,
):
    """QC panel for input differential result behavior before integration."""
    st.markdown("### Input differential-result QC")
    help_popover(
        "This panel checks whether the two differential-result files are numerically comparable enough for interpretation. "
        "It does not change calls; it exposes normalization, scale, and threshold issues.", label="About this view"
    )

    qc = build_differential_qc_table(
        glyco_df, prot_df,
        g_gene_col, g_lfc_col, g_metric_col,
        p_gene_col, p_lfc_col, p_metric_col,
        glyco_alpha, prot_alpha, glyco_lfc_thr, prot_lfc_thr,
    )
    scale_qc = intensity_scale_qc_table(glyco_df, prot_df, g_int_cols, p_int_cols)

    c1, c2 = st.columns([0.55, 0.45], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("#### Differential-result summary")
            st.dataframe(qc, width="stretch", hide_index=True)
            add_dataframe_download_buttons(qc, "gpi_input_differential_qc", key_suffix="input_diff_qc")

            for _, row in qc.iterrows():
                metric_rate = float(row.get("Metric <= alpha (%)", 0.0))
                median_lfc = row.get("log2FC median", np.nan)
                dataset = row.get("Dataset", "Dataset")
                if metric_rate > 50:
                    st.warning(
                        f"{dataset}: {metric_rate:.1f}% of rows pass the selected p/q threshold. "
                        "That is not automatically wrong, but it means effect-size thresholds and glycopeptide support filters must drive prioritization."
                    )
                if pd.notna(median_lfc) and abs(float(median_lfc)) >= 0.5:
                    st.warning(
                        f"{dataset}: median log2FC is {float(median_lfc):+.2f}. "
                        "This suggests a global shift or strong biology. Confirm group direction, normalization, and batch structure before making mechanistic claims."
                    )

    with c2:
        with st.container(border=True):
            st.markdown("#### Intensity scale check")
            st.dataframe(scale_qc, width="stretch", hide_index=True)
            add_dataframe_download_buttons(scale_qc, "gpi_intensity_scale_qc", key_suffix="scale_qc")

            scales = dict(zip(scale_qc["Dataset"], scale_qc["Inferred scale"]))
            if scales.get("Glycoproteome") != scales.get("Total protein"):
                st.warning(
                    "The glycoproteome and total-protein intensity columns appear to be on different scales. "
                    "The updated app converts both to log2 scale before relative ratio plots. "
                    "Use fold-change subtraction (`glyco log2FC - protein log2FC`) as the primary protein-normalized result."
                )
            elif scales.get("Glycoproteome") == "ambiguous" or scales.get("Total protein") == "ambiguous":
                st.warning(
                    "At least one intensity scale is ambiguous. Treat channel-level ratio plots as exploratory, not as occupancy evidence."
                )

    with st.container(border=True):
        st.markdown("#### log2FC distribution check")
        plot_df = pd.concat([
            pd.DataFrame({"Dataset": "Glycoproteome", "log2FC": safe_numeric(glyco_df[g_lfc_col])}),
            pd.DataFrame({"Dataset": "Total protein", "log2FC": safe_numeric(prot_df[p_lfc_col])}),
        ], ignore_index=True).dropna()
        if plot_df.empty:
            st.info("No log2FC values available to plot.")
        else:
            fig = px.histogram(
                plot_df,
                x="log2FC",
                color="Dataset",
                nbins=80,
                barmode="overlay",
                opacity=0.65,
                marginal="box",
                labels={"log2FC": "log<sub>2</sub> fold-change"},
                height=470,
            )
            fig.add_vline(x=0, line_dash="dash", line_color="black")
            fig.add_vline(x=glyco_lfc_thr, line_dash="dot", line_color="gray")
            fig.add_vline(x=-glyco_lfc_thr, line_dash="dot", line_color="gray")
            fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
            show_plot(
                fig, "gpi_input_log2fc_distribution",
                help=dict(
                    what_it_shows="The spread of fold changes in each input file, drawn on "
                                  "one axis so the two can be compared before anything is "
                                  "integrated.",
                    how_it_is_made=[
                        "Every row's log2 fold change from each file, with no filtering.",
                        "The dashed line is no change; the dotted lines are the cutoffs.",
                    ],
                    read_it_as="The two should be centred near zero. A file centred away "
                               "from zero suggests a normalisation difference rather than "
                               "biology, and will tilt every comparison that follows.",
                    caveat="A wider glyco distribution is normal: glycopeptides are measured "
                           "on fewer spectra than proteins, so they are noisier.",
                ),
                static_builder=lambda: figure_style.static_histogram(
                    plot_df, "log2FC", group="Dataset", bins=80,
                    color_map=figure_style.categorical_colors(plot_df["Dataset"]),
                    xlabel="log$_2$ fold-change", legend_title="Dataset",
                    vlines=(0, glyco_lfc_thr, -glyco_lfc_thr)),
            )


def _logic_fingerprint(*functions) -> str:
    """
    A short hash of the source of the functions a cached result depends on.

    Streamlit keys a cached result on the decorated function's own source and
    on its arguments, and on nothing else. A fix inside a helper it calls
    therefore leaves the old result in place: that is how sites kept coming
    through as "226;226" after the collapsing was written. Passing this
    fingerprint as an argument means editing any of those helpers changes the
    key, and the table is rebuilt.
    """
    import hashlib
    import inspect

    source = []
    for function in functions:
        try:
            source.append(inspect.getsource(function))
        except (OSError, TypeError):
            source.append(getattr(function, "__name__", "?"))
    return hashlib.sha1("".join(source).encode("utf-8")).hexdigest()[:12]


SUMMARY_LOGIC_FINGERPRINT = ""  # filled in below, once the helpers exist


@st.cache_data(show_spinner=False)
def build_summary_tables(
    glyco_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    g_gene_col: str,
    g_lfc_col: str,
    g_metric_col: str,
    p_gene_col: str,
    p_lfc_col: str,
    p_metric_col: str,
    glyco_alpha: float,
    prot_alpha: float,
    glyco_lfc_thr: float,
    prot_lfc_thr: float,
    min_sig_peptides: int,
    min_glyco_consistency: float,
    peptide_col: Optional[str],
    protein_col: Optional[str],
    glycosite_col: Optional[str] = None,
    delta_thr: float = 0.5,
    logic_fingerprint: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # logic_fingerprint is not read. It is here so that editing one of the
    # helpers below changes this function's cache key and the table is
    # rebuilt; see _logic_fingerprint.
    glyco_df = standardize_gene(glyco_df, g_gene_col)
    glyco_df = add_glycosite_key(glyco_df, glycosite_col, peptide_col)
    prot_df = standardize_gene(prot_df, p_gene_col)

    glyco_gene = summarize_gene_level_glyco(
        glyco_df, g_gene_col, g_lfc_col, g_metric_col, peptide_col,
        glyco_alpha, glyco_lfc_thr
    )
    prot_gene = summarize_gene_level_prot(
        prot_df, p_gene_col, p_lfc_col, p_metric_col, protein_col,
        prot_alpha, prot_lfc_thr
    )

    merged_gene = pd.merge(glyco_gene, prot_gene, on="Gene", how="outer")

    merged_gene["Sig_glyco"] = (
        (safe_numeric(merged_gene["log2FC_glyco"]).abs() >= glyco_lfc_thr) &
        (safe_numeric(merged_gene["metric_glyco_best"]) <= glyco_alpha) &
        (safe_numeric(merged_gene["glyco_significant_peptides"]).fillna(0) >= min_sig_peptides) &
        (safe_numeric(merged_gene["glyco_consistency"]).fillna(0) >= min_glyco_consistency)
    )
    merged_gene["Sig_prot"] = (
        (safe_numeric(merged_gene["log2FC_prot"]).abs() >= prot_lfc_thr) &
        (safe_numeric(merged_gene["metric_prot_best"]) <= prot_alpha)
    )
    merged_gene["Status"] = merged_gene.apply(classify_concordance, axis=1)
    merged_gene["DisplayGeneName"] = merged_gene["GeneName_glyco"].fillna(merged_gene["GeneName_prot"]).fillna(merged_gene["Gene"])
    merged_gene["Delta_log2FC"] = safe_numeric(merged_gene["log2FC_glyco"]) - safe_numeric(merged_gene["log2FC_prot"])
    merged_gene["Abs_Delta_log2FC"] = merged_gene["Delta_log2FC"].abs()
    merged_gene = add_biological_interpretation_columns(merged_gene, delta_thr=delta_thr)
    merged_gene = add_evidence_ranking_columns(merged_gene)

    return glyco_df, prot_df, merged_gene

@dataclass
class FigurePack:
    figures: Dict[str, plt.Figure]
    captions: Dict[str, str]

def generate_standard_figures(
    merged_gene: pd.DataFrame,
    glyco_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    g_int_cols: List[str],
    p_int_cols: List[str],
    glyco_lfc_thr: float,
    prot_lfc_thr: float,
    top_n_heatmap: int = 40,
    top_n_ratio: int = 25,
    min_intensity_ratio: float = 1.0,
    median_center_ratio: bool = False,
) -> FigurePack:
    figs: Dict[str, plt.Figure] = {}
    caps: Dict[str, str] = {}
    cmap = color_map_status()

    # 1. Status bar plot
    order = [
        "Concordant Up", "Concordant Down",
        "Discordant: Glyco Up / Protein Down", "Discordant: Glyco Down / Protein Up",
        "Both Significant (Mixed Direction)",
        "Glyco-specific Up", "Glyco-specific Down",
        "Glyco-only, protein not measured Up", "Glyco-only, protein not measured Down",
        "Protein-specific Up", "Protein-specific Down",
        "Non-significant",
    ]
    vc = merged_gene["Status"].fillna("Non-significant").value_counts()
    counts = pd.DataFrame({
        "Status": [status for status in order if int(vc.get(status, 0)) > 0],
        "Count": [int(vc.get(status, 0)) for status in order if int(vc.get(status, 0)) > 0],
    })
    fig1, ax1 = plt.subplots(figsize=(8, 4.8))
    bar_colors = [cmap.get(str(x), "#999999") or "#999999" for x in counts["Status"]]
    ax1.bar(counts["Status"].astype(str), counts["Count"].astype(int), color=bar_colors)
    ax1.set_title("Concordance Class Distribution", pad=12)
    ax1.set_xlabel("")
    ax1.set_ylabel("Protein/gene IDs")
    plt.setp(ax1.get_xticklabels(), rotation=35, ha="right")
    figure_style.clean_spines(ax1)
    figure_style.style_axes(ax1)
    plt.tight_layout()
    figs["01_concordance_distribution"] = fig1
    caps["01_concordance_distribution"] = "Protein/gene IDs split into concordant, discordant, glycosylation-specific, and protein-specific classes."

    # 2. Global scatter
    sc = merged_gene.dropna(subset=["log2FC_glyco", "log2FC_prot"]).copy()
    if not sc.empty:
        fig2, ax2 = plt.subplots(figsize=(7.2, 6.2))
        sizes = np.clip(sc["glyco_peptide_count"].fillna(1).astype(float) * 18, 30, 220)
        for status, sub in sc.groupby("Status", dropna=False):
            idx = sub.index
            ax2.scatter(
                sub["log2FC_prot"],
                sub["log2FC_glyco"],
                s=sizes.loc[idx] if hasattr(sizes, "loc") else np.asarray(sizes),
                alpha=0.82,
                color=cmap.get(str(status), "#999999") or "#999999",
                label=str(status),
                edgecolors="none",
            )
        ax2.axvline(0, color="gray", ls="--", lw=1)
        ax2.axhline(0, color="gray", ls="--", lw=1)
        ax2.axvline(prot_lfc_thr, color="#444", ls=":", lw=1)
        ax2.axvline(-prot_lfc_thr, color="#444", ls=":", lw=1)
        ax2.axhline(glyco_lfc_thr, color="#444", ls=":", lw=1)
        ax2.axhline(-glyco_lfc_thr, color="#444", ls=":", lw=1)
        ax2.set_xlabel("Protein log$_2$FC")
        ax2.set_ylabel("Glyco log$_2$FC")
        ax2.set_title("Global Glyco vs Protein Fold-Change Concordance", pad=12)
        ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=figure_style.LEGEND)
        figure_style.clean_spines(ax2)
        figure_style.style_axes(ax2)
        plt.tight_layout()
        figs["02_global_concordance_scatter"] = fig2
        caps["02_global_concordance_scatter"] = "Bubble size reflects glycopeptide support; dotted lines mark log2FC thresholds."

    # 3. Top discordant genes
    disc = merged_gene[merged_gene["Status"].str.contains("Discordant", na=False)].copy()
    if not disc.empty:
        disc = disc.sort_values("Abs_Delta_log2FC", ascending=False).head(20)
        fig3, ax3 = plt.subplots(figsize=(8, max(4.5, 0.32 * len(disc))))
        y = np.arange(len(disc))
        ax3.scatter(disc["log2FC_prot"], y, label="Protein", s=60)
        ax3.scatter(disc["log2FC_glyco"], y, label="Glyco", s=60)
        for i, (_, row) in enumerate(disc.iterrows()):
            ax3.plot([row["log2FC_prot"], row["log2FC_glyco"]], [i, i], lw=1.8, color="#888")
        ax3.axvline(0, color="black", ls="--", lw=1)
        ax3.set_yticks(y)
        ax3.set_yticklabels(disc["Gene"])
        ax3.set_xlabel("log$_2$FC")
        ax3.set_title("Top Discordant Protein/gene IDs", pad=12)
        ax3.legend(frameon=False, fontsize=figure_style.LEGEND)
        figure_style.clean_spines(ax3)
        figure_style.style_axes(ax3)
        plt.tight_layout()
        figs["03_top_discordant_genes"] = fig3
        caps["03_top_discordant_genes"] = "Protein/gene IDs with the largest glyco-versus-protein fold-change disagreement."

    # 4. Real clustermap
    hm = merged_gene[merged_gene["Status"] != "Non-significant"].dropna(subset=["log2FC_glyco", "log2FC_prot"]).copy()
    if not hm.empty:
        hm = hm.sort_values("Abs_Delta_log2FC", ascending=False).head(top_n_heatmap).set_index("Gene")[["log2FC_glyco", "log2FC_prot"]]
        hm.columns = ["Glyco log2FC", "Protein log2FC"]
        cg = sns.clustermap(hm, cmap="coolwarm", center=0, linewidths=0.2, figsize=(6.4, max(5, 0.22 * len(hm))), cbar_kws={"label": "log2FC"})
        cg.fig.suptitle("Hierarchical Clustering of Differential Signal", y=1.02)
        figs["04_hierarchical_clustermap"] = cg.fig
        caps["04_hierarchical_clustermap"] = "True hierarchical clustering across significant genes using glyco and protein log2FC values."

    # 5. Ratio heatmap
    ratio_mat = build_global_ratio_matrix(
        merged_gene, glyco_df, prot_df, g_int_cols, p_int_cols,
        min_intensity=min_intensity_ratio, median_center=median_center_ratio, glycopeptide_only=True
    )
    if not ratio_mat.empty:
        ranking = ratio_mat.mean(axis=1).sort_values(ascending=False).head(top_n_ratio).index
        ratio_top = ratio_mat.loc[ranking]
        fig5, ax5 = plt.subplots(figsize=(8.2, max(4.5, 0.28 * len(ratio_top))))
        sns.heatmap(ratio_top.fillna(0), cmap="vlag", center=0, ax=ax5, cbar_kws={"label": "log2 glyco signal - log2 protein signal", "shrink": 0.65})
        ax5.set_title("Relative Glyco-to-Protein Ratio Map", pad=12)
        ax5.set_ylabel("")
        plt.tight_layout()
        figs["05_log2_ratio_heatmap"] = fig5
        caps["05_log2_ratio_heatmap"] = "Relative glyco-protein signal shown as log2 glyco - log2 protein, not absolute occupancy."

    return FigurePack(figures=figs, captions=caps)

def generate_report_bundle(
    merged_df: pd.DataFrame,
    glyco_df: pd.DataFrame,
    prot_df: pd.DataFrame,
    figure_pack: FigurePack,
) -> Tuple[bytes, bytes]:
    zip_buf = io.BytesIO()
    pdf_buf = io.BytesIO()

    with PdfPages(pdf_buf) as pdf:
        title_page = plt.figure(figsize=(8.3, 6.2))
        title_page.clf()
        title_page.text(0.5, 0.72, "Glyco-Proteome Integrator (GPI)", ha="center", va="center", size=21, weight="bold", color="#005a9c")
        title_page.text(0.5, 0.60, "Evidence-aware multi-omic integration report", ha="center", va="center", size=14)
        title_page.text(0.5, 0.50, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", ha="center", va="center", size=11, color="gray")
        title_page.text(0.5, 0.34, "Protein/glycoprotein-level glyco calls are filtered using glycopeptide support and directional consistency.", ha="center", va="center", size=11)
        pdf.savefig(title_page, bbox_inches="tight")
        plt.close(title_page)

        summary_page = plt.figure(figsize=(8.3, 6.2))
        summary_page.clf()
        ax = summary_page.add_axes([0.08, 0.08, 0.84, 0.84])
        ax.axis("off")
        lines = [
            f"Total glyco rows: {glyco_df.shape[0]:,}",
            f"Total proteome rows: {prot_df.shape[0]:,}",
            f"Integrated protein IDs: {merged_df.shape[0]:,}",
            f"Concordant Up: {(merged_df['Status'] == 'Concordant Up').sum():,}",
            f"Concordant Down: {(merged_df['Status'] == 'Concordant Down').sum():,}",
            f"Discordant protein IDs: {merged_df['Status'].str.contains('Discordant', na=False).sum():,}",
            f"Glycosylation-specific protein IDs: {merged_df['Biological_Interpretation'].str.contains('Glycosylation-specific', na=False).sum():,}",
            f"Protein-only protein IDs: {merged_df['Biological_Interpretation'].str.contains('Protein-only', na=False).sum():,}",
            f"Glyco change, protein not measured: {merged_df['Biological_Interpretation'].str.contains('protein not measured', na=False).sum():,}",
        ]
        ax.text(0.0, 1.0, "Analysis Summary", fontsize=18, fontweight="bold", va="top", color="#005a9c")
        for i, line in enumerate(lines):
            ax.text(0.02, 0.90 - i * 0.08, line, fontsize=12, va="top")
        pdf.savefig(summary_page, bbox_inches="tight")
        plt.close(summary_page)

        for name, fig in figure_pack.figures.items():
            pdf.savefig(fig, bbox_inches="tight")

    # FIX: pdf_bytes must be read AFTER the `with PdfPages` block closes (flushes).
    # Previously pdf_bytes was assigned inside the block, producing a truncated/corrupt PDF.
    pdf_bytes = pdf_buf.getvalue()

    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("GPI_Analysis_Report.pdf", pdf_bytes)
        zf.writestr("tables/gpi_integrated_results.csv", merged_df.to_csv(index=False))
        zf.writestr("tables/gpi_glyco_data.csv", glyco_df.to_csv(index=False))
        zf.writestr("tables/gpi_proteome_data.csv", prot_df.to_csv(index=False))

        # Tables from the modules the bundle used to leave out. Each is a table
        # rather than a picture: their plots are plotly, which cannot be exported
        # without a Chrome install on the machine.
        for state_key, csv_name in (
            ("report_normalized_stats_table", "tables/gpi_normalized_statistics.csv"),
            ("report_enrichment_table", "tables/gpi_pathway_enrichment.csv"),
        ):
            extra = st.session_state.get(state_key)
            if isinstance(extra, pd.DataFrame) and not extra.empty:
                zf.writestr(csv_name, extra.to_csv(index=False))

        methods_text = st.session_state.get("report_enrichment_methods")
        if isinstance(methods_text, str) and methods_text.strip():
            zf.writestr("tables/gpi_pathway_enrichment_methods.txt", methods_text)
        for name, fig in figure_pack.figures.items():
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", dpi=300, bbox_inches="tight")
            zf.writestr(f"plots/{name}.png", img_buf.getvalue())
        manifest = [
            "GPI Export Bundle",
            f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "This bundle regenerates standard figures from the current thresholds.",
            "The ratio heatmap represents relative log2 glyco - log2 protein, not absolute glycan occupancy.",
            "Ratio plots filter likely non-glycopeptide rows when glycan/site annotations exist and can optionally median-center sample intensities before ratio calculation.",
        ]
        zf.writestr("README.txt", "\n".join(manifest))

    # The figures have been written to both the PDF and the ZIP, so release them.
    # Matplotlib would otherwise hold on to every one of them for the rest of the
    # session, and each export would add another set.
    for fig in figure_pack.figures.values():
        close_figure(fig)

    return pdf_bytes, zip_buf.getvalue()






def render_glycopeptide_volcano(
    glyco_df: pd.DataFrame,
    g_gene_col: str,
    g_peptide_col: Optional[str],
    g_lfc_col: str,
    default_metric_col: str,
    glyco_alpha: float,
    glyco_lfc_thr: float,
):
    st.markdown("#### Glycopeptide volcano plot")
    metric_cols = [c for c in glyco_df.columns if re.search(r"(?i)(^p[._\- ]?val|^q[._\- ]?val|adj[._]?p|fdr)", str(c))]
    if default_metric_col not in metric_cols and default_metric_col in glyco_df.columns:
        metric_cols.insert(0, default_metric_col)
    if not metric_cols:
        st.info("No p-value or q-value column was detected for volcano plotting.")
        return
    c1, c2, c3 = st.columns([0.35, 0.25, 0.25])
    with c1:
        metric_col = st.selectbox("Volcano significance metric", metric_cols, index=metric_cols.index(default_metric_col) if default_metric_col in metric_cols else 0, key="volcano_metric_col")
    with c2:
        alpha = st.number_input("Volcano p/q cutoff", min_value=1e-12, max_value=1.0, value=float(glyco_alpha), step=0.01, format="%.4f", key="volcano_alpha")
    with c3:
        lfc_thr = st.number_input("Volcano |log2FC| cutoff", min_value=0.0, value=float(glyco_lfc_thr), step=0.1, format="%.2f", key="volcano_lfc")

    vdf = glyco_df.copy()
    vdf[g_lfc_col] = safe_numeric(vdf[g_lfc_col])
    vdf[metric_col] = safe_numeric(vdf[metric_col])
    vdf = vdf.dropna(subset=[g_lfc_col, metric_col]).copy()
    vdf = vdf[vdf[metric_col] > 0].copy()
    if vdf.empty:
        st.info("No valid glycopeptide rows are available after filtering missing log2FC and metric values.")
        return
    vdf["neg_log10_metric"] = -np.log10(vdf[metric_col].clip(lower=1e-300))
    vdf["VolcanoStatus"] = "Not significant"
    vdf.loc[(vdf[g_lfc_col] >= lfc_thr) & (vdf[metric_col] <= alpha), "VolcanoStatus"] = "Up regulated"
    vdf.loc[(vdf[g_lfc_col] <= -lfc_thr) & (vdf[metric_col] <= alpha), "VolcanoStatus"] = "Down regulated"
    hover_cols = [c for c in [g_gene_col, g_peptide_col, "Glycosite", "Glycan(H,N,A,F)", "Glycan", metric_col] if c and c in vdf.columns]
    fig_vol = px.scatter(
        vdf,
        x=g_lfc_col,
        y="neg_log10_metric",
        color="VolcanoStatus",
        color_discrete_map=gpi_status_colors(),
        hover_data=hover_cols,
        labels={g_lfc_col: "log<sub>2</sub> Fold-Change", "neg_log10_metric": f"-log<sub>10</sub>({metric_col})"},
        height=620,
    )
    fig_vol.add_vline(x=0, line_dash="solid", line_color="black")
    fig_vol.add_vline(x=lfc_thr, line_dash="dash", line_color="gray")
    fig_vol.add_vline(x=-lfc_thr, line_dash="dash", line_color="gray")
    fig_vol.add_hline(y=-np.log10(alpha), line_dash="dash", line_color="gray")
    fig_vol.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=35, l=45, r=40, b=55))
    show_plot(
        fig_vol, "glycopeptide_volcano_interactive",
        help=dict(
            what_it_shows="Every glycopeptide, with the size of its change left to right "
                          "and the strength of the evidence for it going up.",
            how_it_is_made=[
                "One dot per glycopeptide row, taken from the glyco results table as it "
                "came; nothing is recalculated here.",
                "Colour is the call made by the two thresholds.",
            ],
            formula="x = log2FC\ny = -log10(metric)\n\n"
                    "significant if  metric <= alpha  AND  |log2FC| >= cutoff",
            read_it_as="Far from the centre and high up is a large change with good "
                       "evidence. High but near the centre is a small change measured well.",
            caveat="This says nothing about the protein. A glycopeptide here may be moving "
                   "only because its whole protein is.",
        ),
        static_builder=lambda: figure_style.static_scatter(
            vdf, g_lfc_col, "neg_log10_metric", color="VolcanoStatus",
            color_map=gpi_status_colors(),
            xlabel="log$_2$ Fold-Change", ylabel=f"-log$_{{10}}$({metric_col})",
            legend_title="Status",
            vlines=(0, lfc_thr, -lfc_thr),
            hlines=(-np.log10(alpha),)),
    )
    show_cols = [c for c in [g_gene_col, g_peptide_col, "Glycosite", g_lfc_col, metric_col, "VolcanoStatus"] if c and c in vdf.columns]
    st.dataframe(vdf.sort_values(metric_col).head(100)[show_cols], width="stretch", hide_index=True)
    add_dataframe_download_buttons(vdf[show_cols], "glycopeptide_volcano_table", key_suffix="glycopeptide_volcano")



# -----------------------------------------------------------------------------
# Additional biologically focused visualization modules
# -----------------------------------------------------------------------------
def _compact_label(value: object, max_len: int = 46) -> str:
    text = "" if pd.isna(value) else str(value)
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def render_evidence_score_landscape(merged_gene: pd.DataFrame):
    """Prioritization map: protein-normalized delta versus evidence score."""
    st.markdown("#### Evidence score landscape")
    if merged_gene.empty or "Evidence_Score" not in merged_gene.columns:
        st.info("No integrated evidence score is available.")
        return

    plot_df = merged_gene.copy()
    plot_df["Abs_Delta_log2FC"] = safe_numeric(plot_df.get("Abs_Delta_log2FC", np.nan))
    plot_df["Evidence_Score"] = safe_numeric(plot_df.get("Evidence_Score", np.nan))
    plot_df = plot_df.dropna(subset=["Abs_Delta_log2FC", "Evidence_Score"])
    if plot_df.empty:
        st.info("No proteins have both delta and evidence-score values.")
        return

    # The top of the range follows the data, so it has to be checked: if every
    # evidence score is the same, or zero, the range would be empty and the
    # slider cannot be drawn.
    score_cap = (
        float(np.nanpercentile(plot_df["Evidence_Score"], 99))
        if plot_df["Evidence_Score"].notna().any()
        else 1.0
    )
    if not np.isfinite(score_cap) or score_cap <= 0.0:
        score_cap = 1.0

    min_score = st.slider(
        "Minimum evidence score to display",
        min_value=0.0,
        max_value=score_cap,
        value=0.0,
        step=0.5,
        key="evidence_score_min_display",
    )
    plot_df = plot_df[plot_df["Evidence_Score"] >= min_score].copy()
    if plot_df.empty:
        st.info("No proteins remain after the evidence-score filter.")
        return

    hover_cols = [c for c in [
        "Gene", "DisplayGeneName", "Biological_Interpretation", "Evidence_Tier",
        "log2FC_glyco", "log2FC_prot", "Delta_log2FC", "glyco_significant_peptides",
        "glyco_significant_sites", "glyco_consistency", "metric_glyco_best", "metric_prot_best",
    ] if c in plot_df.columns]

    fig = px.scatter(
        plot_df,
        x="Abs_Delta_log2FC",
        y="Evidence_Score",
        color="Evidence_Tier" if "Evidence_Tier" in plot_df.columns else None,
        size="glyco_significant_peptides" if "glyco_significant_peptides" in plot_df.columns else None,
        hover_data=hover_cols,
        labels={
            "Abs_Delta_log2FC": "Absolute glyco minus protein log2FC",
            "Evidence_Score": "Evidence score",
        },
        height=600,
        title="Candidate prioritization: protein-normalized effect size vs evidence support",
    )
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    fig.add_vline(x=1.0, line_dash="dash", line_color="gray")
    show_plot(
        fig, "gpi_evidence_score_landscape",
        help=dict(
            what_it_shows="Candidates placed by how large their glyco-minus-protein effect "
                          "is and how much evidence stands behind it.",
            how_it_is_made=[
                "The effect is the absolute difference between the glyco and protein fold "
                "changes, falling back to the glyco fold change when the protein is missing.",
                "The score multiplies that effect by the significance, by how many "
                "glycopeptides supported it, and by how consistent they were.",
                "Support enters as log1p so that twenty supporting peptides do not count "
                "ten times as much as two.",
            ],
            formula="effect = |log2FC(glyco) - log2FC(protein)|\n\n"
                    "score  = effect\n"
                    "       * -log10(metric)\n"
                    "       * log1p(number of significant glycopeptides)\n"
                    "       * glyco consistency, clipped to 0..1",
            read_it_as="Top right is a large effect that several consistent glycopeptides "
                       "agree on. Bottom right is a large effect resting on one measurement.",
            caveat="The score is a ranking aid, not a statistic. It has no null distribution "
                   "and no p-value, so do not report a cutoff on it as a result.",
        ),
        static_builder=lambda: figure_style.static_scatter(
            plot_df, "Abs_Delta_log2FC", "Evidence_Score",
            color="Evidence_Tier" if "Evidence_Tier" in plot_df.columns else None,
            size=("glyco_significant_peptides"
                  if "glyco_significant_peptides" in plot_df.columns else None),
            color_map=(figure_style.categorical_colors(plot_df["Evidence_Tier"])
                       if "Evidence_Tier" in plot_df.columns else None),
            xlabel="Absolute glyco minus protein log$_2$FC",
            ylabel="Evidence score", legend_title="Evidence tier",
            title="Candidate prioritization: effect size vs evidence support",
            vlines=(1.0,)),
    )

    top_tbl = plot_df.sort_values("Evidence_Score", ascending=False).head(50)
    show_cols = [c for c in [
        "Gene", "DisplayGeneName", "Evidence_Tier", "Biological_Interpretation", "Evidence_Score",
        "log2FC_glyco", "log2FC_prot", "Delta_log2FC", "glyco_significant_peptides",
        "glyco_significant_sites", "glyco_consistency", "metric_glyco_best", "metric_prot_best",
    ] if c in top_tbl.columns]
    st.dataframe(top_tbl[show_cols], width="stretch", hide_index=True)
    add_dataframe_download_buttons(top_tbl[show_cols], "gpi_top_evidence_score_candidates", key_suffix="evidence_score_landscape")


def render_protein_normalized_glycopeptide_volcano(
    glyco_df: pd.DataFrame,
    merged_gene: pd.DataFrame,
    g_gene_col: str,
    g_peptide_col: Optional[str],
    g_lfc_col: str,
    g_metric_col: str,
    glyco_alpha: float,
    glyco_lfc_thr: float,
):
    """Volcano-like view using row-level glyco minus total-protein log2FC."""
    st.markdown("#### Protein-normalized glycopeptide volcano")
    if glyco_df.empty:
        st.info("No glycoproteome rows are available.")
        return

    delta_thr = st.number_input(
        "Protein-normalized delta cutoff",
        min_value=0.0,
        value=0.5,
        step=0.1,
        format="%.2f",
        key="pn_volcano_delta_thr",
        help="Used only for this plot. A larger value is more conservative for glyco-specific interpretation.",
    )

    feature_df = build_glycoproteome_first_feature_table(
        glyco_df, g_gene_col, g_peptide_col, g_lfc_col, g_metric_col, glyco_alpha, glyco_lfc_thr
    )
    feature_df = add_protein_context_to_glycoform_table(feature_df, merged_gene, g_lfc_col, delta_thr=delta_thr)
    feature_df[g_metric_col] = safe_numeric(feature_df[g_metric_col])
    feature_df["Glyco_minus_Protein_log2FC"] = safe_numeric(feature_df.get("Glyco_minus_Protein_log2FC", np.nan))
    feature_df["neg_log10_metric"] = -np.log10(feature_df[g_metric_col].clip(lower=1e-300))

    plot_df = feature_df.dropna(subset=["Glyco_minus_Protein_log2FC", "neg_log10_metric"]).copy()
    if plot_df.empty:
        st.info("No matched total-protein context is available for protein-normalized volcano plotting.")
        return

    plot_df["Protein_Normalized_Class"] = "Other / weak protein-normalized signal"
    plot_df.loc[
        plot_df.get("Glyco_Significant", False).astype(bool) & (plot_df["Glyco_minus_Protein_log2FC"] >= delta_thr),
        "Protein_Normalized_Class",
    ] = "Protein-normalized glyco up"
    plot_df.loc[
        plot_df.get("Glyco_Significant", False).astype(bool) & (plot_df["Glyco_minus_Protein_log2FC"] <= -delta_thr),
        "Protein_Normalized_Class",
    ] = "Protein-normalized glyco down"
    plot_df.loc[
        plot_df.get("Glyco_Significant", False).astype(bool) & (plot_df["Glyco_minus_Protein_log2FC"].abs() < delta_thr),
        "Protein_Normalized_Class",
    ] = "Likely protein-abundance explained"

    glycan_col = detect_glycan_col(plot_df)
    hover_cols = [c for c in [
        "GeneKey", g_gene_col, g_peptide_col, "Glycosite", glycan_col,
        g_lfc_col, "Total_Protein_log2FC", "Glyco_minus_Protein_log2FC",
        g_metric_col, "Protein_Context_Interpretation",
    ] if c and c in plot_df.columns]

    fig = px.scatter(
        plot_df,
        x="Glyco_minus_Protein_log2FC",
        y="neg_log10_metric",
        color="Protein_Normalized_Class",
        hover_data=hover_cols,
        labels={
            "Glyco_minus_Protein_log2FC": "Glycopeptide log2FC minus total-protein log2FC",
            "neg_log10_metric": f"-log10({g_metric_col})",
        },
        height=620,
        title="Protein-normalized glycopeptide evidence",
    )
    fig.add_vline(x=0, line_dash="solid", line_color="black")
    fig.add_vline(x=delta_thr, line_dash="dash", line_color="gray")
    fig.add_vline(x=-delta_thr, line_dash="dash", line_color="gray")
    if glyco_alpha > 0:
        fig.add_hline(y=-np.log10(glyco_alpha), line_dash="dot", line_color="gray")
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    show_plot(
        fig, "protein_normalized_glycopeptide_volcano",
        help=dict(
            what_it_shows="A volcano of the glycosylation change with the protein's own "
                          "change taken out, so what is left is glycosylation.",
            how_it_is_made=[
                "Each glycopeptide's protein fold change is subtracted from its own.",
                "The significance on the vertical axis is still the glycopeptide's, because "
                "subtracting the two fold changes does not give a new test.",
            ],
            formula="x = log2FC(glyco) - log2FC(protein)\n"
                    "y = -log10(metric of the glycopeptide)",
            read_it_as="A glycopeptide far from zero here changed more, or less, than its "
                       "protein did. One near zero changed exactly as much as its protein, "
                       "whatever the size of that change.",
            caveat="The vertical axis is borrowed from the glyco test and does not account "
                   "for the uncertainty in the protein measurement that was subtracted, so "
                   "it overstates the confidence in the difference.",
        ),
        static_builder=lambda: figure_style.static_scatter(
            plot_df, "Glyco_minus_Protein_log2FC", "neg_log10_metric",
            color="Protein_Normalized_Class",
            color_map=figure_style.categorical_colors(
                plot_df["Protein_Normalized_Class"]),
            xlabel="Glycopeptide log$_2$FC minus total-protein log$_2$FC",
            ylabel=f"-log$_{{10}}$({g_metric_col})", legend_title="Class",
            title="Protein-normalized glycopeptide evidence",
            vlines=(0, delta_thr, -delta_thr),
            hlines=((-np.log10(glyco_alpha),) if glyco_alpha > 0 else ())),
    )

    help_popover(
        "This view is often more useful than a standard volcano because each glycopeptide is adjusted by matched total-protein log2FC. "
        "It does not prove occupancy; it ranks glycoform changes that are larger than the protein abundance change.", label="How to read this view"
    )
    show_cols = [c for c in [
        "GeneKey", g_gene_col, g_peptide_col, "Glycosite", glycan_col,
        g_lfc_col, "Total_Protein_log2FC", "Glyco_minus_Protein_log2FC",
        g_metric_col, "Protein_Normalized_Class", "Protein_Context_Interpretation",
    ] if c and c in plot_df.columns]
    st.dataframe(plot_df.sort_values("neg_log10_metric", ascending=False)[show_cols].head(500), width="stretch", hide_index=True)
    add_dataframe_download_buttons(plot_df[show_cols], "protein_normalized_glycopeptide_table", key_suffix="protein_normalized_volcano")


def render_global_glycan_composition_summary(
    glyco_df: pd.DataFrame,
    merged_gene: pd.DataFrame,
    g_gene_col: str,
    g_peptide_col: Optional[str],
    g_lfc_col: str,
    g_metric_col: str,
    glyco_alpha: float,
    glyco_lfc_thr: float,
):
    """Summarize which glycan compositions dominate significant glycopeptide calls."""
    st.markdown("#### Glycan composition summary")
    glycan_col = detect_glycan_col(glyco_df)
    if glycan_col is None:
        st.info("No glycan composition/annotation column was detected.")
        return

    feature_df = build_glycoproteome_first_feature_table(
        glyco_df, g_gene_col, g_peptide_col, g_lfc_col, g_metric_col, glyco_alpha, glyco_lfc_thr
    )
    feature_df = add_protein_context_to_glycoform_table(feature_df, merged_gene, g_lfc_col, delta_thr=float(ss.get("gpi_delta_thr", 0.5)))
    feature_df[g_lfc_col] = safe_numeric(feature_df[g_lfc_col])
    feature_df[g_metric_col] = safe_numeric(feature_df[g_metric_col])
    sig_only = st.checkbox("Show significant glycopeptides only", value=True, key="glycan_summary_sig_only")
    use_df = feature_df[feature_df["Glyco_Significant"]].copy() if sig_only else feature_df.copy()
    use_df = use_df.dropna(subset=[glycan_col])
    use_df = use_df[use_df[glycan_col].astype(str).str.strip().str.lower().ne("nan")]
    if use_df.empty:
        st.info("No glycan-annotated rows are available under the current filter.")
        return

    top_n = st.slider("Top N glycan compositions", 5, 40, 20, 5, key="glycan_summary_top_n")
    use_df["Glycan_Label"] = use_df[glycan_col].apply(lambda x: _compact_label(x, 70))
    use_df["Direction"] = np.where(use_df[g_lfc_col] >= 0, "Up", "Down")

    counts = (
        use_df.groupby(["Glycan_Label", "Direction"], dropna=False)
        .size()
        .reset_index(name="Glycopeptide_Count")
    )
    top_glycans = counts.groupby("Glycan_Label")["Glycopeptide_Count"].sum().sort_values(ascending=False).head(top_n).index
    counts = counts[counts["Glycan_Label"].isin(top_glycans)].copy()

    fig = px.bar(
        counts,
        x="Glycopeptide_Count",
        y="Glycan_Label",
        color="Direction",
        orientation="h",
        barmode="stack",
        labels={"Glycopeptide_Count": "Glycopeptide count", "Glycan_Label": "Glycan composition"},
        height=max(480, 26 * len(top_glycans)),
        title="Dominant glycan compositions among glycopeptide calls",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, plot_bgcolor="white", paper_bgcolor="white")
    show_plot(
        fig, "glycan_composition_summary",
        help=dict(
            what_it_shows="Which glycan compositions the significant glycopeptides carried, "
                          "counted across the dataset.",
            how_it_is_made=[
                "Glycopeptides passing the thresholds are grouped by their reported "
                "composition and counted.",
                "Compositions are shown as named residues; the counts come from the search "
                "output unchanged.",
            ],
            formula="four numbers  -> Hex HexNAc NeuAc Fuc\n"
                    "five numbers  -> Hex HexNAc NeuAc Fuc NeuGc\n\n"
                    "2 2 0 0  ->  Hex2HexNAc2",
            caveat="This counts identifications, not abundance, and reflects what the search "
                   "database contained as much as what was on the protein.",
        ),
        static_builder=lambda: figure_style.static_bar(
            counts.groupby("Glycan_Label", as_index=False)["Glycopeptide_Count"].sum()
                  .sort_values("Glycopeptide_Count"),
            "Glycan_Label", "Glycopeptide_Count", horizontal=True,
            xlabel="Glycopeptide count", ylabel="Glycan composition",
            title="Dominant glycan compositions among glycopeptide calls"),
    )

    summary = (
        use_df.groupby("Glycan_Label")
        .agg(
            glycopeptide_count=(g_lfc_col, "size"),
            unique_genes=("GeneKey", pd.Series.nunique),
            median_glyco_log2FC=(g_lfc_col, "median"),
            median_protein_normalized_delta=("Glyco_minus_Protein_log2FC", "median"),
            best_metric=(g_metric_col, "min"),
        )
        .reset_index()
        .sort_values(["glycopeptide_count", "best_metric"], ascending=[False, True])
    )
    st.dataframe(summary.head(100), width="stretch", hide_index=True)
    add_dataframe_download_buttons(summary, "glycan_composition_summary_table", key_suffix="glycan_composition_summary")


def render_targeted_site_glycan_matrix(
    glyco_sub: pd.DataFrame,
    gene_row: pd.DataFrame,
    chosen_gene: str,
    g_lfc_col: str,
    g_metric_col: str,
    glyco_alpha: float,
    glyco_lfc_thr: float,
):
    """Within-protein matrix: glycosite by glycan composition."""
    st.markdown("#### Site-by-glycan matrix")
    if glyco_sub.empty:
        st.info("No glycoproteome rows are available for this protein/gene.")
        return

    glycan_col = detect_glycan_col(glyco_sub)
    if glycan_col is None:
        st.info("No glycan composition/annotation column was detected for this protein/gene.")
        return

    df = glyco_sub.copy()
    df[g_lfc_col] = safe_numeric(df[g_lfc_col])
    df[g_metric_col] = safe_numeric(df[g_metric_col])
    if "Glycosite" not in df.columns:
        df["Glycosite"] = "UnknownSite"

    protein_lfc = np.nan
    if gene_row is not None and not gene_row.empty and "log2FC_prot" in gene_row.columns:
        protein_lfc = pd.to_numeric(gene_row["log2FC_prot"], errors="coerce").iloc[0]
    df["Total_Protein_log2FC"] = protein_lfc
    df["Glyco_minus_Protein_log2FC"] = df[g_lfc_col] - protein_lfc if pd.notna(protein_lfc) else np.nan
    df["Significant"] = (df[g_lfc_col].abs() >= glyco_lfc_thr) & (df[g_metric_col] <= glyco_alpha)
    df["Glycan_Label"] = df[glycan_col].apply(lambda x: _compact_label(x, 42))
    df["Site_Label"] = df["Glycosite"].apply(lambda x: _compact_label(x, 36))

    value_choice = st.radio(
        "Matrix value",
        ["Glycopeptide log2FC", "Glyco minus protein log2FC"],
        horizontal=True,
        key=f"site_glycan_matrix_value_{chosen_gene}",
    )
    value_col = "Glyco_minus_Protein_log2FC" if value_choice == "Glyco minus protein log2FC" else g_lfc_col
    if df[value_col].dropna().empty:
        st.info("The selected matrix value is not available for this protein/gene.")
        return

    max_cols = st.slider("Maximum glycan columns", 5, 40, 20, 5, key=f"site_glycan_max_cols_{chosen_gene}")
    keep_glycans = df["Glycan_Label"].value_counts().head(max_cols).index
    df = df[df["Glycan_Label"].isin(keep_glycans)].copy()

    mat = df.pivot_table(index="Site_Label", columns="Glycan_Label", values=value_col, aggfunc="median")
    sig_mat = df.pivot_table(index="Site_Label", columns="Glycan_Label", values="Significant", aggfunc="max").reindex(index=mat.index, columns=mat.columns)
    if mat.empty:
        st.info("No site-by-glycan matrix could be built for this protein/gene.")
        return

    fig, ax = plt.subplots(figsize=(max(8.0, 0.48 * mat.shape[1]), max(4.5, 0.45 * mat.shape[0])))
    sns.heatmap(
        mat,
        cmap="vlag",
        center=0,
        ax=ax,
        linewidths=0.25,
        linecolor="white",
        cbar_kws={"label": value_col.replace("_", " "), "shrink": 0.75},
    )
    for yi, site in enumerate(mat.index):
        for xi, glycan in enumerate(mat.columns):
            try:
                if bool(sig_mat.loc[site, glycan]):
                    ax.text(xi + 0.5, yi + 0.5, "*", ha="center", va="center", color="black", fontsize=12, fontweight="bold")
            except Exception:
                pass
    ax.set_title(f"{chosen_gene}: glycosite by glycan composition", pad=12)
    ax.set_xlabel("Glycan composition")
    ax.set_ylabel("Glycosite")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    figure_style.style_axes(ax, ticks_outward=False)
    plt.tight_layout()
    show_figure(fig)
    add_plot_download_buttons(fig, f"{chosen_gene}_site_glycan_matrix")
    help_popover("Asterisks mark glycopeptide rows passing the selected glyco significance and fold-change thresholds. Empty cells mean no observed row for that site/glycan combination.", label="How to read this plot")

    export_cols = [c for c in ["Site_Label", "Glycan_Label", g_lfc_col, "Total_Protein_log2FC", "Glyco_minus_Protein_log2FC", g_metric_col, "Significant"] if c in df.columns]
    st.dataframe(df[export_cols].sort_values(["Site_Label", "Glycan_Label"]), width="stretch", hide_index=True)
    add_dataframe_download_buttons(df[export_cols], f"{chosen_gene}_site_glycan_matrix_table", key_suffix=f"site_glycan_{chosen_gene}")

def render_professional_gpi_start_panel(upload_disabled: bool = True):
    """Professional first-run landing panel for the Glyco-Proteome Integrator."""
    button_text = "Upload data to enable integration" if upload_disabled else "Run Integration"

    st.markdown(
        """
        <style>
        .gpi-start-wrap {
            margin-top: 1.4rem;
            margin-bottom: 1.5rem;
        }
        .gpi-start-title {
            font-size: 1.85rem;
            line-height: 1.15;
            font-weight: 700;
            color: #005a9c;
            margin-bottom: 0.35rem;
            letter-spacing: -0.01em;
        }
        .gpi-start-subtitle {
            font-size: 1.02rem;
            color: #2f3a45;
            margin-bottom: 1.6rem;
            max-width: 980px;
            line-height: 1.55;
        }
        .gpi-step-card {
            border: 1px solid #d9e2ef;
            border-radius: 10px;
            padding: 22px 24px;
            background: #f8fbff;
            min-height: 138px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        }
        .gpi-step-number {
            width: 42px;
            height: 42px;
            border-radius: 50%;
            background: #005a9c;
            color: white;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-right: 14px;
            font-size: 1rem;
            vertical-align: middle;
        }
        .gpi-step-heading {
            font-size: 1.15rem;
            font-weight: 700;
            color: #005a9c;
            vertical-align: middle;
        }
        .gpi-step-body {
            color: #2f3a45;
            margin-left: 58px;
            margin-top: 8px;
            font-size: 0.96rem;
            line-height: 1.5;
        }
        .gpi-step-arrow {
            text-align: center;
            font-size: 2.2rem;
            color: #8a94a6;
            padding-top: 45px;
            font-weight: 300;
        }
        .gpi-info-box {
            background: #eef6ff;
            border-radius: 8px;
            padding: 16px 20px;
            margin-top: 24px;
            color: #004b8d;
            font-weight: 700;
            border: 1px solid #d8eaff;
        }
        .gpi-info-box-sub {
            font-weight: 400;
            margin-top: 6px;
            color: #263746;
        }
        .gpi-warning-box {
            background: #fff8e5;
            border-radius: 8px;
            padding: 16px 20px;
            margin-top: 14px;
            color: #8a5a00;
            font-weight: 700;
            border: 1px solid #f5e4b6;
        }
        .gpi-warning-box-sub {
            font-weight: 400;
            margin-top: 6px;
            color: #5f4300;
        }
        .gpi-muted-button {
            border: 1px solid #d9dfe8;
            border-radius: 7px;
            padding: 10px 18px;
            text-align: center;
            color: #8a94a6;
            font-weight: 600;
            margin-top: 28px;
            background: #ffffff;
        }
        .gpi-active-button-note {
            border: 1px solid #b8d6f2;
            border-radius: 7px;
            padding: 10px 18px;
            text-align: center;
            color: #005a9c;
            font-weight: 700;
            margin-top: 28px;
            background: #f8fbff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="gpi-start-wrap">
            <div class="gpi-start-title">Start Here</div>
            <div class="gpi-start-subtitle">
                Combine glycopeptide results with total protein results from the <b>same comparison</b> to see whether each
                glyco change is glycosylation-specific or simply follows the amount of protein.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, arrow_col, col2 = st.columns([0.46, 0.08, 0.46])

    with col1:
        st.markdown(
            """
            <div class="gpi-step-card">
                <div>
                    <span class="gpi-step-number">1</span>
                    <span class="gpi-step-heading">Upload Glyco Results</span>
                </div>
                <div class="gpi-step-body">
                    The differential results table from GlycoExplorer (Statistical Analysis Suite &rarr; Download Full Dataset),
                    or any table with gene, log2FC and p/q-value per glycopeptide.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with arrow_col:
        st.markdown("<div class='gpi-step-arrow'>›</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            """
            <div class="gpi-step-card">
                <div>
                    <span class="gpi-step-number">2</span>
                    <span class="gpi-step-heading">Upload Protein Results</span>
                </div>
                <div class="gpi-step-body">
                    The differential results table from Total Proteome (TMT or Label-Free) for the same groups, compared
                    in the same direction (for example Treated vs Control in both).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="gpi-info-box">
            Upload glycoproteome and total protein data using the left sidebar
            <div class="gpi-info-box-sub">
                Want to try it first? Open <b>Example data</b> above and load the bundled pair.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if upload_disabled:
        st.markdown(
            """
            <div class="gpi-warning-box">
                Waiting for input files
                <div class="gpi-warning-box-sub">
                    Please upload both result tables to enable the integration workflow.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    btn_class = "gpi-muted-button" if upload_disabled else "gpi-active-button-note"
    st.markdown(f"<div class='{btn_class}'>{button_text}</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Main app
# -----------------------------------------------------------------------------

# =============================================================================
# Hosted-safe download behavior aligned with GlycoExplorer
# =============================================================================
# IMPORTANT:
# On Posit/RStudio Connect, Python runs on the Connect server/container.
# Directly writing to Path.home()/Downloads will save on the server, not on the
# user's laptop. These wrappers keep direct Save-to-Downloads behavior for local
# standalone Windows/Mac, but switch to browser download buttons when hosted.

# The following helpers intentionally use the same environment switches as the
# GlycoExplorer utility module:
#   GLYCOEXPLORER_HOSTED=1      -> browser downloads only
#   GLYCOEXPLORER_SAVE_MODE     -> browser | local | hybrid
#   GLYCOEXPLORER_DOWNLOAD_DIR  -> optional local standalone save path

def _env_to_bool_for_downloads(value):
    if value is None:
        return None
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on", "hosted", "connect"}:
        return True
    if value in {"0", "false", "no", "n", "off", "local", "standalone"}:
        return False
    return None


def _is_hosted_mode() -> bool:
    """True when the app is not running on the user's own computer.

    Delegates so every download button in the project answers this the same way.
    See download_utility.is_hosted_mode.
    """
    from download_utility import is_hosted_mode as _shared

    return _shared()


def _get_save_mode() -> str:
    """How downloads should be delivered: dialog, browser, local or hybrid.

    Delegates so every download button in the project answers this the same way.
    See download_utility.get_save_mode.
    """
    from download_utility import get_save_mode as _shared

    return _shared()


def _get_downloads_dir():
    """The folder a direct save writes to on this computer.

    Delegates so every direct save resolves its destination the same way, and so
    none can write to a server. See download_utility._get_downloads_dir.
    """
    from download_utility import _get_downloads_dir as _shared

    return _shared()


def _safe_download_filename(filename):
    import re

    filename = str(filename).strip()
    filename = re.sub(r'[<>:"/\\|?*\x00-\x1F]+', "_", filename)
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", filename)
    filename = filename.strip("._")
    return filename or "downloaded_file"


def _guess_mime_from_filename(filename):
    import mimetypes

    mime, _ = mimetypes.guess_type(str(filename))
    if mime:
        return mime

    lower = str(filename).lower()
    if lower.endswith(".csv"):
        return "text/csv"
    if lower.endswith(".tsv") or lower.endswith(".txt"):
        return "text/plain"
    if lower.endswith(".xlsx"):
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    if lower.endswith(".pdf"):
        return "application/pdf"
    if lower.endswith(".zip"):
        return "application/zip"
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".svg"):
        return "image/svg+xml"
    if lower.endswith(".html"):
        return "text/html"
    return "application/octet-stream"


def _coerce_to_bytes_for_downloads(data):
    from io import BytesIO
    from pathlib import Path

    if data is None:
        raise ValueError("No file data was available.")
    if isinstance(data, BytesIO):
        return data.getvalue()
    if isinstance(data, memoryview):
        return data.tobytes()
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, bytes):
        return data
    if isinstance(data, Path):
        return data.read_bytes()
    if isinstance(data, str):
        possible_path = Path(data).expanduser()
        if possible_path.exists() and possible_path.is_file():
            return possible_path.read_bytes()
        return data.encode("utf-8")
    return bytes(data)


def _hosted_download_button(data, filename, label=None, key_prefix="hosted_download"):
    import uuid
    import streamlit as st

    safe_name = _safe_download_filename(filename)
    file_bytes = _coerce_to_bytes_for_downloads(data)
    st.download_button(
        label=label or f"Download {safe_name}",
        data=file_bytes,
        file_name=safe_name,
        mime=_guess_mime_from_filename(safe_name),
        key=f"{key_prefix}_{safe_name}_{uuid.uuid4().hex[:8]}",
        width="stretch",
    )
    st.info("Hosted mode detected: use the browser download button above. Direct server-side saving is disabled.")
    return f"{safe_name} ready for browser download"


def _save_bytes_to_downloads(data, filename):
    """
    Local standalone: save directly to Downloads.
    Hosted/RConnect: use browser download instead of writing to the server.
    """
    from pathlib import Path

    file_bytes = _coerce_to_bytes_for_downloads(data)
    safe_name = _safe_download_filename(filename)

    if _is_hosted_mode():
        return _hosted_download_button(file_bytes, safe_name)

    outdir = _get_downloads_dir()
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / safe_name

    base_outpath = outpath
    counter = 1
    while outpath.exists():
        outpath = base_outpath.with_name(f"{base_outpath.stem}_{counter}{base_outpath.suffix}")
        counter += 1

    outpath.write_bytes(file_bytes)
    return outpath


def _save_file_to_downloads(source_path, filename=None):
    from pathlib import Path

    source_path = Path(source_path)
    return _save_bytes_to_downloads(source_path.read_bytes(), filename or source_path.name)


def add_hosted_safe_file_download_button(label, data, file_name, key, use_container_width=True):
    """
    One-call helper for new export buttons.
    Hosted/RConnect: st.download_button.
    Local standalone: direct Save-to-Downloads st.button.
    """
    import streamlit as st

    safe_name = _safe_download_filename(file_name)
    file_bytes = _coerce_to_bytes_for_downloads(data)

    if _is_hosted_mode():
        return st.download_button(
            label=label,
            data=file_bytes,
            file_name=safe_name,
            mime=_guess_mime_from_filename(safe_name),
            key=key,
            width=("stretch" if use_container_width else "content"),
        )

    if st.button(label, key=key, width=("stretch" if use_container_width else "content")):
        try:
            outpath = _save_bytes_to_downloads(file_bytes, safe_name)
            st.success(f"Saved to: {outpath}")
            return True
        except Exception as e:
            st.error(f"Could not save {safe_name}: {e}")
    return False


# -----------------------------------------------------------------------------
# Input-column selection, caching and navigation helpers
# -----------------------------------------------------------------------------
_LOG2FC_RE = r"(?i)log2\s*fc|log2fc|log\s*2\s*fold"


def _log2fc_candidates(df: pd.DataFrame) -> List[str]:
    """All columns that look like a log2 fold change (three-group results have one per pair)."""
    return [c for c in df.columns if re.search(_LOG2FC_RE, str(c))]


def _column_picker(label: str, df: pd.DataFrame, default: Optional[str], key: str,
                   candidates: Optional[List[str]] = None) -> Optional[str]:
    """Selectbox to confirm or correct an auto-detected column. Returns None if none chosen."""
    placeholder = "(choose a column)"
    options = list(candidates) if candidates and len(candidates) > 1 else [str(c) for c in df.columns]
    if default is None or default not in options:
        options = [placeholder] + options
        default = placeholder
    # The key includes the file's columns, so a new file starts from its own detection.
    wkey = f"{key}_{abs(hash(tuple(map(str, df.columns)))) % 10**8}"
    if wkey in ss and ss[wkey] not in options:
        del ss[wkey]
    choice = st.selectbox(label, options, index=options.index(default), key=wkey)
    return None if choice == placeholder else choice


def _metric_cols_for(df: pd.DataFrame, lfc_col: Optional[str], p_default: Optional[str],
                     q_default: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """p/q columns that belong to the chosen log2FC column.

    For pairwise columns such as 'log2FC (B vs A)' (three-group limma output) the
    matching 'q-value (B vs A)' / 'p-value (B vs A)' are used, never the overall F-test
    p-value, which belongs to a different question.
    """
    m = re.match(r"(?i)^\s*log2\s*fc\s*\((.+)\)\s*$", str(lfc_col or ""))
    if not m:
        return p_default, q_default
    pair = m.group(1).strip()
    p_col = next((c for c in df.columns if re.fullmatch(rf"(?i)p[._\- ]?value\s*\({re.escape(pair)}\)", str(c).strip())), None)
    q_col = next((c for c in df.columns if re.fullmatch(rf"(?i)(q[._\- ]?value|fdr|adj[._]?p[._\- ]?val)\s*\({re.escape(pair)}\)", str(c).strip())), None)
    return p_col, q_col


GPI_PANELS = [
    ("show_overview", "Data Integrity Check & Glyco Discovery",
     "Glycoproteome-first view, input QC, ID matching and protein-normalized integration.",
     "Step 1 · Start here: what changed, and can it be compared"),
    ("show_targeted", "Targeted Protein/Glycosite Evidence",
     "Check one protein at a time: glycopeptides, sites, glycans and the protein change.",
     "Step 2 · Check single proteins before reporting them"),
    ("show_occupancy", "Occupancy & Abundance Normalization",
     "Divide each glycopeptide by a denominator measured in the same samples: the "
     "parent protein, or the unglycosylated form of the same peptide for site occupancy.",
     "Step 3 · Is the change glycosylation, or just more protein"),
    ("show_advanced", "Advanced Integration Views",
     "Summary plots: evidence landscape, UpSet, clustermap, enrichment.",
     "Step 4 · Summary plots once thresholds are final"),
    ("show_export", "Generate Report & Export",
     "PDF report and ZIP bundle of tables and figures.",
     "Step 5 · PDF report and ZIP of tables and figures"),
]


def _take_columns(df, names):
    """
    Those columns, one each, even where the file repeats a heading.

    Selecting by name returns every column of that name, so one repeated heading
    in the upload became a repeated column in the result, and a table with two
    columns of one name can be neither drawn nor written to a sheet. The first
    occurrence is taken, which is the one the rest of the app already reads.
    """
    positions, seen = [], set()
    for wanted in names:
        if wanted in seen:
            continue
        for position, name in enumerate(df.columns):
            if name == wanted:
                positions.append(position)
                seen.add(wanted)
                break
    return df.iloc[:, positions].reset_index(drop=True)


def _numeric_column_names(df):
    """
    Names of the columns holding numbers, safe on a file with repeated headings.

    df[name] gives back a frame rather than a column when two columns share a
    name, and pd.to_numeric rejects a frame, so reading the columns by name
    failed outright on an export that repeats one. Proteomics exports repeat
    headings often enough that this has to be positional.
    """
    out = []
    for position, name in enumerate(df.columns):
        try:
            values = pd.to_numeric(df.iloc[:, position], errors="coerce")
        except Exception:
            continue
        if values.notna().any() and name not in out:
            out.append(name)
    return out


def _sanitise_multiselect_state(key, options):
    """
    Drop anything remembered for a multiselect that the options no longer offer.

    Streamlit refuses to draw a multiselect whose remembered value is not among
    its options, and the remembered value outlives a change of file, so loading
    a second dataset took the page down rather than showing the new columns.
    """
    remembered = st.session_state.get(key)
    if isinstance(remembered, list):
        kept = [v for v in remembered if v in options]
        if len(kept) != len(remembered):
            st.session_state[key] = kept


def _confirm_sample_columns(df, detected, what, key):
    """
    Show the sample columns that were found and let them be corrected.

    How they were found decides how loudly to say so. Where the names carried a
    reporter channel or the word abundance, they identified themselves and the
    list is just reported. Where the names said nothing and the columns were
    picked by what they hold, that is a guess, and a guess that silently put a
    fold change or a score in place of a sample would produce a plausible-looking
    table of wrong numbers. So it is labelled as a guess and left editable.
    """
    by_name = occupancy.find_abundance_columns(df, by_name_only=True)
    how = "name" if by_name else ("content" if detected else "none")

    if how == "content":
        st.warning(
            f"The {what} file has no reporter channel numbers or abundance labels in "
            f"its column names, so these {len(detected)} columns were picked by what "
            "they contain. Check them."
        )
    elif how == "none":
        st.warning(f"No sample columns could be found in the {what} file. Pick them below.")

    numeric = _numeric_column_names(df)
    options = list(dict.fromkeys(list(detected) + numeric))
    _sanitise_multiselect_state(key, options)

    # Tucked away when the column names identified themselves, which is most of
    # the time, and open when they did not. A picker listing every numeric column
    # in the file is a lot of screen for a question that usually has an obvious
    # answer, but it has to be reachable, because a wrong column here is divided
    # into every row and the result still looks like a result.
    confident = how == "name"
    with st.expander(
        f"Sample columns — {what}"
        + (f" ({len(detected)} found)" if confident else " — check these"),
        expanded=not confident,
    ):
        chosen = st.multiselect(
            "Per-sample quantitation columns", options,
            default=[c for c in detected if c in options], key=key,
            help="Statistics columns such as log2FC, a p-value or a fold change "
                 "must not be in this list.",
        )
    return chosen, how


# Colour separates the groups being compared; the track is named on the axis.
# The glyco box plots' own pair, so a GPI box plot and a glyco box plot show
# the same group in the same colour.
def _group_colors() -> list:
    """The two group colours, as picked under Groups & plot colours."""
    chosen = gpi_colors()
    return [chosen["group1"], chosen["group2"]]


def prepare_peptide_aggregate(glyco_df, g_int_cols, g_peptide_col):
    """
    The uploaded peptide export, collapsed to one row per sequence and matched
    to this glyco table's channels.

    Returns (aggregated, channel_pairs, problem). Exactly one of aggregated and
    problem is set, so a caller can show the result or say why there is none
    without repeating any of the checks.

    Both the per-site plots in step 2 and the occupancy statistics in step 3
    need this, and they used to ask for the file separately. One function, one
    answer, computed once per upload.
    """
    raw = ss.get("gpi_peptide_raw")
    if raw is None or getattr(raw, "empty", True):
        return None, None, "no file"

    cached = ss.get("gpi_peptide_cache")
    # Keyed on the uploaded file and on the two things about the glyco table that
    # change the answer, so step 2 and step 3 share one result and a new upload
    # replaces it. Not on id(raw): an address is reused once an object is freed.
    key = (ss.get("gpi_peptide_sig"), tuple(g_int_cols), g_peptide_col)
    if cached and cached.get("key") == key:
        return cached["aggregated"], cached["pairs"], cached["problem"]

    aggregated, pairs, problem = None, None, None
    try:
        seq_col = detect_feature_col(
            raw, ["Annotated Sequence", "Sequence"] + PEPTIDE_COL_CANDIDATES)
        pairs, _, _ = occupancy.match_channels(
            glyco_df, raw, g_int_cols, detect_intensity_cols(raw))

        if seq_col is None:
            problem = ("That peptide file has no sequence column. Expected one of: "
                       "Annotated Sequence, Sequence, Peptide.")
        elif not g_peptide_col:
            problem = ("The glyco results table has no peptide/backbone sequence column, "
                       "so the unglycosylated form cannot be looked up. Expected one of: "
                       + ", ".join(PEPTIDE_COL_CANDIDATES[:6]) + ".")
        elif len(pairs) < 4:
            problem = (f"Only {len(pairs)} channel(s) matched between the glyco file and the "
                       "peptide file, so the unglycosylated form cannot be used.")
        else:
            aggregated = occupancy.aggregate_peptide_abundances(
                raw, seq_col, list(pairs.values()))
    except Exception as exc:
        problem = f"Could not use that peptide file: {type(exc).__name__}: {exc}"

    ss["gpi_peptide_cache"] = {"key": key, "aggregated": aggregated,
                               "pairs": pairs, "problem": problem}
    return aggregated, pairs, problem


def _site_track_values(frame, rows, channel_map, how="median"):
    """
    One value per sample for a track, taken from the rows that belong to it.

    Returns a dict keyed by the glyco file's own channel names, so the three
    tracks end up on one set of samples even though each came out of a file that
    names its columns differently.

    Protein rows are several measurements of one protein, so the median of them
    is the protein's level. Glycoforms at a site, and the modified forms of one
    peptide, are pieces of one pool measured separately, so those are summed: a
    site carrying four glycans is not less occupied than one carrying a single
    glycan of the same total abundance.
    """
    if rows is None or rows.empty:
        return {}

    out = {}
    for glyco_col, source_col in channel_map.items():
        if source_col not in rows.columns:
            continue
        values = pd.to_numeric(rows[source_col], errors="coerce").dropna()
        values = values[values > 0]
        if values.empty:
            continue
        out[glyco_col] = float(values.median() if how == "median" else values.sum())
    return out


def render_site_abundance_boxplots(glyco_sub, prot_sub, g_int_cols, p_int_cols,
                                   gene_label, peptide_col, site_col):
    """
    Protein, unglycosylated peptide and glycopeptide side by side, for one site.

    The three are measured on different scales and in different runs, so their
    heights are not comparable to each other as raw numbers. What is comparable
    is how each one moves between the groups, which is the question the plot is
    for: a glycopeptide that rises with its protein is a protein change, and one
    that rises while its protein and its unglycosylated form sit still is a
    glycosylation change.
    """
    if glyco_sub is None or glyco_sub.empty or not g_int_cols:
        st.info("No glycopeptide rows with quantitation for this gene.")
        return

    sites = [s for s in glyco_sub.get(site_col, pd.Series(dtype=object)).dropna().unique()]
    if not sites:
        st.info(f"No site column ('{site_col}') on the glyco rows, so sites cannot be separated.")
        return

    chosen_site = sites[0] if len(sites) == 1 else st.selectbox(
        "Glycosylation site", sites, key=f"gpi_site_box_{gene_label}",
        format_func=format_site_label,
        help="Each site is drawn on its own. The parent protein is the same for "
             "every site of this protein and is repeated as the reference.",
    )
    scale_choice = st.radio(
        "Scale", ["0 to 100% of the highest value in each track", "Original abundance"],
        key=f"gpi_site_box_scale_{gene_label}", horizontal=True,
        help="The three tracks differ by orders of magnitude, so on one raw axis the "
             "glycopeptides are usually a flat line. Scaling each track to its own "
             "maximum makes the group difference visible in all three. It also means "
             "heights cannot be compared between tracks.",
    )
    as_percent = scale_choice.startswith("0 to 100")

    site_rows = glyco_sub[glyco_sub[site_col] == chosen_site]
    prot_pairs, _, _ = occupancy.match_channels(glyco_sub, prot_sub, g_int_cols, p_int_cols)

    # -----------------------------------------------------------------
    # Which glycan
    #
    # A site usually carries several glycoforms, and this track used to be
    # the sum of all of them under the name "Glycopeptides at site". That
    # hides the thing most worth seeing: whether one glycoform is driving
    # the change while the others sit still. The glycans present are listed
    # and one can be singled out, and whatever is drawn says so by name.
    # -----------------------------------------------------------------
    glycan_col = detect_glycan_col(site_rows)
    glycan_choice = GLYCAN_ALL_LABEL
    if glycan_col and not site_rows.empty:
        present = [g for g in site_rows[glycan_col].dropna().astype(str).unique()]
        present = sorted(dict.fromkeys(present))
        if len(present) > 1:
            glycan_choice = st.selectbox(
                "Glycan",
                [GLYCAN_ALL_LABEL] + present,
                key=f"gpi_site_box_glycan_{gene_label}_{chosen_site}",
                format_func=lambda v: (f"{v} ({len(present)} glycoforms)"
                                       if v == GLYCAN_ALL_LABEL
                                       else format_glycan_label(v)),
                help="A site can carry several glycans. Summed, they answer whether "
                     "the site as a whole changed; one at a time, they answer which "
                     "glycoform changed.",
            )
        elif present:
            glycan_choice = present[0]

    if glycan_col and glycan_choice != GLYCAN_ALL_LABEL:
        glyco_track_rows = site_rows[site_rows[glycan_col].astype(str) == glycan_choice]
        glyco_track_name = f"Glycopeptide \u00b7 {format_glycan_label(glycan_choice, keep_code=False)}"
    else:
        glyco_track_rows = site_rows
        n_forms = (site_rows[glycan_col].nunique(dropna=True) if glycan_col else 0)
        glyco_track_name = (f"Glycopeptides at site (sum of {n_forms} glycoforms)"
                            if n_forms > 1 else "Glycopeptides at site")

    tracks = {}
    tracks["Parent protein"] = _site_track_values(prot_sub, prot_sub, prot_pairs, how="median")
    tracks[glyco_track_name] = _site_track_values(
        glyco_track_rows, glyco_track_rows, {c: c for c in g_int_cols}, how="sum")

    aggregated, pep_pairs, peptide_problem = prepare_peptide_aggregate(
        glyco_sub, g_int_cols, peptide_col)
    naked_note = None
    if aggregated is None or not pep_pairs:
        naked_note = (
            "Upload the peptide-level proteome export under **Upload Data** at the top "
            "to add the unglycosylated form of this peptide to the plot."
            if peptide_problem == "no file" else peptide_problem
        )
    else:
        backbones = [occupancy.strip_peptide_sequence(v)
                     for v in site_rows.get(peptide_col, pd.Series(dtype=object))]
        wanted, rule_used = [], None
        for backbone in dict.fromkeys(b for b in backbones if b):
            for candidate, rule in occupancy.sequence_variants(backbone):
                hit = aggregated[aggregated["_sequence"] == candidate]
                if not hit.empty:
                    wanted.append(hit)
                    rule_used = rule_used or rule
                    break
        if wanted:
            found = pd.concat(wanted)
            tracks["Unglycosylated peptide"] = _site_track_values(
                found, found, pep_pairs, how="sum")
            if rule_used and rule_used != "sequence":
                naked_note = (f"The unglycosylated form was matched as '{rule_used}', not on "
                              "the sequence itself, so read it as the released peptide "
                              "rather than an unoccupied site.")
        else:
            # Say what was searched for. "Not found" on its own cannot be told
            # apart from a matching fault, and the difference decides whether
            # to look at the data or at the app.
            tried = []
            for backbone in dict.fromkeys(b for b in backbones if b):
                for candidate, rule in occupancy.sequence_variants(backbone):
                    tried.append(f"`{candidate}` ({rule})")
            naked_note = (
                "No unglycosylated form of this backbone was found in the peptide "
                f"file, which is common at an occupied site. Searched "
                f"{len(aggregated):,} peptides for: " + ", ".join(tried[:6])
                + (" and others." if len(tried) > 6 else ".")
            )

    tracks = {k: v for k, v in tracks.items() if v}
    if not tracks:
        st.info("No usable abundances for this site.")
        return

    # ---------------------------------------------------------------------
    # Control and test, asked for here
    #
    # This plot used to read the two groups out of the normalization step and
    # silently drop to a single "All samples" box per track when that step had
    # not been opened. So the same plot showed Control and Test boxes or did
    # not, depending on where you had been earlier, with nothing on screen to
    # say why. The groups are asked for here, pre-filled from the
    # normalization step when it has them.
    # ---------------------------------------------------------------------
    # The groups come from the one place they are set, at the top of the app.
    defined = gpi_groups(g_int_cols)
    control = [c for c in defined["first"] if c in g_int_cols]
    test = [c for c in defined["second"] if c in g_int_cols]
    labels = defined["labels"]

    if control and test:
        groups = [(labels[0], control), (labels[1], test)]
        st.caption(
            f"{labels[0]}: {len(control)} channels \u00b7 {labels[1]}: {len(test)} channels. "
            "Change them under **Groups & plot colours** at the top."
        )
    else:
        groups = [("All samples", list(g_int_cols))]
        st.caption(
            "Set both groups under **Groups & plot colours** at the top to split "
            "the boxes."
        )

    plot_help(
        what_it_shows=(
            "One glycosylation site, with up to three measurements of it side by "
            "side across the same samples: the protein it sits on, the same "
            "peptide without a glycan, and the glycopeptide carrying it."
        ),
        how_it_is_made=[
            "**Parent protein** is the median across that protein's rows in the "
            "total protein file, taken channel by channel.",
            "**Glycopeptide** is the sum of the glycopeptide rows at this site, "
            "channel by channel. If one glycan is chosen above, only that "
            "glycoform's rows are summed.",
            "**Unglycosylated peptide** is the sum of the rows in the peptide "
            "file whose sequence matches this peptide's backbone. It only "
            "appears when a peptide-level file has been uploaded and a match "
            "was found.",
            "Channels are paired between the glyco and protein files by their "
            "reporter mass, not by column order, so the files do not have to be "
            "in the same order.",
        ],
        formula=(
            "parent protein   = median(protein rows of this gene)      per channel\n"
            "glycopeptide     = sum(glyco rows at this site)           per channel\n"
            "unglycosylated   = sum(peptide rows matching backbone)    per channel\n"
            "\n"
            "on the 0-100 scale:\n"
            "    shown = 100 * value / max(value over the samples in that track)"
        ),
        read_it_as=(
            "Compare how each track moves between the groups, not how tall the "
            "tracks are. A glycopeptide that rises with its protein is a protein "
            "change. One that rises while the protein and the unglycosylated form "
            "sit still is a glycosylation change."
        ),
        caveat=(
            "The three tracks are measured in different runs and on different "
            "scales, so their heights are not comparable to each other. On the "
            "0-100 scale each track is scaled to its own maximum, which makes "
            "that explicit."
        ),
    )

    order = [t for t in ("Parent protein", "Unglycosylated peptide", glyco_track_name)
             if t in tracks]
    fig = build_site_boxplot_figure(tracks, order, groups, as_percent,
                                    f"{gene_label} — site {chosen_site}")
    if fig is None:
        st.info("No samples fall in the chosen groups for this site.")
        return

    show_figure(fig)
    add_plot_download_buttons(fig, f"{gene_label}_{chosen_site}_track_boxplots")

    if naked_note:
        st.caption(naked_note)
    st.caption(
        "Each point is one sample. "
        + ("Each track is scaled to its own highest value, so heights cannot be "
           "compared between tracks; only the movement between groups can."
           if as_percent else
           "Raw abundances, so the tracks sit at different heights by scale alone.")
    )

    tidy = pd.DataFrame([
        {"Track": track, "Sample": channel, "Group": group_name,
         "Value": tracks[track][channel]}
        for track in order
        for group_name, channels in groups
        for channel in channels if channel in tracks[track]
    ])
    add_dataframe_download_buttons(tidy, f"{gene_label}_{chosen_site}_track_values",
                                   key_suffix=f"tracks_{gene_label}_{chosen_site}")


def build_site_boxplot_figure(tracks, order, groups, as_percent, title):
    """
    Draw the tracks. Kept free of Streamlit so the figure can be checked on its own.

    Colour carries the group being compared, because that comparison is the whole
    point of the plot. The track is already named on the axis below it, so
    colouring by track would spend the only strong visual channel on something
    the reader can already see.

    Returns None where no track has a sample in any group, which the caller
    reports rather than showing an empty pair of axes.
    """
    group_span = 0.8
    track_span = len(groups) * group_span + 1.1

    positions, data, colors, ticks, tick_labels = [], [], [], [], []
    for track_index, track in enumerate(order):
        values_by_channel = tracks[track]
        scale = max(values_by_channel.values()) if as_percent and values_by_channel else None
        base = track_index * track_span
        for group_index, (group_name, channels) in enumerate(groups):
            series = [values_by_channel[c] for c in channels if c in values_by_channel]
            if as_percent and scale:
                series = [v / scale * 100.0 for v in series]
            if not series:
                continue
            positions.append(base + group_index * group_span)
            data.append(series)
            colors.append(_group_colors()[group_index % 2])
        ticks.append(base + (len(groups) - 1) * group_span / 2)
        tick_labels.append(track)

    if not data:
        return None

    fig, ax = plt.subplots(figsize=(max(6.0, 2.6 * len(order) + 1.4), 4.3))

    drawn = ax.boxplot(data, positions=positions, widths=group_span * 0.72,
                       patch_artist=True, showfliers=False,
                       medianprops=dict(color="#222222", linewidth=1.3))
    for patch, color in zip(drawn["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("#555555")
        patch.set_linewidth(0.8)

    rng = np.random.default_rng(0)
    for position, series in zip(positions, data):
        ax.plot(position + rng.normal(0, 0.045, len(series)), series, "o",
                color="#333333", markersize=3.2, alpha=0.6, linestyle="none", zorder=3)

    if len(groups) > 1:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=_group_colors()[i % 2],
                                 edgecolor="#555555", label=name)
                           for i, (name, _) in enumerate(groups)],
                  frameon=False, fontsize=figure_style.LEGEND, loc="upper left",
                  bbox_to_anchor=(1.01, 1.0))

    # Wrapped, not tilted. A track called "Glycopeptides at site (sum of 14
    # glycoforms)" next to "Unglycosylated peptide" ran straight into it, and
    # tilting them would break the flat x labels every other box plot here has.
    import textwrap

    width = max(14, int(46 / max(1, len(tick_labels))))
    wrapped = ["\n".join(textwrap.wrap(str(t), width=width, break_long_words=False))
               for t in tick_labels]

    ax.set_xticks(ticks)
    ax.set_xticklabels(wrapped, fontsize=figure_style.AXIS_LABEL,
                       fontweight=figure_style.LABEL_WEIGHT)
    ax.set_xlim(-group_span, (len(order) - 1) * track_span + len(groups) * group_span)
    ax.set_ylabel("Relative abundance (%)" if as_percent else "Abundance")
    if as_percent:
        ax.set_ylim(0, 115)
    ax.set_title(title, fontsize=figure_style.PANEL_TITLE)
    # Axis lines only, as the glyco box plots have them. The faint horizontal
    # rules that used to be drawn here are gone with the rest of the grid.
    figure_style.clean_spines(ax)
    figure_style.style_axes(ax)
    plt.tight_layout()
    return fig


def render_normalized_statistics(glyco_df, prot_df, g_int_cols, p_int_cols,
                                 g_peptide_col=None, g_protein_col=None):
    """
    Wrapper that keeps a fault in this panel from taking the page down with it.

    Everything above this panel is already on screen by the time it runs, and
    losing all of it to a generic "something went wrong" hides both the earlier
    results and which panel actually failed. The fault is reported here, in
    place, with the detail needed to act on it.
    """
    st.markdown("### Abundance-Level Normalization")
    st.caption(
        "Every glycopeptide divided by a denominator measured in the same samples, then "
        "compared between the groups. To see one site drawn out instead — the protein, "
        "the unglycosylated peptide and the glycopeptides side by side — use **Abundance "
        "by Site** in step 2."
    )
    try:
        _render_normalized_statistics(glyco_df, prot_df, g_int_cols, p_int_cols,
                                      g_peptide_col=g_peptide_col,
                                      g_protein_col=g_protein_col)
    except Exception as exc:
        st.error(f"This panel could not run: {type(exc).__name__}: {exc}")
        if isinstance(exc, TypeError) and "unexpected keyword" in str(exc):
            st.info(
                "That error means occupancy.py is older than this app file. Copy the "
                "current occupancy.py into the same folder as app_launcher_GPI.py and "
                "reload."
            )
        with st.expander("Details"):
            st.code(traceback.format_exc(), language=None)
        st.caption("Everything above this panel is unaffected.")


def _render_normalized_statistics(glyco_df, prot_df, g_int_cols, p_int_cols,
                                  g_peptide_col=None, g_protein_col=None):
    """
    Glycopeptide fold changes with a denominator measured in the same samples.

    Two denominators are offered. The parent protein answers whether a change is
    just the protein becoming more abundant. The unglycosylated form of the same
    peptide answers whether occupancy at that site changed, and is the better of
    the two where it exists, because it shares digestion and ionisation with the
    glycosylated form and is specific to one site. It needs a peptide-level
    export, so it appears only once one is uploaded.
    """
    # The backbone sequence is what the naked-peptide denominator matches on, so a
    # file naming it anything other than "Peptide" has to be detected, not assumed.
    g_peptide_col = g_peptide_col or detect_feature_col(glyco_df, PEPTIDE_COL_CANDIDATES)
    g_protein_col = g_protein_col or detect_feature_col(glyco_df, PROTEIN_COL_CANDIDATES)

    # Sample columns are renamed to whatever the sample sheet called the samples,
    # so their names cannot be relied on to say which sample, or even that they
    # hold quantitation. Whatever was detected is therefore shown and left
    # editable rather than used silently: a wrong column here would be divided
    # into every row and the result would still look like a result.
    g_int_cols, g_how = _confirm_sample_columns(
        glyco_df, g_int_cols, "glyco results", "gpi_norm_gcols")
    p_int_cols, p_how = _confirm_sample_columns(
        prot_df, p_int_cols, "total protein results", "gpi_norm_pcols")

    if len(g_int_cols) < 4 or len(p_int_cols) < 4:
        st.info("Pick at least four sample columns in each file to go on.")
        return

    pairs, only_glyco, only_prot = occupancy.match_channels(
        glyco_df, prot_df, g_int_cols, p_int_cols
    )

    if not pairs:
        # Neither the reporter channel nor the column name lined the two files up.
        # Order is the only thing left, and only the person running this knows
        # whether it holds, so it is asked for rather than assumed.
        st.warning(
            "No sample could be matched between the two files. Neither file carries "
            "reporter channel numbers in its column names, and the names themselves "
            "differ, so there is nothing to match on."
        )
        if len(g_int_cols) == len(p_int_cols):
            if st.checkbox(
                f"Both files list the same {len(g_int_cols)} samples in the same order",
                key="gpi_norm_positional",
                help="Pair the columns by position. Correct when both files came out of "
                     "one pipeline. Wrong, with no warning, if a channel was dropped from "
                     "one of them or the columns were reordered. Check the pairing below.",
            ):
                pairs, only_glyco, only_prot = occupancy.match_channels(
                    glyco_df, prot_df, g_int_cols, p_int_cols, allow_positional=True
                )
                st.dataframe(
                    pd.DataFrame({"glyco file": list(pairs.keys()),
                                  "total protein file": list(pairs.values())}),
                    width="stretch", hide_index=True,
                )
                st.caption("Check every row of this pairing before trusting the result below.")
        else:
            st.caption(
                f"The files hold a different number of sample columns "
                f"({len(g_int_cols)} and {len(p_int_cols)}), so they cannot be paired by "
                "order either. Rename the sample columns to match in both files, or keep "
                "the reporter channel in the names."
            )
        if not pairs:
            return

    if len(pairs) < 4:
        st.info(
            f"Found {len(pairs)} channel(s) present in both files. This needs the same "
            "samples in each, with at least two per group. "
            + (f"Only in the glyco file: {', '.join(only_glyco)}. " if only_glyco else "")
            + (f"Only in the protein file: {', '.join(only_prot)}." if only_prot else "")
        )
        return

    with st.container(border=True):
        st.caption(
            f"{len(pairs)} channels matched between the two files."
            + (f"  Unmatched and therefore unused: {', '.join(only_glyco + only_prot)}."
               if (only_glyco or only_prot) else "")
        )

        glyco_channels = list(pairs.keys())

        # The same groups the rest of the app uses. This step used to ask for
        # them again here, so the two could disagree without anything saying so.
        defined = gpi_groups(glyco_channels)
        control = [c for c in defined["first"] if c in glyco_channels]
        test = [c for c in defined["second"] if c in glyco_channels]
        norm_labels = defined["labels"]

        if len(control) < 2 or len(test) < 2:
            st.info(
                "This needs at least two channels in each group. Set them under "
                "**Groups & plot colours** at the top of the app."
            )
            return
        st.caption(
            f"{norm_labels[0]}: {', '.join(control)}  \u00b7  "
            f"{norm_labels[1]}: {', '.join(test)}"
        )

        # The file itself is asked for once, at the top with the other two.
        peptides_aggregated, pep_pairs, peptide_problem = prepare_peptide_aggregate(
            glyco_df, g_int_cols, g_peptide_col)

        choices = ["Parent protein"]
        if peptides_aggregated is not None:
            choices.append("Unglycosylated form of the same peptide")
            st.caption(
                f"Peptide file: {len(peptides_aggregated):,} sequences, "
                f"{len(pep_pairs)} channels matched. Site occupancy is available below."
            )
        elif peptide_problem == "no file":
            st.caption(
                "Only parent-protein normalization is available. To add site occupancy, "
                "upload the peptide-level proteome export under **Upload Data** at the top."
            )
        else:
            st.warning(peptide_problem + " Parent-protein normalization still works.")

        denominator_choice = st.radio(
            "Denominator", choices, horizontal=True, key="gpi_norm_denominator",
            help="Parent protein: is the protein simply more abundant? Same peptide "
                 "unglycosylated: did occupancy at this site change?",
        )

        if denominator_choice == "Parent protein":
            denominator = occupancy.build_protein_denominator(glyco_df, prot_df, pairs)
            extra_cols = ["denominator_match", "protein_rows_matched"]
        else:
            pep_pairs, _, _ = occupancy.match_channels(
                glyco_df, peptides_aggregated, g_int_cols,
                [c for c in peptides_aggregated.columns if c in detect_intensity_cols(peptides_aggregated)],
            )
            denominator = occupancy.build_peptide_denominator(
                glyco_df, peptides_aggregated, pep_pairs or pairs,
                peptide_col=g_peptide_col or "Peptide",
            )
            extra_cols = ["denominator_match", "backbone", "forms_summed", "sequons_in_peptide"]

            # Nothing matched is a result, not a failure, and the two files have
            # to be put side by side to see why: usually the backbone column
            # carries the glycan or the site alongside the sequence, or the
            # unglycosylated form simply was not detected in the proteome run.
            matched_rows = int((denominator["denominator_match"] != "none").sum())
            if matched_rows == 0:
                st.warning(
                    "No glycopeptide backbone matched any sequence in the peptide file, "
                    "so site occupancy cannot be calculated. Parent-protein "
                    "normalization is unaffected."
                )
                backbones = [b for b in denominator["backbone"].tolist() if b]
                available = set(peptides_aggregated["_sequence"])

                # Which way of writing the peptide, if any, would have matched.
                # A single character can differ between the two files, and saying
                # which one beats leaving the reader to guess from two columns.
                counts = {}
                for backbone in backbones:
                    for candidate, rule in occupancy.sequence_variants(backbone):
                        if candidate in available:
                            counts[rule] = counts.get(rule, 0) + 1
                            break
                # A peptide one residue longer or shorter than a backbone, which is
                # what a missed cleavage or a trailing character in one file looks
                # like. Compared both ways round, since either file can be the
                # longer one.
                trimmed = {b[:-1] for b in backbones if len(b) > 4}
                whole = set(backbones)
                partial = sum(1 for s in available
                              if (len(s) > 4 and s[:-1] in whole) or s in trimmed)

                st.markdown("**What matched under each way of writing the peptide**")
                st.dataframe(
                    pd.DataFrame([
                        {"Written as": "the sequence itself",
                         "Backbones matched": counts.get("sequence", 0),
                         "Means": "the unglycosylated peptide, as a proteome run reports it"},
                        {"Written as": "J in place of the glycosylated N",
                         "Backbones matched": counts.get("marked", 0),
                         "Means": "a site marker from the search software"},
                        {"Written as": "D in place of a sequon N",
                         "Backbones matched": counts.get("deamidated", 0),
                         "Means": "glycans released with PNGase F, which deamidates the site"},
                        {"Written as": "nearly, off by the last residue",
                         "Backbones matched": partial,
                         "Means": "a different digestion or a trailing character in one file"},
                    ]),
                    width="stretch", hide_index=True,
                )

                st.dataframe(
                    pd.DataFrame({
                        f"read from '{g_peptide_col}' in the glyco file":
                            backbones[:5] + [""] * max(0, 5 - len(backbones[:5])),
                        "found in the peptide file":
                            list(peptides_aggregated["_sequence"].head(5))
                            + [""] * max(0, 5 - len(available)),
                    }),
                    width="stretch", hide_index=True,
                )
                st.caption(
                    "All zero with two plain-looking sequence columns means the "
                    "unglycosylated forms were not identified in this proteome run, "
                    "which is common: the glycosylated population carries most of the "
                    "signal. If the left column holds more than a sequence, pick the "
                    "column with the plain backbone above."
                )
                return

        ratios = occupancy.normalize_to_denominator(glyco_df, denominator, glyco_channels)
        stats_df = occupancy.compare_groups(ratios, control, test)

        # Detected names first, so a table exported as "Peptide_N" / "Protein" still
        # comes back with its sequence and accession beside the statistics instead of
        # rows that cannot be told apart.
        wanted = ["Feature_ID", g_peptide_col, "Glycan", "Genes", g_protein_col,
                  "Proteins", "Protein", "ProSites", "GlycanClass"]
        id_cols = list(dict.fromkeys(
            c for c in wanted if c and c in glyco_df.columns
        ))
        # The file's own fold change and significance, carried through under an
        # "unnormalized_" prefix so the two answers sit side by side in one sheet.
        # Names vary by pipeline: a table can call its test "ttest" and its
        # significance "neglog10p", and leaving those out left nothing to compare
        # the normalized result against.
        carried = [c for c in [
            "log2FC", "p-value", "q-value", "pvalue", "qvalue", "p_value", "q_value",
            "ttest", "t-test", "t_test", "neglog10p", "negLog10P", "FDR", "adj.P.Val",
        ] if c in glyco_df.columns]
        carried += [c for c in glyco_df.columns
                    if str(c).upper().startswith("FC ") and c not in carried]

        out = pd.concat(
            [
                _take_columns(glyco_df, id_cols),
                _take_columns(glyco_df, carried).add_prefix("unnormalized_"),
                stats_df.reset_index(drop=True),
                _take_columns(denominator, [c for c in extra_cols if c in denominator.columns]),
            ],
            axis=1,
        )
        # A heading repeated in the uploaded file would otherwise be repeated here,
        # and a table with two columns of one name cannot be drawn or written out.
        out = out.loc[:, ~out.columns.duplicated()]

        # Hand the result to the report. Without this the panel's whole output
        # existed only on screen: it reached neither the PDF nor the bundle.
        st.session_state["report_normalized_stats_table"] = out.copy()

        usable = out["normalized_log2FC"].notna()
        tested = out["p-value"].notna()
        matched = (out["denominator_match"] != "none") if "denominator_match" in out else usable

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Glycopeptides", f"{len(out):,}")
        m2.metric("With a denominator", f"{int(matched.sum()):,}")
        m3.metric("Fold change obtained", f"{int(usable.sum()):,}")
        m4.metric("Testable", f"{int(tested.sum()):,}")

        if int(matched.sum()) < len(out):
            st.caption(
                f"{len(out) - int(matched.sum()):,} glycopeptides had no denominator and carry no "
                "normalized value. For the unglycosylated denominator this is expected: the bare "
                "form of a sequon peptide often goes undetected."
            )

        shown = out[usable].sort_values("p-value", na_position="last")
        st.dataframe(shown, width="stretch", hide_index=True)
        add_dataframe_download_buttons(
            out, "gpi_normalized_statistics", key_suffix="gpi_norm_stats"
        )

        help_popover(
            "The fold change here is the glycopeptide's log2 fold change minus the "
            "denominator's, which is what dividing the two ratios gives, to the last decimal. "
            "What the per-sample division buys is a smaller error bar: a channel that ran light "
            "moves a glycopeptide and its denominator together, and dividing inside the sample "
            "cancels that, which averaging first cannot. This only holds when the two files "
            "describe the same samples.\n\n"
            "The ratio itself has no meaningful unit. A glyco-enriched fraction and a total "
            "fraction sit on different scales by an unknown factor, so this is not an occupancy "
            "percentage. The factor is the same in both groups and cancels, which is why the "
            "change between groups can be read and the value cannot.\n\n"
            "A peptide carrying two or more sequons cannot be site-specific: its unglycosylated "
            "form does not say which site changed. The sequons_in_peptide column flags those."
        )


def render_gpi_navigation():
    """Four workflow buttons. Callbacks (not 'if st.button') so no click is lost."""
    def _toggle(state_key):
        was_open = bool(ss.get(state_key))
        _reset_module_flags()
        ss[state_key] = not was_open

    # One column per panel, counted rather than fixed at four, so adding a step
    # does not silently drop its button off the end of the row.
    cols = st.columns(len(GPI_PANELS))
    for col, (state_key, label, help_text, caption) in zip(cols, GPI_PANELS):
        col.button(("▾ " if ss.get(state_key) else "▸ ") + label, use_container_width=True,
                   key=f"gpi_nav_{state_key}", help=help_text, on_click=_toggle, args=(state_key,))
        col.caption(caption)


# Computed here, after every helper it covers has been defined. Any edit to one
# of them changes this string, which changes build_summary_tables' cache key.
SUMMARY_LOGIC_FINGERPRINT = _logic_fingerprint(
    _clean_site_value,
    add_glycosite_key,
    standardize_gene,
    summarize_gene_level_glyco,
    build_summary_tables,
)


def main():
    with st.sidebar:
        st.markdown("### Glyco-Proteome Integrator")
        st.divider()

        st.markdown("### Upload Data")
        st.caption(
            "Upload the **differential results** of the same comparison (same groups, same direction) "
            "from a glyco app and a proteome app."
        )
        if "_is_hosted_mode" in globals() and _is_hosted_mode():
            st.caption("Exports use browser Download buttons, so files save to your computer, not the server.")
        st.session_state["show_plot_export_buttons"] = False
        glyco_file = st.file_uploader(
            "1) Glycopeptide results", type=["csv", "tsv", "txt", "xlsx"], key="glyco_up",
            help="GlycoExplorer → Statistical Analysis Suite → Download Full Dataset (Unfiltered). "
                 "Needs gene, log2FC and p- or q-value columns; peptide, glycan and site columns are used when present.",
        )
        prot_file = st.file_uploader(
            "2) Total protein results", type=["csv", "tsv", "txt", "xlsx"], key="prot_up",
            help="Total Proteome (TMT or Label-Free) → Statistical Analysis Suite → Download Full Dataset (Unfiltered).",
        )
        peptide_file = st.file_uploader(
            "3) Peptide-level proteome export — optional, for site occupancy",
            type=["csv", "tsv", "txt", "xlsx"], key="gpi_peptide_up",
            help="Proteome Discoverer PeptideGroups export from the same project. Used to find "
                 "the unglycosylated form of each glycopeptide backbone, which gives site "
                 "occupancy and adds that track to the per-site box plots. Everything else "
                 "works without it.",
        )

        # Example data, loaded in place rather than downloaded and re-uploaded.
        # The file names live in example_data.py; that is the one file to edit.
        with st.expander("Example data", expanded=False):
            example_data.render_loader("GPI")

        glyco_file = glyco_file or example_data.loaded(ss, "GPI", "glyco")
        prot_file = prot_file or example_data.loaded(ss, "GPI", "protein")
        peptide_file = peptide_file or example_data.loaded(ss, "GPI", "peptide")

        # Read once, here, and keep the table. Streamlit discards an uploader's
        # state on any rerun that does not draw that uploader, so a file asked
        # for inside a collapsible step disappeared whenever the user opened a
        # different step and came back. Asking at the start, beside the other two
        # files, is both the fix and the more obvious place to ask.
        if peptide_file is not None:
            signature = (peptide_file.name, peptide_file.size)
            if ss.get("gpi_peptide_sig") != signature:
                try:
                    ss["gpi_peptide_raw"] = read_table(peptide_file)
                    ss["gpi_peptide_sig"] = signature
                    ss.pop("gpi_peptide_cache", None)
                except Exception as exc:
                    ss["gpi_peptide_raw"] = None
                    ss["gpi_peptide_sig"] = signature
                    st.warning(f"Could not read that peptide file: {exc}")
            held = ss.get("gpi_peptide_raw")
            if held is not None:
                st.caption(f"Peptide file held: {len(held):,} rows. "
                           "Used in step 2's per-site plots and step 3's site occupancy.")
        elif ss.get("gpi_peptide_sig") is not None:
            # The user cleared the uploader, so drop what was read from it rather
            # than leaving step 3 offering occupancy from a file that is gone.
            for stale in ("gpi_peptide_raw", "gpi_peptide_sig", "gpi_peptide_cache"):
                ss.pop(stale, None)

        current_sig = None
        if glyco_file and prot_file:
            current_sig = (glyco_file.name, glyco_file.size, prot_file.name, prot_file.size)

        st.divider()
        st.markdown("### Significance Thresholds")
        metric_choice = st.radio(
            "Significance metric", ["Nominal p-value", "FDR (q-value)"], index=0,
            help="The p-value is the default, so nothing is hidden before you have "
                 "looked at it. Switch to the q-value before you report a result: a "
                 "glyco table of ten thousand rows throws up five hundred at p <= 0.05 "
                 "by chance alone. If a table has no q-value column its p-value is "
                 "used, and the column check above says so.",
        )
        use_q = metric_choice.startswith("FDR")

        glyco_alpha = st.number_input(
            "Glyco cutoff",
            min_value=1e-6,
            max_value=1.0,
            value=0.05,
            step=0.001,
            format="%.4f",
            help="A glycopeptide passes the glyco side only when its p/q value is at or below this cutoff."
        )
        prot_alpha = st.number_input(
            "Protein cutoff",
            min_value=1e-6,
            max_value=1.0,
            value=0.05,
            step=0.001,
            format="%.4f",
            help="A protein passes the total-protein side only when its p/q value is at or below this cutoff."
        )
        glyco_lfc_thr = st.slider("Glyco |log2FC| threshold", 0.0, 5.0, 1.0, 0.1)
        prot_lfc_thr = st.slider("Protein |log2FC| threshold", 0.0, 5.0, 0.5, 0.1)
        delta_thr = st.slider(
            "Glyco − protein |log2FC| difference", 0.1, 3.0, 0.5, 0.1,
            help="How much larger (or smaller) the glyco change must be than the protein change to count as a change "
                 "beyond protein abundance. Below this, the glyco change is treated as explained by the protein.",
        )

        with st.expander("Glyco support filters", expanded=False):
            min_sig_peptides = st.slider(
                "Minimum significant glycopeptides per gene",
                1,
                10,
                2,
                1,
                help="Increase this to require stronger glycopeptide-level support before a gene is called glyco-specific or concordant/discordant."
            )
            min_glyco_consistency = st.slider(
                "Minimum glyco directional consistency",
                0.50,
                1.00,
                0.67,
                0.01,
                help="Fraction of glycopeptides for a gene that must move in the same direction. Example: 0.67 means at least two-thirds agree."
            )
            min_intensity_ratio = st.number_input(
                "Minimum channel intensity for ratio plots",
                min_value=0.0,
                value=1.0,
                step=1.0,
                help="Only affects glyco/protein channel-level ratio visualizations. It does not change differential calls."
            )
            median_center_ratio = st.checkbox(
                "Median-center intensity columns before ratio plots",
                value=True,
                help="Recommended when input intensities are not already normalized for loading. This affects only ratio visualizations, not differential calls."
            )

        script_dir = Path(__file__).resolve().parent
        default_dir = script_dir / "assets" / "glycan_images"
        with st.expander("Advanced: glycan image folder", expanded=False):
            user_input = st.text_input(
                "Glycan image folder (optional)", value=str(default_dir) if default_dir.exists() else "",
                help="Folder with glycan cartoons used in tables. Leave as is to use the built-in images.",
            )
        glycan_image_dir = Path(user_input).expanduser().resolve() if user_input else default_dir
        if user_input and not glycan_image_dir.is_dir():
            st.warning("Image folder not found. Glycan structure images will not be rendered.")

        st.divider()
        if st.button("Reset session", key="main_reset_btn", help="Clear uploads, cache, plots, and compiled reports."):
            st.cache_data.clear()
            # Keep the workbench's own keys (prefix _wb_); clear everything of this app.
            for _k in list(st.session_state.keys()):
                if not str(_k).startswith("_wb_"):
                    del st.session_state[_k]
            st.rerun()

    glyco_df = read_table(glyco_file)
    prot_df = read_table(prot_file)

    if glyco_df.empty or prot_df.empty:
        render_professional_gpi_start_panel(upload_disabled=True)
        st.markdown("<br>", unsafe_allow_html=True)
        faq_section()
        return

    # ------------------------------------------------------------------
    # Input columns: auto-detected, and the user can correct them.
    # ------------------------------------------------------------------
    g_det = {
        "gene": detect_gene_col(glyco_df), "lfc": detect_log2fc_col(glyco_df),
        "p": detect_p_col(glyco_df), "q": detect_q_col(glyco_df),
    }
    p_det = {
        "gene": detect_gene_col(prot_df), "lfc": detect_log2fc_col(prot_df),
        "p": detect_p_col(prot_df), "q": detect_q_col(prot_df),
    }
    g_lfc_candidates = _log2fc_candidates(glyco_df)
    p_lfc_candidates = _log2fc_candidates(prot_df)
    needs_check = (
        any(v is None for v in [g_det["gene"], g_det["lfc"], p_det["gene"], p_det["lfc"]])
        or len(g_lfc_candidates) > 1 or len(p_lfc_candidates) > 1
        or (g_det["p"] is None and g_det["q"] is None) or (p_det["p"] is None and p_det["q"] is None)
    )

    with st.expander(
        "Input columns — auto-detected, change if wrong" + (" (please check)" if needs_check else ""),
        expanded=needs_check,
    ):
        if len(g_lfc_candidates) > 1 or len(p_lfc_candidates) > 1:
            st.warning(
                "A table has more than one log2FC column (for example a three-group limma result with one log2FC per pair). "
                "Pick the **same comparison, in the same direction**, in both tables. The matching q-value column is used automatically."
            )
        cg, cp = st.columns(2, gap="large")
        with cg:
            st.markdown("**Glycopeptide results**")
            g_gene_col = _column_picker("Gene column", glyco_df, g_det["gene"], "gpi_col_g_gene")
            g_lfc_col = _column_picker("log2FC column", glyco_df, g_det["lfc"], "gpi_col_g_lfc", g_lfc_candidates)
            g_p_col, g_q_col = _metric_cols_for(glyco_df, g_lfc_col, g_det["p"], g_det["q"])
        with cp:
            st.markdown("**Total protein results**")
            p_gene_col = _column_picker("Gene column", prot_df, p_det["gene"], "gpi_col_p_gene")
            p_lfc_col = _column_picker("log2FC column", prot_df, p_det["lfc"], "gpi_col_p_lfc", p_lfc_candidates)
            p_p_col, p_q_col = _metric_cols_for(prot_df, p_lfc_col, p_det["p"], p_det["q"])

        g_int_cols = detect_intensity_cols(glyco_df)
        p_int_cols = detect_intensity_cols(prot_df)
        g_peptide_col = detect_feature_col(glyco_df, PEPTIDE_COL_CANDIDATES)
        g_site_col = detect_glycosite_col(glyco_df)
        p_protein_col = detect_feature_col(prot_df, ["Accession", "Protein", "Protein Accessions", "Master Protein Accessions"])

        g_metric_col = g_q_col if (use_q and g_q_col) else (g_p_col if g_p_col else g_q_col)
        p_metric_col = p_q_col if (use_q and p_q_col) else (p_p_col if p_p_col else p_q_col)

        with cg:
            st.caption(
                f"Significance column used: **{g_metric_col or 'none found'}** · glycosite: {g_site_col or 'not found (peptide used)'} · "
                f"peptide: {g_peptide_col or 'not found'} · glycan: {detect_glycan_col(glyco_df) or 'not found'} · "
                f"intensity columns: {len(g_int_cols)}"
            )
        with cp:
            st.caption(
                f"Significance column used: **{p_metric_col or 'none found'}** · protein: {p_protein_col or 'not found'} · "
                f"intensity columns: {len(p_int_cols)}"
            )
        if use_q and ((g_q_col is None) or (p_q_col is None)):
            st.info("FDR was selected, but one table has no q-value column for this comparison, so its p-value is used.")

    # Groups and colours, asked once for the whole app.
    render_group_and_color_setup(g_int_cols)

    for name, gene_col, lfc_col in [("glycopeptide", g_gene_col, g_lfc_col), ("protein", p_gene_col, p_lfc_col)]:
        if gene_col is None:
            st.error(f"No gene column was found in the {name} table. Choose it under 'Input columns' above.")
            return
        if lfc_col is None:
            st.error(f"No log2FC column was found in the {name} table. Choose it under 'Input columns' above.")
            return
    if g_metric_col is None or p_metric_col is None:
        st.error("No p-value or q-value column was found in one of the tables.")
        return

    with st.spinner("Integrating glyco and protein results..."):
        glyco_df, prot_df, merged_gene = build_summary_tables(
            glyco_df, prot_df,
            g_gene_col, g_lfc_col, g_metric_col,
            p_gene_col, p_lfc_col, p_metric_col,
            glyco_alpha, prot_alpha,
            glyco_lfc_thr, prot_lfc_thr,
            min_sig_peptides, min_glyco_consistency,
            g_peptide_col, p_protein_col, g_site_col,
            delta_thr,
            logic_fingerprint=SUMMARY_LOGIC_FINGERPRINT,
        )
    ss["gpi_delta_thr"] = float(delta_thr)

    # Headline numbers, then the full table on request.
    interp = merged_gene.get("Biological_Interpretation", pd.Series(dtype=str)).astype(str)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Genes with glyco data", f"{merged_gene['log2FC_glyco'].notna().sum():,}")
    m2.metric("Also in protein table", f"{(merged_gene['log2FC_glyco'].notna() & merged_gene['log2FC_prot'].notna()).sum():,}",
              help="Only these genes can be checked against protein abundance.")
    m3.metric("Glyco change beyond protein", f"{interp.str.contains('Glycosylation-specific|Glyco-enriched|Discordant', na=False).sum():,}",
              help="Glycosylation-specific, glyco-enriched or discordant genes (protein measured).")
    m4.metric("Explained by protein", f"{interp.str.contains('Protein-abundance driven|matches protein trend|Protein-dominant', na=False).sum():,}")
    m5.metric("Glyco change, no protein data", f"{interp.str.contains('protein not measured', na=False).sum():,}")

    with st.expander("Integrated gene table (all genes, all columns)", expanded=False):
        add_dataframe_download_buttons(
            merged_gene,
            "gpi_integrated_gene_result_matrix",
            key_suffix="processed_integration_matrix",
        )
        preview_n = min(500, len(merged_gene))
        if preview_n > 0:
            st.dataframe(
                merged_gene.sort_values("Evidence_Score", ascending=False, na_position="last").head(preview_n),
                width="stretch",
                hide_index=True,
                height=430,
            )
            if len(merged_gene) > preview_n:
                st.caption(f"Showing the top {preview_n:,} rows by evidence score. Download the full table with the buttons above.")

    if current_sig is not None and current_sig != ss.get("upload_sig"):
        ss["upload_sig"] = current_sig
        _reset_module_flags()
        ss["show_overview"] = True
        ss["gpi_pdf_bytes"] = None
        ss["gpi_zip_bytes"] = None

    render_gpi_navigation()
    cmap = color_map_status()

    with st.expander("How to read the integration (start here)", expanded=False):
        st.markdown(
            """
            **Recommended order**

            1. **Glycoproteome first** — which glycopeptides, glycans and glycosites changed.
            2. **Input QC** — are the two result tables comparable (scale, global shift)?
            3. **Protein matching QC** — how many glyco genes are also in the protein table?
            4. **Protein-normalized integration** — is each glyco change explained by the protein change?
            5. **Targeted Protein/Glycosite Evidence** — check individual proteins before reporting them.
            6. **Advanced Integration Views** — summary plots once thresholds are final.

            **What the gene classes mean** (Biological_Interpretation column)
            - **Protein-abundance driven**: glyco and protein both changed, by about the same amount (difference below the glyco − protein cutoff). The glyco change is most likely just more or less protein.
            - **Glyco change matches protein trend**: glyco changed significantly; the protein did not pass its cutoff but moved by about the same amount. Treat as probably protein-driven.
            - **Glycosylation-specific**: glyco changed, the protein was measured and did not change by a similar amount. The strongest candidates for altered glycosylation.
            - **Glyco-enriched beyond protein**: both changed in the same direction, glyco clearly more.
            - **Discordant**: glyco and protein moved in opposite directions.
            - **Glyco change, protein not measured**: the gene is not in the protein table, so protein abundance cannot be ruled out.
            - **Protein-only**: the protein changed, the glycopeptides did not pass their cutoffs.

            The **Status** column is the simpler significance pattern (which side passed its cutoffs, in which direction).

            **Caution:** channel-level glyco/protein ratio plots are relative signal ratios, **not glycan occupancy**. Peptide detectability,
            ionization and missing values also move them. Treat `glyco log2FC − protein log2FC` as the main protein-normalized result.
            """
        )

    # ---------------------------------------------------------------------
    # Module 1: Overview
    # ---------------------------------------------------------------------
    if ss["show_overview"]:
        overview_subtab = st.radio(
            "Overview section",
            [
                "1 · Glycoproteome first",
                "2 · Input QC",
                "3 · Protein matching QC",
                "4 · Protein-normalized integration",
                "5 · Glycopeptide waterfall",
                "6 · Glycopeptide volcano",
            ],
            horizontal=True,
            key="gpi_overview_subtab",
            label_visibility="collapsed"
        )

        if overview_subtab == "1 · Glycoproteome first":
            render_glycoproteome_first_summary(
                glyco_df, g_gene_col, g_peptide_col, g_lfc_col, g_metric_col,
                glyco_alpha, glyco_lfc_thr, glycan_image_dir, merged_gene
            )

        if overview_subtab == "2 · Input QC":
            render_differential_input_qc(
                glyco_df, prot_df,
                g_gene_col, g_lfc_col, g_metric_col,
                p_gene_col, p_lfc_col, p_metric_col,
                g_int_cols, p_int_cols,
                glyco_alpha, prot_alpha, glyco_lfc_thr, prot_lfc_thr,
            )

        if overview_subtab == "3 · Protein matching QC":
            render_protein_matching_qc(glyco_df, prot_df, merged_gene)

        if overview_subtab == "4 · Protein-normalized integration":
            render_protein_normalized_integration_overview(
                merged_gene, glyco_df, prot_df, g_int_cols, p_int_cols,
                glyco_lfc_thr, prot_lfc_thr, min_intensity_ratio, median_center_ratio
            )

        if overview_subtab == "5 · Glycopeptide waterfall":
            #st.markdown("#### Structural Glycopeptide Waterfall")
            #st.caption(
            #    "A global view of individual glycopeptides ranked by log2 fold-change, "
            #    "paired with top driver feature structures."
            #)

            # -----------------------------
            # User controls
            # -----------------------------
            available_metric_cols = [
                c for c in ["p-value", "pvalue", "P.Value", "p_val", "q-value", "qvalue", "adj.P.Val", "FDR"]
                if c in glyco_df.columns
            ]

            if g_metric_col not in available_metric_cols and g_metric_col in glyco_df.columns:
                available_metric_cols.insert(0, g_metric_col)

            if not available_metric_cols:
                st.error("No p-value or q-value column found for significance filtering.")
                st.stop()

            selected_metric_col = st.radio(
                "Use significance metric",
                available_metric_cols,
                index=available_metric_cols.index(g_metric_col) if g_metric_col in available_metric_cols else 0,
                horizontal=True,
                key="wfl_metric_choice"
            )

            sig_alpha = st.number_input(
                f"{selected_metric_col} threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(glyco_alpha),
                step=0.01,
                format="%.4f",
                key="wfl_alpha_threshold"
            )

            log2fc_thr = st.number_input(
                "log2FC threshold",
                min_value=0.0,
                value=float(glyco_lfc_thr),
                step=0.1,
                format="%.2f",
                key="wfl_log2fc_threshold"
            )

            # -----------------------------
            # Prepare waterfall data
            # -----------------------------
            wfl = glyco_df.dropna(subset=[g_lfc_col]).copy()
            wfl[g_lfc_col] = safe_numeric(wfl[g_lfc_col])
            wfl[selected_metric_col] = safe_numeric(wfl[selected_metric_col])

            wfl = wfl.dropna(subset=[g_lfc_col, selected_metric_col]).copy()
            wfl = wfl.sort_values(g_lfc_col, ascending=False).reset_index(drop=True)
            wfl["Rank"] = wfl.index + 1

            wfl["Status"] = "Non Significant"

            sig_up = (
                (wfl[g_lfc_col] >= log2fc_thr) &
                (wfl[selected_metric_col] <= sig_alpha)
            )

            sig_down = (
                (wfl[g_lfc_col] <= -log2fc_thr) &
                (wfl[selected_metric_col] <= sig_alpha)
            )

            wfl.loc[sig_up, "Status"] = "Up regulated"
            wfl.loc[sig_down, "Status"] = "Down regulated"

            col_plot, col_table = st.columns([0.45, 0.55], gap="large")

            with col_table:
                top_n_table = st.slider(
                    "Number of Top Features to Display",
                    3, 10, 5,
                    key="wfl_topn"
                )

                top_up = wfl[wfl["Status"] == "Up regulated"].head(top_n_table)

                top_down = (
                    wfl[wfl["Status"] == "Down regulated"]
                    .sort_values(g_lfc_col, ascending=True)
                    .head(top_n_table)
                )

                disp_df = pd.concat([top_up, top_down], ignore_index=True)

                wfl["Point_ID"] = np.nan

                if not disp_df.empty:
                    disp_df = disp_df.copy()
                    disp_df["Point_ID"] = range(1, len(disp_df) + 1)

                    id_map = disp_df.set_index("Rank")["Point_ID"].to_dict()
                    wfl["Point_ID"] = wfl["Rank"].map(id_map)

            # -----------------------------
            # Interactive Plotly waterfall
            # -----------------------------
            with col_plot:
                fig_wfl = px.scatter(
                    wfl,
                    x="Rank",
                    y=g_lfc_col,
                    color="Status",
                    color_discrete_map={
                        **gpi_status_colors(),
                    },
                    hover_data=[
                        "Point_ID",
                        g_gene_col,
                        # FIX: g_peptide_col may be None; only include if present
                        *([g_peptide_col] if g_peptide_col else []),
                        g_lfc_col,
                        selected_metric_col,
                    ],
                    height=600,
                    title=f"Glycopeptide ({selected_metric_col} < {sig_alpha}, |log$_2$FC| > {log2fc_thr})"
                )

                fig_wfl.add_hline(y=0, line_dash="solid", line_color="black")
                fig_wfl.add_hline(y=log2fc_thr, line_dash="dash", line_color="gray")
                fig_wfl.add_hline(y=-log2fc_thr, line_dash="dash", line_color="gray")

                # ✅ LABEL CODE MUST BE INSIDE THIS BLOCK
                label_df = wfl.dropna(subset=["Point_ID"]).copy()

                if not label_df.empty:
                    x_offset = (wfl["Rank"].max()) * 0.01
                    y_offset = (wfl[g_lfc_col].max() - wfl[g_lfc_col].min()) * 0.02

                    label_df["x_label"] = label_df["Rank"] + x_offset
                    label_df["y_label"] = label_df[g_lfc_col] + np.where(
                        label_df[g_lfc_col] > 0, y_offset, -y_offset
                    )

                    fig_wfl.add_scatter(
                        x=label_df["x_label"],
                        y=label_df["y_label"],
                        mode="text",
                        text=label_df["Point_ID"].astype(int).astype(str),
                        textfont=dict(size=12, color="black"),
                        showlegend=False,
                        hoverinfo="skip"
                    )

                    # connector lines (important for clarity)
                    for _, row in label_df.iterrows():
                        fig_wfl.add_shape(
                            type="line",
                            x0=row["Rank"],
                            y0=row[g_lfc_col],
                            x1=row["x_label"],
                            y1=row["y_label"],
                            line=dict(color="gray", width=1)
                        )

                fig_wfl.update_traces(marker=dict(size=5, opacity=0.85))

                max_rank = float(wfl["Rank"].max()) if not wfl.empty else 1.0
                fig_wfl.update_xaxes(range=[0, max_rank * 1.10])

                fig_wfl.update_layout(
                    xaxis_title="Glycopeptide",
                    yaxis_title="log<sub>2</sub> Fold-Change",

                    # REMOVE GRID
                    xaxis=dict(
                        showgrid=False,
                        showline=True,
                        linewidth=2,
                        linecolor="black",
                        mirror=True,
                        ticks="outside",
                        tickwidth=1.5,
                        tickcolor="black"
                    ),
                    yaxis=dict(
                        showgrid=False,
                        showline=True,
                        linewidth=2,
                        linecolor="black",
                        mirror=True,
                        ticks="outside",
                        tickwidth=1.5,
                        tickcolor="black"
                    ),

                    legend=dict(
                        title="Status",
                        orientation="v",
                        yanchor="top",
                        y=1,
                        xanchor="left",
                        x=1.2,
                        bgcolor="rgba(255,255,255,0.85)"
                    ),

                    plot_bgcolor="white",
                    paper_bgcolor="white",

                    margin=dict(t=50, l=45, r=150, b=55)
                )

                show_plot(
                    fig_wfl, "glycopeptide_waterfall_interactive",
                    help=dict(
                        what_it_shows="Every glycopeptide sorted by its fold change, so the "
                                      "shape of the whole result can be seen at once.",
                        how_it_is_made=[
                            "Glycopeptides are sorted by log2 fold change and given a rank.",
                            "Colour is the call made by the two thresholds.",
                        ],
                        formula="x = rank after sorting by log2FC\ny = log2FC",
                        read_it_as="A steep curve at both ends with a flat middle is a normal "
                                   "result. A curve that is steep throughout suggests a global "
                                   "shift, which is usually normalisation rather than biology.",
                    ),
                    static_builder=lambda: figure_style.static_scatter(
                        wfl, "Rank", g_lfc_col, color="Status",
                        color_map=gpi_status_colors(),
                        xlabel="Glycopeptide Rank", ylabel="log$_2$ Fold-Change",
                        legend_title="Status",
                        hlines=(0, log2fc_thr, -log2fc_thr),
                        figsize=(10.0, 7.0)),
                )

            # -----------------------------
            # Formatted table + downloads
            # -----------------------------
            with col_table:
                if disp_df.empty:
                    st.info("No features meet the significance thresholds to display.")
                else:
                    st.markdown("##### Numbered Top Significant Features")

                    metric_label = "q-value" if "q" in selected_metric_col.lower() else "p-value"

                    html_table = format_structural_html_table(
                        disp_df,
                        glycan_image_dir,
                        g_gene_col,
                        g_peptide_col,
                        g_lfc_col,
                        selected_metric_col,
                        metric_label
                    )

                    st.markdown(html_table, unsafe_allow_html=True)

                    combined_png, combined_svg = create_side_by_side_waterfall_html_table_export(
                        wfl=wfl,
                        disp_df=disp_df,
                        html_table=html_table,
                        g_lfc_col=g_lfc_col,
                        metric_col=selected_metric_col,
                        sig_alpha=sig_alpha,
                        log2fc_thr=log2fc_thr,
                        img_dir=glycan_image_dir,
                        gene_col=g_gene_col,
                        pep_col=g_peptide_col
                    )

                    dcol1, dcol2, dcol3 = st.columns(3)

                    with dcol1:
                        add_bytes_download_button(
                            "Download Combined PNG",
                            combined_png,
                            "glycopeptide_waterfall_table.png",
                            key_suffix="wfl_table_png",
                        )

                    with dcol2:
                        add_bytes_download_button(
                            "Download Combined SVG",
                            combined_svg,
                            "glycopeptide_waterfall_table.svg",
                            key_suffix="wfl_table_svg",
                        )

                    with dcol3:
                        add_dataframe_download_buttons(disp_df, "glycopeptide_waterfall_top_features", key_suffix="wfl_top_features")

        if overview_subtab == "6 · Glycopeptide volcano":
            with st.container(border=True):
                render_glycopeptide_volcano(glyco_df, g_gene_col, g_peptide_col, g_lfc_col, g_metric_col, glyco_alpha, glyco_lfc_thr)

    # ---------------------------------------------------------------------
    # Module 2: Targeted evidence
    # ---------------------------------------------------------------------
    if ss["show_targeted"]:
        filters_left, filters_right = st.columns([0.35, 0.65], gap="large")
        with filters_left:
            with st.container(border=True):
                st.markdown("#### Protein/glycosite selection")
                class_options = [
                    "All genes (best evidence first)", "Glyco change beyond protein", "Glycosylation-specific",
                    "Discordant", "Explained by protein", "Glyco change, protein not measured", "Protein-only",
                    "Not significant",
                ]
                class_choice = st.selectbox(
                    "Show genes", class_options, key="gpi_target_class",
                    help="Genes are listed by evidence score, strongest first.",
                )
                gene_view = merged_gene.copy()
                _bi = gene_view["Biological_Interpretation"].astype(str)
                _filters = {
                    "Glyco change beyond protein": _bi.str.contains("Glycosylation-specific|Glyco-enriched|Discordant", na=False),
                    "Glycosylation-specific": _bi.str.contains("Glycosylation-specific", na=False),
                    "Discordant": _bi.str.contains("Discordant", na=False),
                    "Explained by protein": _bi.str.contains("Protein-abundance driven|matches protein trend|Protein-dominant", na=False),
                    "Glyco change, protein not measured": _bi.str.contains("protein not measured", na=False),
                    "Protein-only": _bi.str.contains("Protein-only", na=False),
                    "Not significant": _bi.eq("Not significant"),
                }
                if class_choice in _filters:
                    gene_view = gene_view[_filters[class_choice]]
                gene_view = gene_view.sort_values("Evidence_Score", ascending=False, na_position="last")

                search_term = st.text_input("Search protein/gene", value="")
                if search_term.strip():
                    q = search_term.strip().upper()
                    gene_view = gene_view[
                        gene_view["Gene"].astype(str).str.contains(q, case=False, na=False) |
                        gene_view["DisplayGeneName"].astype(str).str.contains(q, case=False, na=False)
                    ]

                gene_options = gene_view["Gene"].dropna().astype(str).tolist()
                if not gene_options:
                    st.warning("No proteins are available under the current filter.")
                else:
                    _interp_by_gene = dict(zip(gene_view["Gene"].astype(str), gene_view["Biological_Interpretation"].astype(str)))
                    chosen_gene = st.selectbox(
                        "Select target protein/gene", gene_options, index=0,
                        format_func=lambda g: f"{g}  ·  {_interp_by_gene.get(g, '')}",
                    )

                    glyco_sub = glyco_df[glyco_df["GeneKey"] == chosen_gene].copy()
                    prot_sub = prot_df[prot_df["GeneKey"] == chosen_gene].copy()
                    gene_row = merged_gene[merged_gene["Gene"] == chosen_gene].head(1)
                    gene_name = gene_row["DisplayGeneName"].iloc[0] if not gene_row.empty else chosen_gene

                    st.divider()
                    st.markdown(f"**Selected protein/gene:** {gene_name} (`{chosen_gene}`)")
                    if not gene_row.empty:
                        _r = gene_row.iloc[0]
                        st.markdown(f"**Interpretation:** {_r.get('Biological_Interpretation', 'NA')}")
                        st.markdown(f"**Evidence tier:** {_r.get('Evidence_Tier', 'NA')}")
                        _fmt = lambda v: f"{float(v):+.2f}" if pd.notna(v) else "not measured"
                        st.markdown(
                            f"**log2FC** glyco {_fmt(_r.get('log2FC_glyco'))} · protein {_fmt(_r.get('log2FC_prot'))} · "
                            f"difference {_fmt(_r.get('Delta_log2FC'))}"
                        )
                        st.markdown(f"**Integrated status:** {gene_row['Status'].iloc[0]}")
                        st.markdown(f"**Glyco peptide count:** {int(gene_row['glyco_peptide_count'].fillna(0).iloc[0]) if 'glyco_peptide_count' in gene_row else glyco_sub.shape[0]}")
                        if 'glyco_consistency' in gene_row.columns:
                            gc = gene_row['glyco_consistency'].iloc[0]
                            st.markdown(f"**Glyco consistency:** {gc:.2f}" if pd.notna(gc) else "**Glyco consistency:** NA")

                    # ---------------------------------------------------------
                    # One view at a time
                    #
                    # This used to be six tabs side by side, each holding a
                    # plot and a table, so the page carried everything for the
                    # chosen gene whether or not it was being looked at. The
                    # glyco app's results step picks one plot from a list on
                    # the left and draws that one on the right; this does the
                    # same, and the choice sits under the gene it applies to.
                    # ---------------------------------------------------------
                    st.divider()
                    st.markdown("**Select view**")
                    target_view = st.radio(
                        "Select view",
                        GPI_TARGET_VIEWS,
                        index=0,
                        key="gpi_target_view",
                        label_visibility="collapsed",
                    )

        with filters_right:
            if gene_options:
                with_view = target_view

                if with_view == "Glycopeptide evidence":
                    with st.container(border=True):
                        st.markdown("#### Glycopeptide-level evidence")
                        if glyco_sub.empty:
                            st.info("No glycopeptide rows are available for this gene.")
                        else:
                            peptide_col = g_peptide_col if g_peptide_col else ("Peptide" if "Peptide" in glyco_sub.columns else glyco_sub.columns[0])
                            targeted_cols = [peptide_col, g_lfc_col, g_metric_col]
                            for _extra_col in ["Glycosite", "GlycositeKey", detect_glycan_col(glyco_sub)]:
                                if _extra_col and _extra_col in glyco_sub.columns and _extra_col not in targeted_cols:
                                    targeted_cols.append(_extra_col)
                            pe = glyco_sub[targeted_cols].copy()
                            pe[g_lfc_col] = safe_numeric(pe[g_lfc_col])
                            pe[g_metric_col] = safe_numeric(pe[g_metric_col])
                            pe = pe.dropna(subset=[g_lfc_col])
                            pe["Significant"] = (pe[g_lfc_col].abs() >= glyco_lfc_thr) & (pe[g_metric_col] <= glyco_alpha)

                            protein_lfc_for_gene = np.nan
                            if not gene_row.empty and "log2FC_prot" in gene_row.columns:
                                protein_lfc_for_gene = pd.to_numeric(gene_row["log2FC_prot"], errors="coerce").iloc[0]
                            pe["Total_Protein_log2FC"] = protein_lfc_for_gene
                            pe["Glyco_minus_Protein_log2FC"] = pe[g_lfc_col] - protein_lfc_for_gene if pd.notna(protein_lfc_for_gene) else np.nan

                            x_axis_choice = "Glycopeptide log2FC"
                            if pe["Glyco_minus_Protein_log2FC"].notna().any():
                                x_axis_choice = st.radio(
                                    "Plot glycopeptide evidence as",
                                    ["Glycopeptide log2FC", "Glyco minus protein log2FC"],
                                    horizontal=True,
                                    key=f"targeted_x_axis_{chosen_gene}",
                                )
                            plot_lfc_col = "Glyco_minus_Protein_log2FC" if x_axis_choice == "Glyco minus protein log2FC" else g_lfc_col

                            # -------------------------------------------------
                            # One row, one name
                            #
                            # The y axis used to carry the peptide sequence
                            # alone. A protein's glycopeptides often share a
                            # sequence and differ only in which site is
                            # occupied or which glycan sits on it, so a dozen
                            # rows came out with the same name and there was no
                            # way to tell which was which. The site and the
                            # glycan are already in this table; they just were
                            # not being shown.
                            # -------------------------------------------------
                            _site_col = next(
                                (c for c in ("Glycosite", "GlycositeKey") if c in pe.columns),
                                None)
                            _glycan_col = detect_glycan_col(pe)

                            def _clip(text, limit):
                                text = str(text).strip()
                                return text if len(text) <= limit else text[:limit - 1] + "\u2026"

                            def _row_label(row):
                                parts = [_clip(row[peptide_col], 30)]
                                if _site_col and pd.notna(row.get(_site_col)):
                                    site = format_site_label(row[_site_col])
                                    if site and site != "UnknownSite":
                                        parts.append(site)
                                if _glycan_col and pd.notna(row.get(_glycan_col)):
                                    glycan = format_glycan_label(row[_glycan_col],
                                                                 keep_code=False)
                                    if glycan:
                                        parts.append(_clip(glycan, 26))
                                return "  \u00b7  ".join(parts)

                            pe["Row_Label"] = pe.apply(_row_label, axis=1)

                            # Off by default: nothing is hidden unless asked for.
                            collapse_sites = False
                            if _site_col and pe[_site_col].nunique(dropna=True) < len(pe):
                                collapse_sites = st.checkbox(
                                    "Collapse to one row per site",
                                    value=False,
                                    key=f"targeted_collapse_{chosen_gene}",
                                    help=("Keeps the glycopeptide with the strongest "
                                          "evidence at each site and hides the rest. "
                                          "The table below still has every row."),
                                )
                            if collapse_sites and _site_col:
                                n_before = len(pe)
                                pe = (
                                    pe.sort_values(g_metric_col, na_position="last")
                                      .drop_duplicates(subset=[_site_col], keep="first")
                                )
                                st.caption(
                                    f"Showing {len(pe)} of {n_before} glycopeptides: "
                                    "the strongest-evidence one at each site."
                                )

                            # A protein can carry hundreds of glycoforms, and
                            # every one was drawn: the figure then ran to tens
                            # of inches and nothing on it could be read. Capped,
                            # keeping the largest moves, which is what the plot
                            # is being looked at for.
                            if len(pe) > 12:
                                evidence_cap = st.slider(
                                    "Glycopeptides to show",
                                    min_value=5,
                                    max_value=min(len(pe), 120),
                                    value=min(30, len(pe)),
                                    key=f"targeted_evidence_cap_{chosen_gene}",
                                    help=f"{len(pe)} glycopeptides pass the current filter. "
                                         "The ones furthest from no change are kept.",
                                )
                                if evidence_cap < len(pe):
                                    kept = (pe.reindex(pe[plot_lfc_col].abs()
                                            .sort_values(ascending=False).index)
                                            .head(int(evidence_cap)))
                                    st.caption(
                                        f"Showing the {len(kept)} glycopeptides furthest "
                                        f"from no change, of {len(pe)}."
                                    )
                                    pe = kept

                            pe = pe.sort_values(plot_lfc_col)

                            # -------------------------------------------------------------
                            # More intuitive peptide-level evidence plot
                            # -------------------------------------------------------------
                            from matplotlib.lines import Line2D
                            from matplotlib.patches import Patch

                            pe["Direction"] = np.where(pe[g_lfc_col] >= 0, "Up", "Down")
                            pe["Evidence_Class"] = "Not significant"
                            pe.loc[pe["Significant"] & (pe[g_lfc_col] >= 0), "Evidence_Class"] = "Significant glyco up"
                            pe.loc[pe["Significant"] & (pe[g_lfc_col] < 0), "Evidence_Class"] = "Significant glyco down"

                            evidence_colors = {
                                **gpi_status_colors(),
                                "Not significant": "#bdbdbd",
                            }
                            pe["Plot_Color"] = pe["Evidence_Class"].map(evidence_colors).fillna("#bdbdbd")
                            pe["Evidence_Strength"] = -np.log10(pe[g_metric_col].clip(lower=1e-300))
                            pe["Point_Size"] = np.clip(pe["Evidence_Strength"] * 24, 45, 260)

                            help_popover(
                                f"Each dot is one glycopeptide for **{gene_name}**. Dots to the **right** are increased "
                                "glycopeptides; dots to the **left** are decreased glycopeptides. The shaded center "
                                "region is below the selected fold-change cutoff and should be treated as "
                                "small-change/noise. Larger dots have stronger statistical evidence (size = "
                                f"-log10({g_metric_col})). When total protein is matched, Glyco minus protein log2FC "
                                "is calculated for each glycopeptide row."
                            )

                            # Height follows the number of rows, with a small
                            # floor, plus a fixed strip at the bottom for the
                            # key. At a fixed 4 inches a single collapsed row
                            # sat alone in the middle of an empty band, and an
                            # offset measured against the axes put the key on
                            # top of the x label whenever the axes were short.
                            n_rows = len(pe)
                            legend_inches = 1.15
                            plot_inches = max(1.4, 0.46 * n_rows + 1.3)
                            fig_pep, ax_pep = plt.subplots(
                                figsize=(12.0, plot_inches + legend_inches))
                            y = np.arange(n_rows)

                            # Shaded non-effect zone and threshold guides
                            ax_pep.axvspan(-glyco_lfc_thr, glyco_lfc_thr, color="#f2f2f2", alpha=0.9, zorder=0)
                            ax_pep.axvline(0, color="black", ls="--", lw=1.1, zorder=1)
                            ax_pep.axvline(glyco_lfc_thr, color="#444", ls=":", lw=1.2, zorder=1)
                            ax_pep.axvline(-glyco_lfc_thr, color="#444", ls=":", lw=1.2, zorder=1)

                            # Lollipop stems and points
                            stem_colors = np.where(pe[plot_lfc_col] >= 0, "#d9a3a3", "#9eb6d8")
                            ax_pep.hlines(y=y, xmin=0, xmax=pe[plot_lfc_col], color=stem_colors, lw=1.6, alpha=0.85, zorder=2)
                            ax_pep.scatter(
                                pe[plot_lfc_col],
                                y,
                                c=pe["Plot_Color"],
                                s=pe["Point_Size"],
                                alpha=0.90,
                                edgecolors="black",
                                linewidths=0.35,
                                zorder=3,
                            )

                            # Gene-level summarized glyco signal
                            gene_summary_val = None
                            if not gene_row.empty and pd.notna(gene_row["log2FC_glyco"].iloc[0]):
                                gene_summary_val = float(gene_row["log2FC_glyco"].iloc[0])
                                ax_pep.axvline(
                                    gene_summary_val,
                                    color="#1b9e77",
                                    ls="-",
                                    lw=2.4,
                                    zorder=4,
                                )

                            # Total-protein reference line is useful only on the native glyco log2FC axis.
                            if plot_lfc_col == g_lfc_col and pd.notna(protein_lfc_for_gene):
                                ax_pep.axvline(
                                    float(protein_lfc_for_gene),
                                    color="#984ea3",
                                    ls="-.",
                                    lw=2.0,
                                    zorder=4,
                                )

                            # Keep labels readable for long peptide strings
                            def _short_peptide_label(x, max_len=58):
                                x = str(x)
                                return x if len(x) <= max_len else x[:max_len - 3] + "..."

                            ax_pep.set_yticks(y)
                            # A dense list of peptide names down the y axis is
                            # one of the cramped cases the shared conventions
                            # leave alone, so this keeps its smaller size.
                            ax_pep.set_yticklabels(
                                [_short_peptide_label(x, max_len=68) for x in pe["Row_Label"]],
                                fontsize=8, fontweight=figure_style.LABEL_WEIGHT)
                            ax_pep.set_xlabel("Glyco minus protein log$_2$FC" if plot_lfc_col == "Glyco_minus_Protein_log2FC" else "Glycopeptide log$_2$ fold-change", fontweight="bold")
                            ax_pep.set_ylabel("Peptide  \u00b7  site  \u00b7  glycan", fontweight="bold")
                            ax_pep.set_title("Peptide-level glycosylation evidence", pad=12,
                                             fontsize=figure_style.PANEL_TITLE, fontweight="bold")
                            figure_style.clean_spines(ax_pep)
                            figure_style.style_axes(ax_pep)
                            # No grid: axis lines only, as everywhere else.
                            ax_pep.spines["top"].set_visible(False)
                            ax_pep.spines["right"].set_visible(False)

                            # Legend explaining colors, lines, and shaded region
                            legend_handles = [
                                Line2D([0], [0], marker="o", color="white", label="Significant glyco up", markerfacecolor=gpi_colors()["up"], markeredgecolor="black", markersize=8),
                                Line2D([0], [0], marker="o", color="white", label="Significant glyco down", markerfacecolor=gpi_colors()["down"], markeredgecolor="black", markersize=8),
                                Line2D([0], [0], marker="o", color="white", label="Not significant", markerfacecolor="#bdbdbd", markeredgecolor="black", markersize=8),
                                Line2D([0], [0], color="#1b9e77", lw=2.4, label="Gene-level glyco summary" + (f" ({gene_summary_val:+.2f})" if gene_summary_val is not None else "")),
                                Line2D([0], [0], color="#984ea3", lw=2.0, ls="-.", label="Total protein log2FC" + (f" ({protein_lfc_for_gene:+.2f})" if pd.notna(protein_lfc_for_gene) else "")),
                                Line2D([0], [0], color="black", lw=1.1, ls="--", label="No change"),
                                Line2D([0], [0], color="#444", lw=1.2, ls=":", label="± log2FC cutoff"),
                                Patch(facecolor="#f2f2f2", edgecolor="none", label="Below FC cutoff"),
                            ]
                            # Under the plot, not beside it. These rows carry a
                            # peptide, a site and a glycan, so the y labels are
                            # long; with an eight-entry key on the right as well
                            # there was almost no width left for the data, and a
                            # single collapsed row came out as a sliver.
                            fig_pep.legend(
                                handles=legend_handles,
                                title="Plot guide",
                                loc="lower center",
                                bbox_to_anchor=(0.5, 0.0),
                                ncol=4,
                                frameon=True,
                                fontsize=figure_style.LEGEND,
                                title_fontsize=figure_style.LEGEND,
                            )

                            # A readable span even when everything sits at one
                            # value. With a single point the limits collapsed on
                            # to it and the tick labels printed over each other.
                            marks = [0.0, glyco_lfc_thr, -glyco_lfc_thr]
                            marks += [float(v) for v in pe[plot_lfc_col] if pd.notna(v)]
                            if gene_summary_val is not None:
                                marks.append(gene_summary_val)
                            if plot_lfc_col == g_lfc_col and pd.notna(protein_lfc_for_gene):
                                marks.append(float(protein_lfc_for_gene))
                            low, high = min(marks), max(marks)
                            pad = max(0.35, (high - low) * 0.12)
                            ax_pep.set_xlim(low - pad, high + pad)
                            ax_pep.set_ylim(-0.6, max(0.6, n_rows - 0.4))

                            # Add a compact evidence summary below the plot
                            n_sig_up = int(((pe["Evidence_Class"] == "Significant glyco up")).sum())
                            n_sig_down = int(((pe["Evidence_Class"] == "Significant glyco down")).sum())
                            n_not_sig = int(((pe["Evidence_Class"] == "Not significant")).sum())

                            # The key is placed outside the axes, but a plain
                            # tight_layout does not reserve room for anything
                            # outside them, so it ended up over the plot.
                            # Everything above the reserved strip, so the key
                            # cannot land on the x label however short the plot.
                            fig_pep.tight_layout(
                                rect=[0, legend_inches / (plot_inches + legend_inches), 1, 1])
                            show_figure(fig_pep)
                            add_plot_download_buttons(fig_pep, f"{chosen_gene}_peptide_evidence")
                            st.caption(
                                f"Significant up: {n_sig_up} | Significant down: {n_sig_down} | "
                                f"Not significant: {n_not_sig}."
                            )
                            targeted_export_cols = [c for c in [
                                peptide_col, "Glycosite", "GlycositeKey", detect_glycan_col(glyco_sub),
                                g_lfc_col, "Total_Protein_log2FC", "Glyco_minus_Protein_log2FC",
                                g_metric_col, "Significant", "Evidence_Class"
                            ] if c and c in pe.columns]
                            st.dataframe(pe[targeted_export_cols], width="stretch", hide_index=True)
                            add_dataframe_download_buttons(
                                pe[targeted_export_cols],
                                f"{chosen_gene}_glycopeptide_protein_normalized_evidence",
                                key_suffix=f"targeted_norm_{chosen_gene}",
                            )

                if with_view == "Protein vs glycopeptide":
                    with st.container(border=True):
                        st.markdown("#### Protein levels vs glycopeptide levels")
                        plot_help(
                            what_it_shows=(
                                "Every glycopeptide in the dataset, not just this gene's. "
                                "A dot's height is that glycopeptide's own fold change; its "
                                "left-right position is the fold change of the protein it "
                                "came from. One protein is therefore one vertical column of "
                                "dots, all sharing an x value."
                            ),
                            how_it_is_made=[
                                "Each glycopeptide row keeps its own log2 fold change from "
                                "the glyco results table.",
                                "Its protein's log2 fold change is looked up in the total "
                                "protein results table, matched on gene.",
                                "Glycopeptides whose protein is not in the protein table are "
                                "dropped, because they would have no x position.",
                                "Labels go to the proteins with the largest value of "
                                "whichever measure is chosen below the plot.",
                            ],
                            formula=(
                                "x = log2FC(protein)\n"
                                "y = log2FC(glycopeptide)\n"
                                "\n"
                                "divergence = | median(y over that protein) - x |\n"
                                "spread     = max(y) - min(y)   over that protein"
                            ),
                            read_it_as=(
                                "A column on the diagonal is a protein change the "
                                "glycopeptides merely follow. A column far above or below "
                                "zero while its protein sits at zero is glycosylation "
                                "changing on its own. A tall column means the glycoforms of "
                                "one protein disagree with each other."
                            ),
                            caveat=(
                                "Neither axis carries a significance value, so a dot far "
                                "from zero is not necessarily a reliable change. Use the "
                                "volcano or the evidence view for that."
                            ),
                        )

                        pvg_cols = st.columns([0.34, 0.33, 0.33])
                        with pvg_cols[0]:
                            pvg_label_n = st.slider(
                                "Proteins to label", 0, 40, 12, key="pvg_label_n")
                        with pvg_cols[1]:
                            pvg_label_by = st.selectbox(
                                "Label the ones with the largest",
                                ["divergence", "evidence", "spread"],
                                format_func={
                                    "divergence": "glyco-minus-protein gap",
                                    "evidence": "strongest significance",
                                    "spread": "spread between glycopeptides",
                                }.get,
                                key="pvg_label_by",
                            )
                        with pvg_cols[2]:
                            pvg_focus = st.checkbox(
                                "Label this gene instead",
                                value=False,
                                key="pvg_focus_gene",
                                help="Names the selected protein on the plot rather than "
                                     "the automatic pick.",
                            )

                        pvg_fig, pvg_table = build_protein_vs_glycopeptide_figure(
                            merged_gene, glyco_df, g_lfc_col, g_metric_col,
                            highlight_genes=[gene_name] if pvg_focus else None,
                            label_n=int(pvg_label_n),
                            label_by=pvg_label_by,
                            glyco_alpha=glyco_alpha,
                        )
                        if pvg_fig is None:
                            st.info(
                                "This needs a protein fold change and at least one "
                                "glycopeptide fold change for the same protein, and "
                                "none were matched."
                            )
                        else:
                            show_figure(pvg_fig)
                            add_plot_download_buttons(pvg_fig, "protein_vs_glycopeptide")
                            with st.expander("Per-protein summary", expanded=False):
                                st.dataframe(pvg_table, width="stretch", hide_index=True)
                                add_dataframe_download_buttons(
                                    pvg_table, "protein_vs_glycopeptide_summary",
                                    key_suffix="pvg_summary")

                if with_view == "Abundance by site":
                    with st.container(border=True):
                        st.markdown("#### Abundance at one site, track by track")
                        st.caption(
                            "The parent protein, the unglycosylated form of the peptide and "
                            "the glycopeptides carrying that site, each across the samples. "
                            "A glycopeptide that moves with its protein is a protein change; "
                            "one that moves while the other two sit still is a glycosylation "
                            "change. For the same comparison as a number across every "
                            "glycopeptide at once, see step 3."
                        )
                        render_site_abundance_boxplots(
                            glyco_sub, prot_sub, g_int_cols, p_int_cols,
                            gene_label=str(chosen_gene),
                            peptide_col=(g_peptide_col if g_peptide_col else "Peptide"),
                            site_col=("Glycosite" if "Glycosite" in glyco_sub.columns
                                      else (g_peptide_col or "Peptide")),
                        )

                if with_view == "Protein-normalized ratios":
                    with st.container(border=True):
                        st.markdown("#### Channel-wise scale-aware glyco-protein signal")
                        ratio_df = build_long_ratio_df(
                            glyco_sub, prot_sub, g_int_cols, p_int_cols,
                            min_intensity=min_intensity_ratio, median_center=median_center_ratio, glycopeptide_only=True
                        )
                        if ratio_df.empty:
                            st.info("Insufficient matched intensity values to calculate channel-wise log2 ratios.")
                        else:
                            fig_ratio, ax_ratio = plt.subplots(figsize=(8.5, 4.5))
                            ax_ratio.plot(ratio_df["Sample"], ratio_df["log2Ratio"], marker="o", lw=2)
                            ax_ratio.axhline(0, color="black", ls="--", lw=1)
                            ax_ratio.set_ylabel("log$_2$ glyco signal - log$_2$ protein signal")
                            ax_ratio.set_xlabel("TMT channel")
                            ax_ratio.set_title("Scale-aware relative glyco-protein signal by channel", pad=12)
                            plt.setp(ax_ratio.get_xticklabels(), rotation=45, ha="right")
                            figure_style.clean_spines(ax_ratio)
                            figure_style.style_axes(ax_ratio)
                            plt.tight_layout()
                            show_figure(fig_ratio)
                            add_plot_download_buttons(fig_ratio, f"{chosen_gene}_log2_ratio")
                            st.dataframe(ratio_df, width="stretch", hide_index=True)
                            add_dataframe_download_buttons(ratio_df, f"{chosen_gene}_relative_ratio_table", key_suffix=f"ratio_{chosen_gene}")
                            ratio_consistency = directional_consistency(ratio_df["log2Ratio"])
                            ratio_cv = ratio_df["log2Ratio"].std() / abs(ratio_df["log2Ratio"].mean()) if ratio_df["log2Ratio"].mean() != 0 else np.nan
                            st.caption(
                                f"Sample-direction consistency: {ratio_consistency:.2f}; CV on log2 ratios: {ratio_cv:.2f}."
                            )
                            help_popover(
                                "Relative signal ratio only, not glycan occupancy. Interpret cautiously: peptide "
                                "detectability, ionization and missing values can change this value. "
                                "Sample-direction consistency near 1 means all samples agree on the direction."
                            )

                if with_view == "Integrated summary":
                    with st.container(border=True):
                        st.markdown("#### Protein/gene-level integration summary")
                        if gene_row.empty:
                            st.info("No gene-level summary available.")
                        else:
                            summary_cols = [
                                c for c in [
                                    "Gene", "DisplayGeneName", "Status", "Biological_Interpretation", "Evidence_Tier", "Evidence_Score",
                                    "log2FC_glyco", "log2FC_prot", "Delta_log2FC",
                                    "metric_glyco_best", "metric_prot_best",
                                    "glyco_site_count", "glyco_significant_sites", "glyco_site_direction_mixed",
                                    "glyco_peptide_count", "glyco_significant_peptides",
                                    "glyco_consistency", "glyco_consistency_sig",
                                    "glyco_direction", "prot_direction",
                                    "glyco_has_multigene_assignment"
                                ] if c in gene_row.columns
                            ]
                            summary_download_df = gene_row[summary_cols].T.rename(columns={gene_row.index[0]: "Value"})
                            st.dataframe(summary_download_df, width="stretch")
                            add_dataframe_download_buttons(summary_download_df.reset_index().rename(columns={"index": "Field"}), f"{chosen_gene}_protein_gene_summary", key_suffix=f"summary_{chosen_gene}")

                if with_view == "Site-glycan matrix":
                    with st.container(border=True):
                        render_targeted_site_glycan_matrix(
                            glyco_sub, gene_row, chosen_gene, g_lfc_col, g_metric_col, glyco_alpha, glyco_lfc_thr
                        )

                if with_view == "Raw tables":
                    with st.container(border=True):
                        st.markdown("#### Raw evidence tables")
                        st.markdown("**Glycoproteome rows**")
                        st.dataframe(glyco_sub, width="stretch")
                        add_dataframe_download_buttons(glyco_sub, f"{chosen_gene}_glycoproteome_rows", key_suffix=f"glyco_rows_{chosen_gene}")
                        st.markdown("**Proteome rows**")
                        st.dataframe(prot_sub, width="stretch")
                        add_dataframe_download_buttons(prot_sub, f"{chosen_gene}_proteome_rows", key_suffix=f"prot_rows_{chosen_gene}")

    # ---------------------------------------------------------------------
    # Step 3: Occupancy and abundance-level normalization
    #
    # The per-gene view in step 2 divides channel by channel for one gene at a
    # time and shows it as a consistency check. This runs the same division
    # across every glycopeptide and then compares the groups, which turns it
    # into a result: a fold change per glycopeptide with the denominator already
    # taken out, and a p-value that benefits from the division having happened
    # inside each sample rather than after averaging.
    #
    # It has a step of its own because it was previously rendered at the top
    # level of main(), which put its uploader, its column pickers and its whole
    # result on screen under every other step and with no step open at all.
    # ---------------------------------------------------------------------
    if ss["show_occupancy"]:
        render_normalized_statistics(glyco_df, prot_df, g_int_cols, p_int_cols,
                                     g_peptide_col=g_peptide_col,
                                     g_protein_col=detect_feature_col(glyco_df, PROTEIN_COL_CANDIDATES))

    # ---------------------------------------------------------------------
    # Module 3: Advanced views
    # ---------------------------------------------------------------------
    if ss["show_advanced"]:
        left, right = st.columns([0.35, 0.65], gap="large")
        with left:
            with st.container(border=True):
                vis_choice = st.radio("Select plot", [
                    "Evidence Score Landscape",
                    "Protein-Normalized Glycopeptide Volcano",
                    "Glycan Composition Summary",
                    "Directional UpSet",
                    "Hierarchical Clustermap",
                    "Relative Ratio Heatmap",
                    "Ratio Consistency Dot Plot",
                    "Protein/Gene Set Enrichment",
                    "Discordant Rank Plot"
                ])
                st.divider()
                top_n_hm = st.slider("Top N proteins for clustering", 10, 200, min(40, max(10, merged_gene.shape[0])), 5)
                top_n_ratio = st.slider("Top N proteins for ratio heatmap", 10, 100, 25, 5)

        with right:
            with st.container(border=True):
                if vis_choice == "Evidence Score Landscape":
                    render_evidence_score_landscape(merged_gene)

                elif vis_choice == "Protein-Normalized Glycopeptide Volcano":
                    render_protein_normalized_glycopeptide_volcano(
                        glyco_df, merged_gene, g_gene_col, g_peptide_col, g_lfc_col, g_metric_col, glyco_alpha, glyco_lfc_thr
                    )

                elif vis_choice == "Glycan Composition Summary":
                    render_global_glycan_composition_summary(
                        glyco_df, merged_gene, g_gene_col, g_peptide_col, g_lfc_col, g_metric_col, glyco_alpha, glyco_lfc_thr
                    )

                elif vis_choice == "Directional UpSet":
                    if not HAVE_UPSET:
                        st.info("Install `upsetplot` to enable this panel.")
                    else:
                        sets = {
                            "Glyco Up": set(merged_gene.loc[merged_gene["Status"].isin(["Concordant Up", "Glyco-specific Up", "Glyco-only, protein not measured Up", "Discordant: Glyco Up / Protein Down"]), "Gene"].dropna().astype(str)),
                            "Glyco Down": set(merged_gene.loc[merged_gene["Status"].isin(["Concordant Down", "Glyco-specific Down", "Glyco-only, protein not measured Down", "Discordant: Glyco Down / Protein Up"]), "Gene"].dropna().astype(str)),
                            "Protein Up": set(merged_gene.loc[merged_gene["Status"].isin(["Concordant Up", "Protein-specific Up", "Discordant: Glyco Down / Protein Up"]), "Gene"].dropna().astype(str)),
                            "Protein Down": set(merged_gene.loc[merged_gene["Status"].isin(["Concordant Down", "Protein-specific Down", "Discordant: Glyco Up / Protein Down"]), "Gene"].dropna().astype(str)),
                        }
                        sets = {k: v for k, v in sets.items() if len(v) > 0}
                        if not sets:
                            st.info("No significant directional sets under the current thresholds.")
                        else:
                            fig_up = plt.figure(figsize=(7.4, 5.3))
                            UpSet(from_contents(sets), show_counts=True, facecolor="black", shading_color="lightgray").plot(fig=fig_up)
                            show_figure(fig_up, use_container_width=True)
                            add_plot_download_buttons(fig_up, "directional_upset")
                            help_popover("Direction-aware set overlap is often more informative than a simple binary significant/non-significant overlap.", label="How to read this plot")

                elif vis_choice == "Hierarchical Clustermap":
                    hm_subset = merged_gene[merged_gene["Status"] != "Non-significant"].dropna(subset=["log2FC_glyco", "log2FC_prot"]).copy()
                    if hm_subset.empty:
                        st.info("No significant features are available for clustering.")
                    else:
                        hm_subset = hm_subset.sort_values("Abs_Delta_log2FC", ascending=False).head(top_n_hm)
                        mat = hm_subset.set_index("Gene")[["log2FC_glyco", "log2FC_prot"]].copy()
                        mat.columns = ["Glyco log2FC", "Protein log2FC"]
                        cg = sns.clustermap(mat, cmap="coolwarm", center=0, linewidths=0.2, figsize=(7, max(5, 0.22 * len(mat))), cbar_kws={"label": "log2FC"})
                        cg.fig.suptitle("Hierarchical clustering of differential signal", y=1.02)
                        show_figure(cg.fig, use_container_width=True)
                        add_plot_download_buttons(cg.fig, "hierarchical_clustermap")

                elif vis_choice == "Relative Ratio Heatmap":
                    ratio_mat = build_global_ratio_matrix(
                        merged_gene, glyco_df, prot_df, g_int_cols, p_int_cols,
                        min_intensity=min_intensity_ratio, median_center=median_center_ratio, glycopeptide_only=True
                    )
                    if ratio_mat.empty:
                        st.info("No gene-by-channel ratio matrix could be created with the current inputs.")
                    else:
                        keep = ratio_mat.mean(axis=1).sort_values(ascending=False).head(top_n_ratio).index
                        ratio_top = ratio_mat.loc[keep]
                        fig_occ, ax_occ = plt.subplots(figsize=(8.5, max(4.5, 0.28 * len(ratio_top))))
                        sns.heatmap(ratio_top.fillna(0), cmap="vlag", center=0, ax=ax_occ, cbar_kws={"label": "log2 glyco signal - log2 protein signal", "shrink": 0.65})
                        ax_occ.set_ylabel("")
                        ax_occ.set_title("Scale-aware relative glyco-protein signal heatmap", pad=12)
                        plt.tight_layout()
                        show_figure(fig_occ)
                        add_plot_download_buttons(fig_occ, "relative_ratio_heatmap")
                        ratio_stats = build_ratio_consistency_table(ratio_mat)
                        help_popover(
                            "Positive values indicate relatively stronger glyco signal than protein signal for that gene/channel. "
                            "This is not glycan occupancy; it is a relative signal ratio after filtering likely non-glycopeptide rows where annotations permit.", label="How to read this plot"
                        )
                        with st.expander("Per-gene sample consistency table", expanded=False):
                            st.dataframe(ratio_stats, width="stretch", hide_index=True)
                            add_dataframe_download_buttons(ratio_stats, "relative_ratio_consistency_table", key_suffix="ratio_heatmap_consistency")

                elif vis_choice == "Ratio Consistency Dot Plot":
                    ratio_mat = build_global_ratio_matrix(
                        merged_gene, glyco_df, prot_df, g_int_cols, p_int_cols,
                        min_intensity=min_intensity_ratio, median_center=median_center_ratio, glycopeptide_only=True
                    )
                    ratio_stats = build_ratio_consistency_table(ratio_mat)
                    if ratio_stats.empty:
                        st.info("No matched channel/sample ratio data are available for consistency analysis.")
                    else:
                        ratio_stats = ratio_stats.merge(merged_gene[["Gene", "Status"]], on="Gene", how="left")
                        plot_df = ratio_stats.dropna(subset=["mean_log2Ratio", "sample_direction_consistency"]).copy()
                        fig_rc = px.scatter(
                            plot_df,
                            x="mean_log2Ratio",
                            y="sample_direction_consistency",
                            color="Status",
                            size="n_samples",
                            hover_data=["Gene", "n_up_samples", "n_down_samples", "sd_log2Ratio", "cv_abs_log2Ratio"],
                            labels={
                                "mean_log2Ratio": "Mean log2 glyco signal - log2 protein signal",
                                "sample_direction_consistency": "Per-sample direction consistency",
                            },
                            color_discrete_map=cmap,
                            height=560,
                        )
                        fig_rc.add_vline(x=0, line_dash="dash", line_color="gray")
                        fig_rc.add_hline(y=0.5, line_dash="dot", line_color="gray")
                        fig_rc.update_layout(plot_bgcolor="white", paper_bgcolor="white")
                        show_plot(
                            fig_rc, "ratio_consistency_dotplot",
                            help=dict(
                                what_it_shows="Whether each protein's glyco-to-protein ratio "
                                              "moved the same way in every sample, or only on "
                                              "average.",
                                how_it_is_made=[
                                    "Within each sample, the protein signal is divided out of "
                                    "the glyco signal, in log space.",
                                    "The horizontal axis is the mean of those per-sample values.",
                                    "The vertical axis is the share of samples agreeing on the "
                                    "direction, so it runs from 0.5 to 1.",
                                ],
                                formula="per sample:  r = log2(glyco) - log2(protein)\n\n"
                                        "x = mean(r over samples)\n"
                                        "y = max(samples up, samples down)\n"
                                        "    / (samples up + samples down)",
                                read_it_as="Top left and top right are proteins where every "
                                           "sample agreed. Anything near 0.5 is a mean built "
                                           "from samples pointing both ways.",
                                caveat="With few samples, perfect consistency is easy to reach "
                                       "by chance: four samples all agreeing happens one time "
                                       "in eight.",
                            ),
                            static_builder=lambda: figure_style.static_scatter(
                                plot_df, "mean_log2Ratio",
                                "sample_direction_consistency",
                                color="Status", size="n_samples",
                                color_map=cmap,
                                xlabel="Mean log$_2$ glyco signal - log$_2$ protein signal",
                                ylabel="Per-sample direction consistency",
                                legend_title="Status",
                                vlines=(0,), hlines=(0.5,)),
                        )
                        help_popover("This view flags genes where the average ratio hides sample disagreement. Values near 0.5 mean samples split between up and down.", label="How to read this plot")
                        st.dataframe(ratio_stats.sort_values(["sample_direction_consistency", "sd_log2Ratio"], ascending=[True, False]), width="stretch", hide_index=True)
                        add_dataframe_download_buttons(ratio_stats, "ratio_consistency_table", key_suffix="ratio_consistency")

                elif vis_choice == "Protein/Gene Set Enrichment":
                    st.markdown("#### Simple protein/gene-set enrichment")
                    help_popover("Upload a GMT file or a two-column CSV/TSV where column 1 is pathway/gene-set name and column 2 is gene symbol. Uses Fisher's exact test against genes present in the integrated table.", label="File format")
                    gene_set_file = st.file_uploader("Gene set file (.gmt, .csv, .tsv, .txt)", type=["gmt", "csv", "tsv", "txt"], key="gpi_gene_set_file")
                    enrich_class = st.selectbox(
                        "Protein/gene IDs to test",
                        ["Discordant proteins", "Glycosylation-specific proteins", "Protein-specific proteins", "Concordant proteins", "All significant protein/gene IDs"],
                        key="gpi_enrich_class",
                    )
                    background = set(merged_gene["Gene"].dropna().astype(str).str.upper())
                    if enrich_class == "Discordant proteins":
                        selected = set(merged_gene.loc[merged_gene["Biological_Interpretation"].str.contains("Discordant", na=False), "Gene"].dropna().astype(str).str.upper())
                    elif enrich_class == "Glycosylation-specific proteins":
                        selected = set(merged_gene.loc[merged_gene["Biological_Interpretation"].str.contains("Glycosylation-specific", na=False), "Gene"].dropna().astype(str).str.upper())
                    elif enrich_class == "Protein-specific proteins":
                        selected = set(merged_gene.loc[merged_gene["Biological_Interpretation"].str.contains("Protein-only|Protein-specific", na=False), "Gene"].dropna().astype(str).str.upper())
                    elif enrich_class == "Concordant proteins":
                        selected = set(merged_gene.loc[merged_gene["Biological_Interpretation"].str.contains("Protein-abundance driven|Glyco-enriched beyond protein|Protein-dominant concordant", na=False), "Gene"].dropna().astype(str).str.upper())
                    else:
                        selected = set(merged_gene.loc[merged_gene["Biological_Interpretation"] != "Not significant", "Gene"].dropna().astype(str).str.upper())
                    gene_sets = parse_gene_set_file(gene_set_file)
                    if gene_set_file is None:
                        st.info("Upload a gene set file to run enrichment.")
                    elif not gene_sets:
                        st.warning("Could not parse any gene sets from the uploaded file.")
                    elif not selected:
                        st.info("No protein/gene IDs are available for the selected class under the current thresholds.")
                    else:
                        enrich_df = run_simple_fisher_enrichment(selected, background, gene_sets)
                        if enrich_df.empty:
                            st.info("No enriched gene sets had at least one overlapping selected gene.")
                        else:
                            st.dataframe(enrich_df.head(100), width="stretch", hide_index=True)
                            add_dataframe_download_buttons(enrich_df, "gpi_gene_set_enrichment", key_suffix="gene_set_enrichment")
                            top_plot = enrich_df.head(20).copy()
                            top_plot["neg_log10_p"] = -np.log10(top_plot["p_value"].clip(lower=1e-300))
                            fig_en = px.bar(top_plot.iloc[::-1], x="neg_log10_p", y="GeneSet", orientation="h", hover_data=["Overlap", "SetSizeInBackground", "Genes"], labels={"neg_log10_p": "-log<sub>10</sub>(p-value)", "GeneSet": "Gene set"}, height=max(420, 24 * len(top_plot)))
                            show_plot(
                                fig_en, "gpi_gene_set_enrichment",
                                help=dict(
                                    what_it_shows="Gene sets that are over-represented among "
                                                  "the proteins selected here.",
                                    how_it_is_made=[
                                        "The selected proteins are compared against each gene "
                                        "set, with the rest of the measured proteins as the "
                                        "background.",
                                        "The bar is -log10 of the p-value, so a longer bar is "
                                        "a smaller p-value.",
                                    ],
                                    formula="bar = -log10(p)",
                                    caveat="The background is the proteins that were measured, "
                                           "not every protein that exists. Glycoproteomics "
                                           "enriches for secreted and membrane proteins, so "
                                           "those terms come up easily and mean less than they "
                                           "would in a whole-proteome experiment.",
                                ),
                                static_builder=lambda: figure_style.static_bar(
                                    top_plot.iloc[::-1], "GeneSet", "neg_log10_p",
                                    horizontal=True,
                                    xlabel="-log$_{10}$(p-value)", ylabel="Gene set"),
                            )

                elif vis_choice == "Discordant Rank Plot":
                    disc = merged_gene.sort_values("Abs_Delta_log2FC", ascending=False).head(20).copy()
                    if disc.empty:
                        st.info("No proteins available.")
                    else:
                        fig_d, ax_d = plt.subplots(figsize=(8.5, max(4.5, 0.32 * len(disc))))
                        y = np.arange(len(disc))
                        ax_d.scatter(disc["log2FC_prot"], y, label="Protein", s=60)
                        ax_d.scatter(disc["log2FC_glyco"], y, label="Glyco", s=60)
                        for i, (_, row) in enumerate(disc.iterrows()):
                            ax_d.plot([row["log2FC_prot"], row["log2FC_glyco"]], [i, i], lw=1.6, color="#888")
                        ax_d.axvline(0, color="black", ls="--", lw=1)
                        ax_d.set_yticks(y)
                        ax_d.set_yticklabels(disc["Gene"])
                        ax_d.set_xlabel("log$_2$FC")
                        ax_d.set_title("Proteins ranked by glyco-protein divergence", pad=12)
                        ax_d.legend(frameon=False, fontsize=figure_style.LEGEND)
                        figure_style.clean_spines(ax_d)
                        figure_style.style_axes(ax_d)
                        plt.tight_layout()
                        show_figure(fig_d)
                        add_plot_download_buttons(fig_d, "discordant_rank_plot")

    # ---------------------------------------------------------------------
    # Module 4: Export
    # ---------------------------------------------------------------------
    if ss["show_export"]:
        report_sig = (
            current_sig, use_q, glyco_alpha, prot_alpha, glyco_lfc_thr, prot_lfc_thr, delta_thr,
            min_sig_peptides, min_glyco_consistency, g_lfc_col, p_lfc_col, g_metric_col, p_metric_col,
        )
        with st.container(border=True):
            col_info, col_action = st.columns([0.65, 0.35], gap="large")
            with col_info:
                st.markdown("#### Reproducible export bundle")
                st.markdown(
                    "<p class='subtitle-text'>The export bundle regenerates a standard report from the current thresholds and support filters.</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "- **PDF report** with standard overview figures\n"
                    "- **PNG plot assets** from the regenerated figure set\n"
                    "- **Integrated protein/gene matrix** plus standardized input tables\n"
                    "- **README** describing the ratio interpretation"
                )
            with col_action:
                if ss.get("gpi_pdf_bytes") is None:
                    if st.button("Compile PDF & ZIP Bundle", type="primary", width="stretch"):
                        with st.spinner("Generating report bundle..."):
                            figure_pack = generate_standard_figures(
                                merged_gene, glyco_df, prot_df,
                                g_int_cols, p_int_cols,
                                glyco_lfc_thr, prot_lfc_thr,
                                top_n_heatmap=40,
                                top_n_ratio=25,
                                min_intensity_ratio=min_intensity_ratio,
                                median_center_ratio=median_center_ratio,
                            )
                            pdf_b, zip_b = generate_report_bundle(merged_gene, glyco_df, prot_df, figure_pack)
                            ss["gpi_pdf_bytes"] = pdf_b
                            ss["gpi_zip_bytes"] = zip_b
                            ss["gpi_report_sig"] = report_sig
                            st.rerun()
                else:
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")
                    if ss.get("gpi_report_sig") != report_sig:
                        st.warning("Inputs or thresholds changed after this report was made. Click **Regenerate report** to update it.")
                    else:
                        st.success("Report generated successfully.")
                    b1, b2 = st.columns(2)
                    with b1:
                        add_bytes_download_button(
                            "Download PDF Report",
                            ss["gpi_pdf_bytes"],
                            f"GPI_Report_{ts}.pdf",
                            key_suffix="gpi_pdf_report",
                        )
                    with b2:
                        add_bytes_download_button(
                            "Download ZIP Bundle",
                            ss["gpi_zip_bytes"],
                            f"GPI_Report_Bundle_{ts}.zip",
                            key_suffix="gpi_zip_bundle",
                        )
                    if st.button("Regenerate report", width="stretch"):
                        ss["gpi_pdf_bytes"] = None
                        ss["gpi_zip_bytes"] = None
                        st.rerun()

    if not any([ss["show_overview"], ss["show_targeted"], ss["show_occupancy"],
                ss["show_advanced"], ss["show_export"]]):
        faq_section()



# =============================================================================
# Centralized browser-safe downloads
# =============================================================================
# RConnect cannot save directly to a user's laptop. These overrides keep all
# downloads browser-based so the browser can ask where to save when configured.
try:
    from download_utility import (
        add_download_button,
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

if __name__ == "__main__":
    main()