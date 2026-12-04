#!/usr/bin/env python3
"""
################################################################################
Total Proteome (Label-Free) Analysis Workflow
################################################################################
"""
__author__ = ("Saurabh Baheti: baheti.saurabh@mayo.edu")
import os
import io
import re
import uuid
import shutil
import subprocess
import tempfile
import sys
import numpy as np
import pandas as pd
import streamlit as st
from download_utility import help_popover  # help text behind a small button
import zipfile
import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import matplotlib.patches as mpatches
from pathlib import Path
# Global plotting configurations to guarantee no grids
# One definition of the figure defaults, applied last so that a seaborn
# style imported by another module cannot replace the font list.
import example_data  # where the bundled example files live
import figure_style
figure_style.apply_global_style()
# Optional import for better text label spacing on the static volcano plot
try:
    from adjustText import adjust_text
    HAS_ADJUST_TEXT = True
except ImportError:
    HAS_ADJUST_TEXT = False
# Optional import for ComBat Batch Correction
try:
    from neuroCombat import neuroCombat
    HAS_COMBAT = True
except ImportError:
    HAS_COMBAT = False
from io import BytesIO
from PIL import Image
from typing import List, Optional, Tuple
from scipy.stats import ttest_ind, ttest_rel, f_oneway, mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram
# Assuming you have local plotting utilities
from tp.qc_utility import * # noqa
from tp.report_utility import * # noqa
from tp.ui_utility import * # noqa
from streamlit.errors import StreamlitAPIException

# Shared Total Protein helpers used by both TMT and LFQ launchers.
import figure_style
from tp.tp_common_utility import *
# limma core (validated against R limma) and the test names shared by all apps.
from ge.diff_results_utility import (
    limma_group_test, _bh_adjust, LIMMA_T, LIMMA_F, CLASSIC_ANOVA,
    PAIRWISE_TESTS, MULTIGROUP_TESTS, TEST_HELP,
)
from figure_utils import show_figure, plot_help  # draw a figure, free it, explain it
# Safely import FAQ
try:
    from faq.faq_TP_LF import faq_section
except ImportError:
    try:
        from faq.faq_TP import faq_section
    except ImportError:
        def faq_section():
            pass
# -----------------------------------------------------------------------------
# Streamlit Setup & CSS Injection
# -----------------------------------------------------------------------------
try_set_page_config(page_title="Total Proteomics LFQ | Mayo Clinic", layout="wide")
inject_custom_css()
ss = st.session_state


def _runtime_bundle_root_lfq() -> Path:
    """Return the directory that contains bundled runtime resources."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent


def get_bundled_r_environment() -> tuple[str, dict]:
    """
    Locate Rscript and construct the environment used by the LFQ R backend.

    Search order:
      1. RSCRIPT_PATH environment override.
      2. R runtime bundled by PyInstaller under <bundle>/R.
      3. R_HOME supplied by the host environment.
      4. Rscript available on PATH.
      5. Common macOS/Linux/Windows installation locations.

    For a frozen Windows build, the function also points R at the bundled
    package library under <bundle>/R_library.
    """
    bundle_root = _runtime_bundle_root_lfq()
    bundled_library = bundle_root / "R_library"

    candidates = []

    explicit_rscript = os.environ.get("RSCRIPT_PATH")
    if explicit_rscript:
        candidates.append((Path(explicit_rscript), False))

    # PyInstaller/standalone runtime layout.
    candidates.extend([
        (bundle_root / "R" / "bin" / "Rscript.exe", True),
        (bundle_root / "R" / "bin" / "x64" / "Rscript.exe", True),
        (bundle_root / "R" / "bin" / "Rscript", True),
    ])

    # Host-provided R_HOME.
    host_r_home = os.environ.get("R_HOME")
    if host_r_home:
        host_r_home_path = Path(host_r_home)
        candidates.extend([
            (host_r_home_path / "bin" / "Rscript.exe", False),
            (host_r_home_path / "bin" / "x64" / "Rscript.exe", False),
            (host_r_home_path / "bin" / "Rscript", False),
        ])

    # Normal PATH lookup.
    path_rscript = shutil.which("Rscript") or shutil.which("Rscript.exe")
    if path_rscript:
        candidates.append((Path(path_rscript), False))

    # Common non-PATH locations.
    candidates.extend([
        (Path("/Library/Frameworks/R.framework/Resources/bin/Rscript"), False),
        (Path("/opt/homebrew/bin/Rscript"), False),
        (Path("/usr/local/bin/Rscript"), False),
        (Path("/usr/bin/Rscript"), False),
        (Path(r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe"), False),
        (Path(r"C:\Program Files\R\R-4.5.1\bin\x64\Rscript.exe"), False),
    ])

    rscript = None
    using_bundled_r = False
    for candidate, is_bundled in candidates:
        if candidate and candidate.exists():
            rscript = candidate.resolve()
            using_bundled_r = is_bundled
            break

    if rscript is None:
        raise RuntimeError(
            "Rscript was not found. For the standalone Windows build, make sure the "
            "PyInstaller bundle contains R/bin/Rscript.exe and R_library. For a normal "
            "installation, install R or set RSCRIPT_PATH/R_HOME."
        )

    env = os.environ.copy()

    # For the bundled runtime we know the R installation layout exactly.
    if using_bundled_r:
        if rscript.parent.name.lower() == "x64":
            r_home = rscript.parent.parent.parent
        else:
            r_home = rscript.parent.parent

        env["R_HOME"] = str(r_home)

        r_bin = r_home / "bin"
        r_x64 = r_bin / "x64"
        path_parts = [str(r_x64), str(r_bin), env.get("PATH", "")]
        env["PATH"] = os.pathsep.join([p for p in path_parts if p])

        if bundled_library.exists():
            # Keep the packaged project library first while R still retains its
            # base/recommended library under R_HOME.
            env["R_LIBS_USER"] = str(bundled_library)
            env["R_LIBS"] = str(bundled_library)
    else:
        # Do not infer R_HOME from /usr/bin/Rscript or similar symlinks. If the
        # host supplied R_HOME, preserve it; otherwise let R discover its own home.
        if host_r_home:
            env["R_HOME"] = str(Path(host_r_home).resolve())

        # If a packaged library happens to be present, expose it without forcing
        # a bundled R installation.
        if bundled_library.exists():
            env["R_LIBS_USER"] = str(bundled_library)
            env["R_LIBS"] = str(bundled_library)

        rscript_dir = str(rscript.parent)
        env["PATH"] = os.pathsep.join([rscript_dir, env.get("PATH", "")])

    return str(rscript), env

def _reset_all_data(clear_cache: bool = False):
    """Clear all derived data so the suite cannot run on stale state."""
    ss["global_sample_cols"] = []
    ss["global_group_samples"] = []
    ss["global_group_labels"] = []
    ss["global_n_groups"] = 2
    ss["global_control_group_idx"] = 0
    ss["global_all_groups"] = []

    ss["global_batch_samples"] = []
    ss["global_batch_labels"] = []
    ss["global_n_batches"] = 1
    ss["enable_batch_correction"] = False
    ss["batch_method_ui"] = "None"
    ss["batch_correction_applied"] = False
    ss["batch_correction_applied_method"] = "None"
    ss["batch_correction_run_signature"] = None
    ss["batch_correction_last_error"] = None

    # Clear temporary batch UI widget state so Reset Session starts clean.
    ss.pop("_enable_batch_correction_widget", None)
    ss.pop("batch_method_ui_sel", None)
    ss.pop("num_batches_ui", None)
    for _k in list(ss.keys()):
        if str(_k).startswith("batch_sel_"):
            ss.pop(_k, None)

    ss["raw_df"] = None
    ss["expr_raw"] = None
    ss["expr_normalized"] = None
    ss["expr_imputed"] = None
    ss["expr_pre_batch"] = None
    ss["expr_processed"] = None
    ss["expr_final"] = None
    ss["preprocessing_applied"] = False
    ss["preprocessing_run_signature"] = None
    ss["imputation_applied_method"] = "None"
    ss["normalization_applied_method"] = "None"
    ss["preprocessing_dirty"] = False
    ss["diff_results"] = None
    for _k in ["stat_method_label", "diff_pair_labels", "tp_preprocessing_label", "imputation_applied_engine",
               "global_sample_cols_ui"]:
        ss.pop(_k, None)
    ss["filtered_df"] = None
    ss["filtered_ready"] = False

    ss["show_overview"] = False
    ss["show_suite"] = False
    ss["show_global_select"] = False
    ss["show_report"] = False
    ss["upload_sig"] = None
    ss.pop("final_pdf_bytes", None)
    ss.pop("final_report_zip_bytes", None)
    ss.pop("final_report_timestamp", None)
    if clear_cache:
        # Reset Session: also go back to the default preprocessing settings.
        for _k in PREPROCESSING_SETTING_KEYS:
            ss.pop(_k, None)
            ss.pop("_w_" + _k, None)
        ss.pop("_lfq_r_status", None)
        try:
            st.cache_data.clear()
        except Exception:
            pass
def init_session_state_defaults():
    defaults = {
        "global_sample_cols": [],
        "global_group_samples": [],
        "global_group_labels": [],
        "global_n_groups": 2,
        "global_control_group_idx": 0,
        "global_all_groups": [],
        "global_batch_samples": [],
        "global_batch_labels": [],
        "global_n_batches": 1,
        "enable_batch_correction": False,
        "batch_method_ui": "None",
        "batch_correction_applied": False,
        "batch_correction_applied_method": "None",
        "batch_correction_run_signature": None,
        "batch_correction_last_error": None,
        "expr_raw": None,
        "expr_normalized": None,
        "expr_imputed": None,
        "expr_pre_batch": None,
        "expr_processed": None,
        "expr_final": None,
        "preprocessing_applied": False,
        "preprocessing_run_signature": None,
        "imputation_applied_method": "None",
        "normalization_applied_method": "None",
        "preprocessing_dirty": False,
        "pre_treat_zero": True,
        "pre_log2": True,
        "pre_presence_filter": True,
        "pre_presence_min_frac": 0.40,
        "pre_presence_rule": "or",
        "pre_normalization_method": "Median centering (log2)",
        "pre_imputation_family": "All methods",
        "pre_imputation_method": DEFAULT_IMPUTATION_METHOD,
        "pre_drop_contaminants": True,
        "pre_pi_width": 0.3,
        "pre_pi_downshift": 1.8,
        "pre_rf_ntree": 20,
        "show_overview": False,
        "show_suite": False,
        "show_global_select": False,
        "show_report": False,
        "filtered_ready": False
    }
    for k, v in defaults.items():
        ss.setdefault(k, v)
# -----------------------------------------------------------------------------
# Core Utilities & Preprocessing Algorithms
# -----------------------------------------------------------------------------
def df_is_nonempty(df) -> bool:
    return isinstance(df, pd.DataFrame) and not df.empty
def clean_lfq_sample(col: str) -> str:
    """Short sample name for display (the original column name is kept in the data)."""
    if col is None:
        return col
    s = str(col)
    if re.search(r"[\\/]", s):  # DIA-NN / Spectronaut: full raw-file paths as column names
        s = re.split(r"[\\/]", s.rstrip("\\/"))[-1]
        s = re.sub(r"(?i)\.(raw|d|mzml|mzxml|wiff2?|dia)$", "", s)
    s = re.sub(r"(?i)max\s*lfq\s*intensity\s*", "", s)
    s = re.sub(r"(?i)lfq\s*intensity\s*", "", s)
    s = re.sub(r"(?i)intensity\s*", "", s)
    s = re.sub(r"(?i)abundance\s*:\s*", "", s)
    s = s.replace(":", "").strip()
    return s or str(col)
def apply_batch_correction(
    df: pd.DataFrame,
    batch_list: list[list[str]],
    method: str,
    biological_groups: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Apply technical batch correction to an already preprocessed log2 matrix.

    For ComBat, biological group labels are passed as a categorical covariate so
    the biological condition is preserved while estimating technical batch effects.
    """
    out = df.copy()
    ss["batch_correction_last_error"] = None

    if method == "Median Centering":
        global_med = out.median(axis=1)
        for b_cols in batch_list:
            valid = [c for c in b_cols if c in out.columns]
            if valid:
                b_med = out[valid].median(axis=1)
                out[valid] = out[valid].sub(b_med, axis=0).add(global_med, axis=0)

    elif method == "Mean Centering":
        global_mean = out.mean(axis=1)
        for b_cols in batch_list:
            valid = [c for c in b_cols if c in out.columns]
            if valid:
                b_mean = out[valid].mean(axis=1)
                out[valid] = out[valid].sub(b_mean, axis=0).add(global_mean, axis=0)

    elif method == "Standardize (Mean + Variance)":
        global_mean = out.mean(axis=1)
        global_std = out.std(axis=1).replace(0, 1e-9)
        for b_cols in batch_list:
            valid = [c for c in b_cols if c in out.columns]
            if len(valid) > 1:
                b_mean = out[valid].mean(axis=1)
                b_std = out[valid].std(axis=1).replace(0, 1e-9)
                out[valid] = (
                    out[valid]
                    .sub(b_mean, axis=0)
                    .div(b_std, axis=0)
                    .mul(global_std, axis=0)
                    .add(global_mean, axis=0)
                )
            elif len(valid) == 1:
                b_mean = out[valid].mean(axis=1)
                out[valid] = out[valid].sub(b_mean, axis=0).add(global_mean, axis=0)

    elif method == "ComBat (Empirical Bayes)":
        if not HAS_COMBAT:
            msg = "The 'neuroCombat' package is not installed. Run `pip install neuroCombat` to use ComBat."
            ss["batch_correction_last_error"] = msg
            st.error(msg)
            return out

        sample_to_batch = {}
        for idx, b_cols in enumerate(batch_list):
            for c in b_cols:
                if c in out.columns:
                    sample_to_batch[c] = idx + 1

        valid_cols = list(sample_to_batch.keys())
        if not valid_cols:
            return out

        dat = out[valid_cols].copy()
        if dat.isna().any().any():
            msg = (
                "ComBat requires a complete matrix in this workflow. Missing values remain after "
                "imputation; choose an imputation method that completes the matrix before running ComBat."
            )
            ss["batch_correction_last_error"] = msg
            st.error(msg)
            return out

        covars_dict = {"batch": [sample_to_batch[c] for c in valid_cols]}
        categorical_cols = []
        if biological_groups:
            group_values = [biological_groups.get(c, "Unknown") for c in valid_cols]
            if len(set(group_values)) > 1:
                covars_dict["biological_group"] = group_values
                categorical_cols = ["biological_group"]

        covars = pd.DataFrame(covars_dict, index=valid_cols)

        try:
            combat_res = neuroCombat(
                dat=dat,
                covars=covars,
                batch_col="batch",
                categorical_cols=categorical_cols,
            )
            corrected_df = pd.DataFrame(combat_res["data"], index=dat.index, columns=valid_cols)
            out[valid_cols] = corrected_df
        except Exception as e:
            msg = (
                f"ComBat correction failed: {e}. Check batch sizes and whether biological group "
                "is completely confounded with batch."
            )
            ss["batch_correction_last_error"] = msg
            st.error(msg)

    return out

def filter_by_presence_rule(
    df: pd.DataFrame,
    all_samples: list[str],
    group_samples: list[list[str]],
    min_frac: float = 0.40,
    presence_rule: str = "or",
) -> pd.DataFrame:
    out = df.copy()
    all_cols = [c for c in all_samples if c in out.columns]
    if not all_cols:
        return out
    X = out[all_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    pres_all = X.gt(0)
    frac_all = pres_all.mean(axis=1)
    keep_all = frac_all >= float(min_frac)
    keep_group = pd.Series(False, index=out.index)
    for g in group_samples or []:
        gcols = [c for c in (g or []) if c in out.columns]
        if not gcols:
            continue
        pres_g = out[gcols].apply(pd.to_numeric, errors="coerce").fillna(0).gt(0)
        keep_group = keep_group | (pres_g.mean(axis=1) >= float(min_frac))
    rule = (presence_rule or "or").strip().lower()
    if rule == "all_only":
        keep = keep_all
    elif rule == "group_only":
        keep = keep_group
    elif rule == "and":
        keep = keep_all & keep_group
    else:
        keep = keep_all | keep_group
    return out.loc[keep].copy()
# -----------------------------------------------------------------------------
# Missing-value imputation
#   engine "python": runs inside this app, no R needed (works on every platform,
#                    including hosted servers without R).
#   engine "R":      NAguideR method run through naguider_impute.R (needs R and
#                    the listed package; bundled in the Windows/macOS/Docker builds).
# The method the user picks is the method that runs. Nothing is swapped silently.
# -----------------------------------------------------------------------------
IMPUTE_NONE = "None (leave missing values)"
IMPUTE_ROWMIN_FIFTH = "1/5 of protein minimum (previous default)"
DEFAULT_IMPUTATION_METHOD = IMPUTE_ROWMIN_FIFTH
BUILTIN_FAMILY = "Built-in (no R needed)"

IMPUTATION_METHODS = [
    # ---- built-in (Python) -------------------------------------------------
    {"label": IMPUTE_ROWMIN_FIFTH, "key": "rowmin_fifth", "family": "Single value", "engine": "python",
     "package": None, "speed": "Fast", "assumes": "low abundance",
     "help": "Each missing value of a protein = 1/5 of that protein's smallest measured intensity "
             "(on log2: its smallest value minus 2.32). The rule this app used before. Simple, but all "
             "filled values of a protein are identical, so a group that is fully missing gets zero spread, "
             "which can make p-values look better than they are."},
    {"label": "Perseus imputation (PI)", "key": "pi", "family": "Single value", "engine": "python",
     "package": None, "speed": "Fast", "assumes": "low abundance",
     "help": "Perseus default. Random values from a narrow normal distribution placed at the low end of each "
             "sample (width 0.3 SD, shifted down 1.8 SD). Common choice for MaxQuant/FragPipe LFQ data."},
    {"label": "Stochastic minimum (MinProb)", "key": "minprob", "family": "Single value", "engine": "python",
     "package": None, "speed": "Fast", "assumes": "low abundance",
     "help": "Random values around each sample's 1% lowest intensity, with the typical protein spread as noise "
             "(imputeLCMD MinProb, q = 0.01)."},
    {"label": "Deterministic minimum (MinDet)", "key": "mindet", "family": "Single value", "engine": "python",
     "package": None, "speed": "Fast", "assumes": "low abundance",
     "help": "Each sample's 1% lowest intensity, no noise (imputeLCMD MinDet, q = 0.01)."},
    {"label": "Row median", "key": "rowmedian", "family": "Single value", "engine": "python",
     "package": None, "speed": "Fast", "assumes": "random",
     "help": "The protein's median over all samples. Pulls groups together, so it hides real differences "
             "when a protein is missing in one group."},
    {"label": "Column median", "key": "colmedian", "family": "Single value", "engine": "python",
     "package": None, "speed": "Fast", "assumes": "random",
     "help": "The sample's median intensity. Puts missing values in the middle of the distribution; "
             "not recommended for differential analysis."},
    {"label": "Minimum", "key": "minimum", "family": "Single value", "engine": "python",
     "package": None, "speed": "Fast", "assumes": "low abundance",
     "help": "The single smallest value of the whole matrix."},
    {"label": "Zero", "key": "zero", "family": "Single value", "engine": "python",
     "package": None, "speed": "Fast", "assumes": "-",
     "help": "Fills 0 (on log2 this means intensity 1). For comparison only: creates very large artificial fold changes."},
    # ---- NAguideR methods through R ----------------------------------------
    {"label": "Singular value decomposition (SVD)", "key": "svdmethod", "family": "Global structure", "engine": "R", "package": "pcaMethods", "speed": "Medium", "assumes": "random",
     "help": "Fills values from the main patterns (components) of the whole matrix."},
    {"label": "Maximum likelihood estimation (MLE)", "key": "mle", "family": "Global structure", "engine": "R", "package": "norm", "speed": "Medium", "assumes": "random",
     "help": "EM algorithm under a multivariate normal model. Can be slow or unstable with many proteins."},
    {"label": "Sequential imputation (ImpSeq)", "key": "impseq", "family": "Global structure", "engine": "R", "package": "rrcovNA", "speed": "Medium", "assumes": "random",
     "help": "Sequential imputation (rrcovNA)."},
    {"label": "Robust sequential imputation (ImpSeqRob)", "key": "impseqrob", "family": "Global structure", "engine": "R", "package": "rrcovNA", "speed": "Medium", "assumes": "random",
     "help": "Outlier-robust version of ImpSeq."},
    {"label": "Bayesian PCA (BPCA)", "key": "bpca", "family": "Global structure", "engine": "R", "package": "pcaMethods", "speed": "Slow", "assumes": "random",
     "help": "Bayesian PCA. Often among the most accurate for randomly missing values."},
    {"label": "K-nearest neighbor (KNN)", "key": "knnmethod", "family": "Local similarity", "engine": "R", "package": "impute", "speed": "Medium", "assumes": "random",
     "help": "Average of the 10 most similar proteins (impute::impute.knn)."},
    {"label": "Sequential KNN (Seq-KNN)", "key": "seqknn", "family": "Local similarity", "engine": "R", "package": "SeqKnn", "speed": "Medium", "assumes": "random",
     "help": "KNN that fills the least-missing proteins first and reuses them."},
    {"label": "Quantile regression (QRILC)", "key": "qrilc", "family": "Local similarity", "engine": "R", "package": "imputeLCMD", "speed": "Medium", "assumes": "low abundance",
     "help": "Random values from a truncated distribution fitted to the low end of each sample (left-censored)."},
    {"label": "Local least squares (LLS)", "key": "lls", "family": "Local similarity", "engine": "R", "package": "pcaMethods", "speed": "Medium", "assumes": "random",
     "help": "Regression on the most similar proteins."},
    {"label": "Glmnet ridge regression (GRR)", "key": "grr", "family": "Local similarity", "engine": "R", "package": "DreamAI", "speed": "Medium", "assumes": "random",
     "help": "Ridge-regression imputation (DreamAI)."},
    {"label": "MICE Bayesian linear regression (mice-norm)", "key": "mice-norm", "family": "Local similarity", "engine": "R", "package": "mice", "speed": "Slow", "assumes": "random",
     "help": "Multiple imputation (5 sets, averaged)."},
    {"label": "Truncation KNN (trKNN)", "key": "trknn", "family": "Local similarity", "engine": "R", "package": "NAguideR", "speed": "Slow", "assumes": "both",
     "help": "KNN with a truncated-normal distance that accounts for low-abundance missingness."},
    {"label": "Iterative robust model (IRM)", "key": "irm", "family": "Local similarity", "engine": "R", "package": "VIM", "speed": "Slow", "assumes": "random",
     "help": "Iterative robust regression (VIM::irmi)."},
    {"label": "Generalized Mass Spectrum (GMS)", "key": "gms", "family": "Local similarity", "engine": "R", "package": "GMSimpute", "speed": "Slow", "assumes": "both",
     "help": "Lasso-based method designed for mass-spectrometry data."},
    {"label": "MICE classification/regression trees (mice-cart)", "key": "mice-cart", "family": "Local similarity", "engine": "R", "package": "mice", "speed": "Slow", "assumes": "random",
     "help": "Multiple imputation with regression trees."},
    {"label": "Random forest (RF)", "key": "rf", "family": "Local similarity", "engine": "R", "package": "missForest", "speed": "Slow", "assumes": "random",
     "help": "missForest. Accurate for random missingness, but slow on large matrices."},
]
IMPUTATION_BY_LABEL = {m["label"]: m for m in IMPUTATION_METHODS}
# R-only methods (kept under the old name used by the R bridge helpers).
NAGUIDER_METHODS = [m for m in IMPUTATION_METHODS if m["engine"] == "R"]
NAGUIDER_BY_LABEL = {m["label"]: m for m in NAGUIDER_METHODS}


def imputation_engine_text(label: str) -> str:
    """Short, honest description of where a method runs."""
    if not label or label == IMPUTE_NONE:
        return "no imputation"
    m = IMPUTATION_BY_LABEL.get(label)
    if m is None:
        return "unknown"
    if m["engine"] == "python":
        return "built-in (no R needed)"
    return f"R / NAguideR, package {m['package']}" if m.get("package") else "R / NAguideR"


def _offset_to_normalized(transformed: pd.DataFrame, normalized: pd.DataFrame) -> pd.Series:
    """Per-sample shift that normalization applied (normalization here is a pure shift per sample)."""
    offsets = {}
    for col in normalized.columns:
        obs = transformed[col].notna() & normalized[col].notna()
        offsets[col] = float((normalized.loc[obs, col] - transformed.loc[obs, col]).median()) if obs.any() else 0.0
    return pd.Series(offsets)


def impute_builtin_lfq(
    normalized: pd.DataFrame,
    method_label: str,
    transformed: Optional[pd.DataFrame] = None,
    log2_scale: bool = True,
    pi_width: float = 0.3,
    pi_downshift: float = 1.8,
    q: float = 0.01,
    seed: int = 1234,
) -> pd.DataFrame:
    """Built-in imputation methods (no R).

    `normalized` is the matrix that gets imputed (log2 and normalized when those steps are on).
    `transformed` is the same matrix before normalization; it is only used by the 1/5-minimum
    rule, which is defined on the protein's own measured intensities.
    Formulas follow NAguideR / imputeLCMD / Perseus. The random methods (PI, MinProb) use a fixed
    seed, so a re-run gives the same numbers (they will not equal R's random numbers).
    """
    method = IMPUTATION_BY_LABEL.get(method_label)
    if method is None or method["engine"] != "python":
        raise ValueError(f"'{method_label}' is not a built-in imputation method.")
    key = method["key"]
    X = normalized.copy().astype(float)
    miss = X.isna()
    if not miss.to_numpy().any():
        return X
    rng = np.random.default_rng(seed)

    if key == "rowmin_fifth":
        base = (transformed if transformed is not None else X).astype(float)
        if log2_scale:
            fill = base.min(axis=1, skipna=True) + np.log2(0.2)
            offsets = _offset_to_normalized(base, X) if transformed is not None else pd.Series(0.0, index=X.columns)
            for col in X.columns:
                X.loc[miss[col], col] = (fill + offsets[col])[miss[col]]
        else:
            fill = base.where(base > 0).min(axis=1, skipna=True) * 0.2
            for col in X.columns:
                X.loc[miss[col], col] = fill[miss[col]]

    elif key == "zero":
        X = X.fillna(0.0)

    elif key == "minimum":
        minval = np.nanmin(X.to_numpy())
        if not np.isfinite(minval):
            raise ValueError("Minimum imputation failed: the matrix has no measured values.")
        X = X.fillna(minval)

    elif key == "colmedian":
        X = X.fillna(X.median(axis=0, skipna=True))

    elif key == "rowmedian":
        X = X.T.fillna(X.median(axis=1, skipna=True)).T

    elif key in ("mindet", "minprob"):
        low = X.quantile(q, axis=0, interpolation="linear")
        if key == "mindet":
            X = X.fillna(low)
        else:
            frac_obs = X.notna().mean(axis=1)
            prot_sd = X.loc[frac_obs > 0.5].std(axis=1, ddof=1)
            sd_temp = float(np.nanmedian(prot_sd.to_numpy())) if prot_sd.notna().any() else np.nan
            if not np.isfinite(sd_temp):
                raise ValueError("MinProb needs proteins measured in more than half of the samples to estimate the noise level.")
            for col in X.columns:
                draws = rng.normal(loc=float(low[col]), scale=sd_temp, size=len(X))
                X.loc[miss[col], col] = draws[miss[col].to_numpy()]

    elif key == "pi":
        for col in X.columns:
            n_miss = int(miss[col].sum())
            if not n_miss:
                continue
            obs = X.loc[~miss[col], col]
            if len(obs) < 2 or not np.isfinite(obs.std(ddof=1)):
                raise ValueError(f"Perseus imputation needs at least two measured values in sample '{col}'.")
            sd = float(obs.std(ddof=1))
            X.loc[miss[col], col] = rng.normal(loc=float(obs.mean()) - pi_downshift * sd, scale=pi_width * sd, size=n_miss)
    else:
        raise ValueError(f"Unsupported built-in method: {method_label}")

    return X


def missingness_profile_lfq(raw: pd.DataFrame, n_bins: int = 5) -> Optional[pd.DataFrame]:
    """% missing per intensity bin (proteins sorted by mean measured log2 intensity).

    If low-intensity proteins are missing much more often, missing values mostly mean
    'below detection' (MNAR) and low-end methods fit; if the bars are flat, missing
    values look random (MAR) and similarity methods (KNN, BPCA, ...) fit better.
    """
    X = raw.apply(pd.to_numeric, errors="coerce")
    X = X.where(X > 0)
    mean_log = np.log2(X).mean(axis=1, skipna=True)
    frac_missing = X.isna().mean(axis=1)
    ok = mean_log.notna()
    if ok.sum() < n_bins * 5 or frac_missing.sum() == 0:
        return None
    bins = pd.qcut(mean_log[ok].rank(method="first"), n_bins, labels=False)
    prof = frac_missing[ok].groupby(bins).mean() * 100
    names = ["Lowest 20%", "20-40%", "40-60%", "60-80%", "Highest 20%"] if n_bins == 5 else [f"Bin {i+1}" for i in range(n_bins)]
    return pd.DataFrame({"Intensity group": names, "% missing": prof.to_numpy()})


def missingness_verdict_lfq(profile: Optional[pd.DataFrame]) -> str:
    if profile is None or profile.empty:
        return ""
    low, high = float(profile["% missing"].iloc[0]), float(profile["% missing"].iloc[-1])
    if low >= max(2.0 * high, high + 10):
        return (f"Missing values are much more common in low-intensity proteins ({low:.0f}% vs {high:.0f}% in the "
                "brightest 20%). They mostly mean 'below detection', so a low-end method fits: Perseus (PI), MinProb, "
                "MinDet, QRILC or the 1/5 minimum rule.")
    return (f"Missingness is fairly even across intensity ({low:.0f}% in the lowest vs {high:.0f}% in the highest 20%). "
            "Missing values look closer to random, so a similarity method (KNN, BPCA, SVD, RF; needs R) or no "
            "imputation with limma is reasonable.")


def normalize_lfq_log2(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Normalize a log2 LFQ matrix while preserving missing values."""
    out = df.copy().astype(float)
    if not method or method == "None":
        return out

    if method == "Median centering (log2)":
        centers = out.median(axis=0, skipna=True)
        target = float(np.nanmedian(centers.to_numpy(dtype=float)))
        return out.subtract(centers, axis=1).add(target)

    if method == "Mean centering (log2)":
        centers = out.mean(axis=0, skipna=True)
        target = float(np.nanmean(centers.to_numpy(dtype=float)))
        return out.subtract(centers, axis=1).add(target)

    raise ValueError(f"Unsupported normalization method: {method}")


def _find_rscript_lfq() -> Optional[str]:
    """Return the Rscript executable used by the LFQ backend."""
    try:
        rscript, _ = get_bundled_r_environment()
        return rscript
    except Exception:
        return None


def _find_naguider_bridge_script_lfq() -> Optional[Path]:
    """Locate naguider_impute.R in source, deployed, or frozen-app layouts."""
    bundle_root = _runtime_bundle_root_lfq()
    source_root = Path(__file__).resolve().parent

    candidates = [
        bundle_root / "naguider_impute.R",
        bundle_root / "assets" / "r" / "naguider_impute.R",
        source_root / "naguider_impute.R",
        source_root / "assets" / "r" / "naguider_impute.R",
        Path.cwd() / "naguider_impute.R",
        Path.cwd() / "assets" / "r" / "naguider_impute.R",
    ]

    seen = set()
    for candidate in candidates:
        candidate = Path(candidate)
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate.resolve()
    return None


def check_naguider_r_environment_lfq(
    method_label: Optional[str] = None,
) -> tuple[bool, str]:
    """Check Rscript, the bridge script, and the R package required by a method."""
    try:
        rscript, r_env = get_bundled_r_environment()
    except Exception as e:
        return False, str(e)

    bridge = _find_naguider_bridge_script_lfq()
    if bridge is None:
        return (
            False,
            "naguider_impute.R was not found. The standalone build must bundle it "
            "at the application root (PyInstaller --add-data).",
        )

    method = NAGUIDER_BY_LABEL.get(method_label or "")
    pkgs = []
    if method and method.get("package"):
        pkgs.append(method["package"])
    if method and method.get("key") == "trknn" and "NAguideR" not in pkgs:
        pkgs.append("NAguideR")

    checks = [
        'cat("R_VERSION=", as.character(getRversion()), "\\n", sep="")',
        'cat("R_HOME=", R.home(), "\\n", sep="")',
        'cat("R_LIBS=", paste(.libPaths(), collapse="|"), "\\n", sep="")',
    ]
    checks.extend(
        [
            f'if (!requireNamespace("{p}", quietly=TRUE)) stop("MISSING:{p}")'
            for p in pkgs
        ]
    )
    r_expr = "; ".join(checks)

    try:
        res = subprocess.run(
            [rscript, "--vanilla", "-e", r_expr],
            capture_output=True,
            text=True,
            timeout=90,
            env=r_env,
        )
    except Exception as e:
        return False, f"Could not start Rscript: {e}"

    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "Unknown R error").strip()
        return False, (
            "R is available, but the selected NAguideR method is not ready: "
            + detail[-2500:]
        )

    stdout = (res.stdout or "").strip().replace("\n", " | ")
    pkg_text = ", ".join(pkgs) if pkgs else "base R only"
    return True, (
        f"R backend ready ({pkg_text}). Rscript: {rscript}. "
        f"Bridge: {bridge}. {stdout}"
    )


def run_naguider_imputation_lfq(
    df: pd.DataFrame,
    method_label: str,
    pi_width: float = 0.3,
    pi_downshift: float = 1.8,
    rf_ntree: int = 20,
) -> pd.DataFrame:
    """Run one of NAguideR's 23 imputation methods through an Rscript subprocess."""
    if method_label == "None (leave missing values)":
        return df.copy()

    method = NAGUIDER_BY_LABEL.get(method_label)
    if method is None:
        raise ValueError(f"Unknown NAguideR method: {method_label}")

    try:
        rscript, r_env = get_bundled_r_environment()
    except Exception as e:
        raise RuntimeError(str(e)) from e

    bridge = _find_naguider_bridge_script_lfq()
    if bridge is None:
        raise RuntimeError(
            "naguider_impute.R was not found. In the standalone build, bundle it with "
            "`--add-data \"$ROOT\\naguider_impute.R;.\"`."
        )

    work = df.copy().astype(float)

    with tempfile.TemporaryDirectory(prefix="lfq_naguider_") as tmpdir:
        in_path = Path(tmpdir) / "input.tsv"
        out_path = Path(tmpdir) / "output.tsv"

        work.to_csv(
            in_path,
            sep="\t",
            index=True,
            index_label="RowID",
            na_rep="NA",
        )

        cmd = [
            rscript,
            "--vanilla",
            str(bridge),
            str(in_path),
            str(out_path),
            method["key"],
            str(float(pi_width)),
            str(float(pi_downshift)),
            str(int(rf_ntree)),
        ]

        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600,
                env=r_env,
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"NAguideR method '{method_label}' exceeded the 60-minute timeout."
            ) from e
        except Exception as e:
            raise RuntimeError(f"Could not launch the NAguideR R backend: {e}") from e

        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "Unknown R error").strip()
            raise RuntimeError(
                f"NAguideR method '{method_label}' failed.\n{detail[-4000:]}"
            )

        if not out_path.exists():
            raise RuntimeError(
                "R completed without creating the imputed output matrix."
            )

        out = pd.read_csv(out_path, sep="\t", index_col=0)
        out.index = out.index.astype(str)
        expected_index = work.index.astype(str)
        out = out.reindex(index=expected_index, columns=work.columns)
        out.index = work.index
        out = out.apply(pd.to_numeric, errors="coerce")

    if out.shape != work.shape:
        raise RuntimeError(
            f"Imputed matrix shape changed from {work.shape} to {out.shape}."
        )

    return out

def r_backend_available_lfq() -> tuple[bool, str]:
    """Quick check (no R process started): is Rscript there, and is the bridge script bundled?"""
    try:
        rscript, _ = get_bundled_r_environment()
    except Exception:
        return False, "Rscript was not found on this computer or server"
    if _find_naguider_bridge_script_lfq() is None:
        return False, "naguider_impute.R is missing from the app folder"
    return True, f"Rscript: {rscript}"


def r_method_status_lfq(method_label: str, refresh: bool = False) -> tuple[bool, str]:
    """Check that R can load the package a method needs. Cached per session (starting R takes a second)."""
    cache = ss.setdefault("_lfq_r_status", {})
    if refresh or method_label not in cache:
        cache[method_label] = check_naguider_r_environment_lfq(method_label)
    return cache[method_label]


# -----------------------------------------------------------------------------
# Settings that survive the panel being closed
# -----------------------------------------------------------------------------
# Streamlit deletes a widget's value when the widget is not drawn in a run (for
# example while another panel is open). The value is therefore kept under a
# permanent key, and each widget gets its own key seeded from it.
def _pw(perm_key: str, default, options: Optional[list] = None) -> str:
    wkey = "_w_" + perm_key
    value = ss.get(wkey, ss.get(perm_key, default))
    if options is not None and value not in options:
        value = default if default in options else options[0]
    # Assigned on every run, before the widget is drawn: when the option list
    # changes (for example the method filter), Streamlit treats the selectbox as a
    # new widget and would otherwise reset it to the first option ("None").
    ss[wkey] = value
    return wkey


def _setting(perm_key: str, default):
    """Current value of a setting, including a change the user just made in its widget."""
    return ss.get("_w_" + perm_key, ss.get(perm_key, default))


PREPROCESSING_SETTING_KEYS = [
    "pre_drop_contaminants", "pre_treat_zero", "pre_presence_filter", "pre_presence_min_frac",
    "pre_presence_rule", "pre_log2", "pre_normalization_method", "pre_imputation_family",
    "pre_imputation_method", "pre_pi_width", "pre_pi_downshift", "pre_rf_ntree",
]


# -----------------------------------------------------------------------------
# Input helpers
# -----------------------------------------------------------------------------
def detect_contaminants_lf(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Rows flagged as contaminant/decoy by MaxQuant ('+' columns, CON__/REV__) or FragPipe (contam_/rev_)."""
    mask = pd.Series(False, index=df.index)
    parts = []
    for col in ["Reverse", "Potential contaminant", "Contaminant", "Only identified by site"]:
        if col in df.columns:
            m = df[col].astype(str).str.strip().eq("+")
            if m.any():
                parts.append(f"{col} = + ({int(m.sum())})")
                mask |= m
    id_col = next((c for c in ["Protein IDs", "Majority protein IDs", "Protein ID", "Protein", "Accession",
                               "Protein.Group", "Protein.IDs", "Protein.Ids"] if c in df.columns), None)
    if id_col:
        lead = df[id_col].astype(str).str.split(";").str[0].str.strip()
        m = lead.str.match(r"(?i)(CON__|REV__|contam_|rev_)")
        if m.any():
            parts.append(f"{id_col} starts with CON__/REV__/contam_/rev_ ({int(m.sum())})")
            mask |= m
    return mask, "; ".join(parts)


def suggest_default_lfq_samples(numeric_cols: list) -> list:
    """Pre-select the LFQ columns when the table also has raw-intensity or other numeric columns."""
    for pattern in [r"(?i)max\s*lfq\s*intensity", r"(?i)^lfq\s*intensity"]:
        hits = [c for c in numeric_cols if re.search(pattern, str(c))]
        if len(hits) >= 2:
            return hits
    return list(numeric_cols)


def describe_preprocessing_lf(drop_contam, n_contam, pre_zero, presence, removed_n, pre_log2,
                              normalization, imputation, missing_before, missing_after, n_proteins) -> str:
    """Plain ASCII summary of the matrix used for statistics (also printed in the PDF report)."""
    parts = []
    if n_contam:
        parts.append(f"{n_contam} contaminant/decoy rows removed" if drop_contam else "contaminants kept")
    parts.append("0 = missing" if pre_zero else "0 kept as a value")
    if presence:
        frac, rule = presence
        rule_txt = {"or": "all samples OR one group", "all_only": "all samples", "group_only": "one group",
                    "and": "all samples AND one group"}.get(rule, rule)
        parts.append(f"presence >= {frac:.0%} ({rule_txt}), {removed_n} proteins removed")
    else:
        parts.append("no presence filter")
    parts.append("log2" if pre_log2 else "no log2")
    if pre_log2:
        parts.append(f"normalization: {normalization}")
    parts.append(f"imputation: {imputation} [{imputation_engine_text(imputation)}], "
                 f"missing values {missing_before} -> {missing_after}")
    parts.append(f"{n_proteins} proteins")
    return "; ".join(parts)


def _group_map_pretty_lfq(pretty_labels: dict) -> dict:
    """Map pretty sample names to biological group labels for ComBat preservation."""
    mapping = {}
    for label, cols in zip(ss.get("global_group_labels", []), ss.get("global_group_samples", [])):
        for col in cols:
            mapping[pretty_labels.get(col, col)] = label
    return mapping

# -----------------------------------------------------------------------------
# Differential Engine
# -----------------------------------------------------------------------------
LF_TEST_HELP = dict(TEST_HELP)
LF_TEST_HELP.update({
    "Student's t-test (Independent, Equal Variance)":
        "Classic two-sample t-test on the final log2 matrix. Assumes both groups have a similar spread.",
    "Welch's t-test (Independent, Unequal Variance)":
        "t-test on the final log2 matrix that does not assume equal spread. Safer than Student's when one group is more variable.",
    CLASSIC_ANOVA:
        "One-way ANOVA on the final log2 matrix: does any of the three groups differ?",
    LIMMA_T:
        "Recommended with few replicates (3-6 per group). Borrows variance information from all proteins "
        "(empirical Bayes) and uses only measured values when some are missing. log2FC = mean log2(test) "
        "- mean log2(reference), the same definition as the t-tests.",
    LIMMA_F:
        "limma's version of ANOVA, with empirical Bayes variances. The p/q-value says whether any group "
        "differs. The table also gives log2FC and q-value for every pair of groups.",
})

_LF_META = ["RowID", "GeneID", "Genes", "Description", "Accession", "Master Protein Accessions"]


def _lf_values(df: pd.DataFrame, cols: list) -> np.ndarray:
    """Final matrix is already log2 (statistics refuse to run without log2), so use it as is."""
    vals = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(vals), vals, np.nan)


def _sort_pairwise(out: pd.DataFrame) -> pd.DataFrame:
    out["Regulation"] = "Not Significant"
    out.loc[(out["q-value"] < 0.05) & (out["log2FC"] > 1), "Regulation"] = "Upregulated"
    out.loc[(out["q-value"] < 0.05) & (out["log2FC"] < -1), "Regulation"] = "Downregulated"
    out["__reg_sort__"] = out["Regulation"].map({"Upregulated": 0, "Downregulated": 1, "Not Significant": 2}).fillna(3)
    return out.sort_values(by=["__reg_sort__", "q-value"], ascending=[True, True], na_position="last").drop(columns="__reg_sort__")


def compute_diffexp_limma_lf(df, groups, labels, control_idx, test_idx, use_all_groups=True) -> pd.DataFrame:
    """limma moderated t-test (test vs control) on the final log2 LFQ matrix."""
    keep = [i for i, g in enumerate(groups) if g] if use_all_groups else [control_idx, test_idx]
    cols, gvec = [], []
    for k, gi in enumerate(keep):
        for c in groups[gi]:
            cols.append(c)
            gvec.append(k)
    C = np.zeros((len(keep), 1))
    C[keep.index(test_idx), 0] = 1.0
    C[keep.index(control_idx), 0] = -1.0
    res = limma_group_test(_lf_values(df, cols), np.array(gvec), C)

    out = df.copy()
    ctrl, test = list(groups[control_idx]), list(groups[test_idx])
    c_lab, t_lab = labels[control_idx], labels[test_idx]
    out[c_lab] = out[ctrl].mean(axis=1)
    out[t_lab] = out[test].mean(axis=1)
    out["log2FC"] = res["logFC"][:, 0]
    out["AveExpr"] = res["AveExpr"]
    out["t"] = res["t"][:, 0]
    out["p-value"] = res["p"][:, 0]
    out["q-value"] = _bh_adjust(out["p-value"].to_numpy())
    out = _sort_pairwise(out)
    keep_cols = [c for c in _LF_META if c in out.columns] + [
        c_lab, t_lab, "log2FC", "AveExpr", "t", "p-value", "q-value", "Regulation"
    ] + list(dict.fromkeys(ctrl + test))
    return out[keep_cols]


def compute_diffexp_limma_f_lf(df, groups, labels, control_idx=0) -> pd.DataFrame:
    """limma moderated F-test across all groups, plus every pairwise contrast."""
    keep = [i for i, g in enumerate(groups) if g]
    if control_idx not in keep:
        control_idx = keep[0]
    cols, gvec = [], []
    for k, gi in enumerate(keep):
        for c in groups[gi]:
            cols.append(c)
            gvec.append(k)
    others = [gi for gi in keep if gi != control_idx]
    pairs = [(gi, control_idx) for gi in others]
    pairs += [(others[b], others[a]) for a in range(len(others)) for b in range(a + 1, len(others))]

    def _cm(pair_list):
        C = np.zeros((len(keep), len(pair_list)))
        for k, (num, den) in enumerate(pair_list):
            C[keep.index(num), k] = 1.0
            C[keep.index(den), k] = -1.0
        return C

    Y = _lf_values(df, cols)
    gvec = np.array(gvec)
    # Overall F from the non-redundant contrasts (as limma topTableF); pairs computed separately.
    res = limma_group_test(Y, gvec, _cm(pairs[:len(others)]))
    res_pairs = limma_group_test(Y, gvec, _cm(pairs))

    out = df.copy()
    for gi in keep:
        out[labels[gi]] = out[list(groups[gi])].mean(axis=1)
    out["AveExpr"] = res["AveExpr"]
    out["F"] = res["F"]
    out["p-value"] = res["F_p"]
    out["q-value"] = _bh_adjust(out["p-value"].to_numpy())
    out["Regulation"] = np.where(out["q-value"] < 0.05, "Significant", "Not Significant")
    contrast_cols = []
    for k, (num, den) in enumerate(pairs):
        name = f"{labels[num]} vs {labels[den]}"
        out[f"log2FC ({name})"] = res_pairs["logFC"][:, k]
        out[f"q-value ({name})"] = _bh_adjust(res_pairs["p"][:, k])
        contrast_cols += [f"log2FC ({name})", f"q-value ({name})"]
    keep_cols = [c for c in _LF_META if c in out.columns] + [labels[gi] for gi in keep] + [
        "AveExpr", "F", "p-value", "q-value", "Regulation"
    ] + contrast_cols + list(dict.fromkeys(cols))
    return out.sort_values("q-value", na_position="last")[keep_cols]


def compute_diffexp_tp_lf(
    df: pd.DataFrame,
    control_cols: list[str],
    test_cols: list[str],
    control_label: str = "Control",
    test_label: str = "Test",
    test_type: str = "Welch's t-test (Independent, Unequal Variance)",
    min_n_per_group: int = 2,
) -> pd.DataFrame:
    """Classical pairwise tests on the final log2 matrix.

    Filtering, normalization, imputation and batch correction are done once in the
    preprocessing step; this function only tests. (Older versions could re-impute and
    re-batch-correct here on the wrong scale; that code was removed.)
    """
    df = df.copy()
    ctrl = [c for c in control_cols if c in df.columns]
    test = [c for c in test_cols if c in df.columns]
    all_cols = list(dict.fromkeys(ctrl + test))
    if not ctrl or not test:
        raise ValueError("Need at least 1 valid sample column in both control and test groups.")
    for c in all_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df[control_label] = df[ctrl].mean(axis=1)
    df[test_label] = df[test].mean(axis=1)
    # Values are log2, so log2 fold-change = difference of group mean log2 abundances.
    df["log2FC"] = df[test_label] - df[control_label]

    is_paired = "Paired" in test_type or "Wilcoxon" in test_type
    if is_paired and len(ctrl) != len(test):
        raise ValueError(f"{test_type} needs the same number of samples in both groups, matched in order.")
    pvals = []
    for v1_raw, v2_raw in zip(df[ctrl].to_numpy(dtype=float), df[test].to_numpy(dtype=float)):
        if is_paired:
            mask = ~np.isnan(v1_raw) & ~np.isnan(v2_raw)
            v1, v2 = v1_raw[mask], v2_raw[mask]
        else:
            v1, v2 = v1_raw[~np.isnan(v1_raw)], v2_raw[~np.isnan(v2_raw)]
        pval = np.nan
        if len(v1) >= min_n_per_group and len(v2) >= min_n_per_group:
            try:
                if test_type == "Student's t-test (Independent, Equal Variance)":
                    pval = float(ttest_ind(v1, v2, equal_var=True)[1])
                elif test_type == "Welch's t-test (Independent, Unequal Variance)":
                    pval = float(ttest_ind(v1, v2, equal_var=False)[1])
                elif test_type == "Paired t-test (Matched Samples)":
                    pval = float(ttest_rel(v1, v2)[1])
                elif test_type == "Mann-Whitney U (Non-parametric Independent)":
                    pval = float(mannwhitneyu(v1, v2)[1])
                elif test_type == "Wilcoxon Signed-Rank (Non-parametric Paired)":
                    pval = float(wilcoxon(v1, v2)[1])
            except Exception:
                pval = np.nan
        pvals.append(pval)
    df["p-value"] = pvals
    # q-values only over proteins that were tested (untested proteins stay blank).
    df["q-value"] = _bh_adjust(df["p-value"].to_numpy(dtype=float))
    out = _sort_pairwise(df)
    keep_cols = [c for c in _LF_META if c in out.columns] + [
        control_label, test_label, "log2FC", "p-value", "q-value", "Regulation"
    ] + all_cols
    return out[keep_cols]


def compute_diffexp_anova_tp_lf(
    df: pd.DataFrame,
    group1_cols: list[str], group2_cols: list[str], group3_cols: list[str],
    group1_label: str = "Group1", group2_label: str = "Group2", group3_label: str = "Group3",
    min_n_per_group: int = 2,
) -> pd.DataFrame:
    """Classical one-way ANOVA across three groups on the final log2 matrix."""
    df = df.copy()
    g1 = [c for c in group1_cols if c in df.columns]
    g2 = [c for c in group2_cols if c in df.columns]
    g3 = [c for c in group3_cols if c in df.columns]
    all_cols = list(dict.fromkeys(g1 + g2 + g3))
    if not (g1 and g2 and g3):
        raise ValueError("ANOVA requires 3 non-empty groups.")
    for c in all_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[group1_label] = df[g1].mean(axis=1)
    df[group2_label] = df[g2].mean(axis=1)
    df[group3_label] = df[g3].mean(axis=1)
    pvals = []
    for a, b, c in zip(df[g1].to_numpy(dtype=float), df[g2].to_numpy(dtype=float), df[g3].to_numpy(dtype=float)):
        a, b, c = a[~np.isnan(a)], b[~np.isnan(b)], c[~np.isnan(c)]
        if min(len(a), len(b), len(c)) < min_n_per_group:
            pvals.append(np.nan)
            continue
        try:
            pvals.append(float(f_oneway(a, b, c).pvalue))
        except Exception:
            pvals.append(np.nan)
    df["p-value"] = pvals
    df["q-value"] = _bh_adjust(df["p-value"].to_numpy(dtype=float))
    df["Regulation"] = np.where(df["q-value"] < 0.05, "Significant", "Not Significant")
    computed_cols = [group1_label, group2_label, group3_label, "p-value", "q-value", "Regulation"]
    keep_cols = [c for c in _LF_META if c in df.columns] + computed_cols + all_cols
    return df.sort_values("q-value", na_position="last")[keep_cols]

def _figure_to_bytes_tp_lf(fig, fmt: str, dpi: int = 300) -> bytes:
    """
    Convert a matplotlib figure to bytes for direct save/export.
    """
    buf = BytesIO()
    if fmt.lower() == "pdf":
        fig.savefig(buf, format="pdf", bbox_inches="tight")
    elif fmt.lower() == "svg":
        fig.savefig(buf, format="svg", bbox_inches="tight")
    else:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


# The star helper and bracket drawer that used to live here are now
# figure_style.stars_for and figure_style.annotate_pair_significance, taken
# from the glyco app, which goes to four stars rather than three.


def create_protein_profile_figure_tp_lf(
    res: pd.DataFrame,
    expr: pd.DataFrame,
    gene_col_name: str,
    gene_name: str,
    group_labels: list,
    group_samples: list,
    pretty_labels: dict,
    palette: dict = None,
    annotate_stats: bool = True,
    sig_metric: Optional[str] = None,
    show_significance_legend: bool = True,
):
    """
    One protein's box plot, drawn by the shared glyco-style panel code.

    This used to be a second copy of the TMT app's drawing code and the two had
    drifted: this one carried 9 point tick labels, a 13 point title and a 7
    point footer, against the glyco app's 12, 12 and 12. The copy is gone, so
    there is nothing left to drift.
    """
    return create_protein_profile_figure_common(
        res=res,
        expr=expr,
        gene_col_name=gene_col_name,
        gene_name=gene_name,
        group_labels=group_labels,
        group_samples=group_samples,
        pretty_labels=pretty_labels,
        palette=palette,
        annotate_stats=annotate_stats,
        sig_metric=sig_metric,
        show_significance_legend=show_significance_legend,
    )


def build_protein_profile_pages_tp_lf(
    res: pd.DataFrame,
    expr: pd.DataFrame,
    gene_col_name: str,
    gene_names: list,
    group_labels: list,
    group_samples: list,
    pretty_labels: dict,
    palette: dict = None,
    sig_metric: Optional[str] = None,
):
    """The top proteins as pages of box plots, five to a row and ten to a page."""
    return build_protein_profile_pages(
        res=res,
        expr=expr,
        gene_col_name=gene_col_name,
        gene_names=gene_names,
        group_labels=group_labels,
        group_samples=group_samples,
        pretty_labels=pretty_labels,
        palette=palette,
        sig_metric=sig_metric,
    )


def build_profile_pdf_bytes_tp_lf(
    figures: list,
    gene_names: list = None,
    n_cols: int = 5,
    n_rows: int = 2,
) -> bytes:
    """
    The protein profile pages as a PDF.

    figures are the finished pages, so the download is the same drawing as the
    screen rather than a second one built at a different panel size.
    """
    return build_profile_pdf_from_pages([f for f in figures if f is not None])


def save_profile_pdf_to_downloads_tp_lf(
    figures: list,
    gene_names: list,
    filename: str = "lfq_protein_profiles.pdf",
    n_cols: int = 5,
    n_rows: int = 2,
):
    """Backward-compatible local save wrapper around the in-memory PDF builder."""
    pdf_bytes = build_profile_pdf_bytes_tp_lf(
        figures=figures,
        gene_names=gene_names,
        n_cols=n_cols,
        n_rows=n_rows,
    )
    return _save_bytes_to_downloads(pdf_bytes, filename)


# create_profile_grid_figure_tp_lf is gone. It pasted PNGs of each protein into
# a second figure, which rescaled every label, so the text size depended on how
# many proteins were asked for. build_protein_profile_pages_tp_lf draws real
# axes instead, the way the glyco box plot grid does.


def create_total_protein_waterfall_plot_tp_lf(
    res: pd.DataFrame,
    gene_col_name: Optional[str],
    accession_col_name: Optional[str],
    metric: str,
    alpha_thr: float,
    fc_thresh: float,
    top_n: int = 10,
):
    """Create ranked LFQ total-protein waterfall plot with numbered significant labels."""
    wfl = res.dropna(subset=["log2FC", metric]).copy()
    wfl["log2FC"] = pd.to_numeric(wfl["log2FC"], errors="coerce")
    wfl[metric] = pd.to_numeric(wfl[metric], errors="coerce")
    wfl = wfl.dropna(subset=["log2FC", metric]).sort_values("log2FC", ascending=False).reset_index(drop=True)
    wfl["Rank"] = wfl.index + 1
    wfl["Status"] = "Not Significant"
    wfl.loc[(wfl["log2FC"] >= fc_thresh) & (wfl[metric] <= alpha_thr), "Status"] = "Up regulated"
    wfl.loc[(wfl["log2FC"] <= -fc_thresh) & (wfl[metric] <= alpha_thr), "Status"] = "Down regulated"
    top_up = wfl[wfl["Status"] == "Up regulated"].head(top_n)
    top_down = wfl[wfl["Status"] == "Down regulated"].sort_values("log2FC", ascending=True).head(top_n)
    label_df = pd.concat([top_up, top_down], ignore_index=True)
    wfl["Point_ID"] = np.nan
    if not label_df.empty:
        label_df = label_df.copy()
        label_df["Point_ID"] = range(1, len(label_df) + 1)
        wfl["Point_ID"] = wfl["Rank"].map(label_df.set_index("Rank")["Point_ID"].to_dict())
    fig, ax = plt.subplots(figsize=(9, 6.5))
    color_map = {"Up regulated": "#d62728", "Down regulated": "#1f77b4", "Not Significant": "#bdbdbd"}
    for status, sub in wfl.groupby("Status"):
        ax.scatter(sub["Rank"], sub["log2FC"], s=18, alpha=0.85, color=color_map.get(status, "#999999"), label=status)
    if not label_df.empty:
        x_span = max(float(wfl["Rank"].max() - wfl["Rank"].min()), 1.0)
        x_offset = x_span * 0.025
        y_span = max(float(wfl["log2FC"].max() - wfl["log2FC"].min()), 1.0)
        y_offset = y_span * 0.015
        for _, row in label_df.iterrows():
            x0 = row["Rank"]
            y0 = row["log2FC"]
            x1 = x0 + x_offset
            y1 = y0 + (y_offset if y0 >= 0 else -y_offset)
            ax.plot([x0, x1], [y0, y1], color="gray", linewidth=0.6, alpha=0.8)
            ax.text(x1, y1, str(int(row["Point_ID"])), fontsize=8, ha="left", va="center", fontweight="bold", color="black")
    ax.axhline(0, color="black", linewidth=1.0)
    ax.axhline(fc_thresh, color="gray", linestyle="--", linewidth=0.9)
    ax.axhline(-fc_thresh, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title(f"LFQ Total Protein Waterfall ({metric} < {alpha_thr}, |log$_2$FC| > {fc_thresh})", fontweight="bold")
    ax.set_xlabel("Protein", fontweight="bold")
    ax.set_ylabel("log$_2$ Fold-Change", fontweight="bold")
    ax.grid(False)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig, wfl, label_df

def render_professional_tp_lf_start_panel(upload_disabled: bool = True):
    """Professional first-run landing panel for the Total Proteomics LFQ app."""
    button_text = "Upload data to enable processing" if upload_disabled else "Review LFQ Data Matrix"

    st.markdown(
        """
        <style>
        .tplf-start-wrap { margin-top: 1.4rem; margin-bottom: 1.5rem; }
        .tplf-start-title { font-size: 1.85rem; line-height: 1.15; font-weight: 700; color: #005a9c; margin-bottom: 0.35rem; letter-spacing: -0.01em; }
        .tplf-start-subtitle { font-size: 1.02rem; color: #2f3a45; margin-bottom: 1.6rem; max-width: 980px; line-height: 1.55; }
        .tplf-step-card { border: 1px solid #d9e2ef; border-radius: 10px; padding: 22px 24px; background: #f8fbff; min-height: 138px; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04); }
        .tplf-step-number { width: 42px; height: 42px; border-radius: 50%; background: #005a9c; color: white; font-weight: 700; display: inline-flex; align-items: center; justify-content: center; margin-right: 14px; font-size: 1rem; vertical-align: middle; }
        .tplf-step-heading { font-size: 1.15rem; font-weight: 700; color: #005a9c; vertical-align: middle; }
        .tplf-step-body { color: #2f3a45; margin-left: 58px; margin-top: 8px; font-size: 0.96rem; line-height: 1.5; }
        .tplf-step-arrow { text-align: center; font-size: 2.2rem; color: #8a94a6; padding-top: 45px; font-weight: 300; }
        .tplf-info-box { background: #eef6ff; border-radius: 8px; padding: 16px 20px; margin-top: 24px; color: #004b8d; font-weight: 700; border: 1px solid #d8eaff; }
        .tplf-info-box-sub { font-weight: 400; margin-top: 6px; color: #263746; }
        .tplf-warning-box { background: #fff8e5; border-radius: 8px; padding: 16px 20px; margin-top: 14px; color: #8a5a00; font-weight: 700; border: 1px solid #f5e4b6; }
        .tplf-warning-box-sub { font-weight: 400; margin-top: 6px; color: #5f4300; }
        .tplf-muted-button { border: 1px solid #d9dfe8; border-radius: 7px; padding: 10px 18px; text-align: center; color: #8a94a6; font-weight: 600; margin-top: 28px; background: #ffffff; }
        .tplf-active-button-note { border: 1px solid #b8d6f2; border-radius: 7px; padding: 10px 18px; text-align: center; color: #005a9c; font-weight: 700; margin-top: 28px; background: #f8fbff; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="tplf-start-wrap">
            <div class="tplf-start-title">Start Here</div>
            <div class="tplf-start-subtitle">
                Begin your label-free total protein analysis by uploading the quantitative LFQ matrix from the left panel.
                Once uploaded, review the matrix, define groups, run QC, perform statistics, and export results.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, arrow_col, col2 = st.columns([0.46, 0.08, 0.46])

    with col1:
        st.markdown(
            """
            <div class="tplf-step-card">
                <div>
                    <span class="tplf-step-number">1</span>
                    <span class="tplf-step-heading">Upload LFQ Data</span>
                </div>
                <div class="tplf-step-body">
                    Upload your label-free total proteomics matrix as CSV, TSV, TXT, or Excel using the left sidebar.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with arrow_col:
        st.markdown("<div class='tplf-step-arrow'>›</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            """
            <div class="tplf-step-card">
                <div>
                    <span class="tplf-step-number">2</span>
                    <span class="tplf-step-heading">Review Matrix</span>
                </div>
                <div class="tplf-step-body">
                    Confirm detected LFQ intensity columns, then proceed to group setup, normalization/imputation, QC, optional batch correction, statistics, and reporting.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="tplf-info-box">
            Upload data using the left sidebar
            <div class="tplf-info-box-sub">
                Required input: one LFQ protein matrix containing protein identifiers and raw LFQ abundance/intensity columns.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if upload_disabled:
        st.markdown(
            """
            <div class="tplf-warning-box">
                No data uploaded yet
                <div class="tplf-warning-box-sub">
                    Please upload an LFQ proteome data file to start the workflow.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    btn_class = "tplf-muted-button" if upload_disabled else "tplf-active-button-note"
    st.markdown(f"<div class='{btn_class}'>{button_text}</div>", unsafe_allow_html=True)



# -----------------------------------------------------------------------------
# Main-app helper functions
# -----------------------------------------------------------------------------
def _uniq_lf(seq):
    """Return items in original order while removing duplicates."""
    seen = set()
    out = []
    for x in seq or []:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _sanitize_lf(selected, allowed):
    """Keep only selected values that still exist in the allowed option list."""
    allowed_set = set(allowed or [])
    return _uniq_lf([x for x in (selected or []) if x in allowed_set])


def render_sidebar_controls_lf():
    """Render the LFQ sidebar controls and return the uploaded file object."""
    st.sidebar.markdown("### Total Proteome (Label-Free)")
    st.sidebar.divider()

    st.sidebar.markdown("**Upload Data**")
    file = st.sidebar.file_uploader(
        "Upload LFQ proteome data (CSV or Excel)",
        type=["csv", "xlsx", "tsv", "txt"]
    )

    # Example data, loaded in place rather than downloaded and re-uploaded.
    # The file names live in example_data.py; that is the one file to edit.
    with st.sidebar.expander("Example data", expanded=False):
        example_data.render_loader("TPLF")

    file = file or example_data.loaded(ss, "TPLF", "proteins")

    st.sidebar.divider()

    if st.sidebar.button(
        "Reset session",
        type="secondary",
        help="Clear all current data, selections, and cache to start fresh."
    ):
        _reset_all_data(clear_cache=True)
        st.rerun()

    return file


def handle_file_change_lf(file):
    """Reset derived state when a different uploaded file is selected."""
    current_sig = f"{file.name}_{file.size}" if file else None
    if current_sig != ss.get("upload_sig"):
        _reset_all_data()
        ss["upload_sig"] = current_sig


def read_lfq_uploaded_file(file) -> pd.DataFrame:
    """Read CSV, TSV/TXT, or Excel LFQ input without changing parsing behavior."""
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    if file.name.endswith((".tsv", ".txt")):
        return pd.read_csv(file, sep="\t")
    return pd.read_excel(file)


def add_gene_id_and_row_id_lf(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Add canonical GeneID and RowID columns used downstream."""
    raw_df = raw_df.copy()

    gene_col_match = next((c for c in raw_df.columns if re.search(r"(?i)^gene", str(c))), None)

    if gene_col_match:
        raw_df["GeneID"] = raw_df[gene_col_match]
    elif "Description" in raw_df.columns:
        raw_df["GeneID"] = raw_df["Description"].apply(
            lambda x: re.search(r"GN=([\w\-]+)", str(x)).group(1)
            if pd.notna(x) and re.search(r"GN=([\w\-]+)", str(x))
            else None
        )

    accession_col = next(
        (
            c for c in [
                "Accession",
                "Master Protein Accessions",
                "Protein ID",
                "Protein.IDs",
                "Protein IDs",            # MaxQuant proteinGroups.txt
                "Majority protein IDs",   # MaxQuant
                "Protein.Group",          # DIA-NN pg_matrix
                "Protein.Ids",            # DIA-NN
                "Protein",                # FragPipe combined_protein.tsv
            ]
            if c in raw_df.columns
        ),
        None
    )

    if "GeneID" in raw_df.columns and accession_col:
        raw_df["RowID"] = raw_df["GeneID"].astype(str) + "_" + raw_df[accession_col].astype(str)
    elif "GeneID" in raw_df.columns:
        raw_df["RowID"] = raw_df["GeneID"].astype(str)
    elif accession_col:
        raw_df["RowID"] = raw_df[accession_col].astype(str)
    else:
        raw_df["RowID"] = "Feature_" + raw_df.index.astype(str)

    return raw_df


def load_raw_lfq_data_lf(file):
    """Load the uploaded LFQ matrix once and cache it in session state."""
    if ss.get("raw_df") is not None:
        return ss["raw_df"]

    try:
        raw_df = read_lfq_uploaded_file(file)
        raw_df = add_gene_id_and_row_id_lf(raw_df)
        ss["raw_df"] = raw_df
        return raw_df
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None


def detect_lfq_numeric_columns(df: pd.DataFrame) -> list:
    """
    Detect LFQ sample columns using the same loose numeric strategy as the original app.
    Metadata-like columns are ignored before coercing numeric values.
    """
    meta_keywords = r"(?i)^(RowID|Gene|Description|Accession|Protein|Sequence|Peptide|Score|Coverage|FDR|q-value|p-value|#)"

    for col in df.columns:
        if not re.match(meta_keywords, str(col)):
            coerced = pd.to_numeric(df[col], errors="coerce")
            if coerced.notna().sum() > 0:
                df[col] = coerced

    raw_numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c != "RowID"
    ]

    numeric_cols = [
        c for c in raw_numeric_cols
        if not re.search(r"(?i)normalized|grouped|scaled|s/n|corr|ratio|count|cv", str(c))
    ]

    return numeric_cols


def make_pretty_lfq_labels(numeric_cols: list) -> dict:
    """Create unique display labels for LFQ sample columns.

    The pre-selected LFQ columns get the short names (e.g. 'Ctrl_1'). When another
    column would shorten to the same name (MaxQuant 'Intensity Ctrl_1' next to
    'LFQ intensity Ctrl_1'), it keeps its full column name instead.
    """
    preferred = suggest_default_lfq_samples(numeric_cols)
    ordered = list(preferred) + [c for c in numeric_cols if c not in set(preferred)]
    pretty_labels = {}
    used_labels = set()

    for col in ordered:
        base_label = clean_lfq_sample(col)
        if base_label in used_labels and str(col) not in used_labels:
            base_label = str(col)
        if base_label in used_labels:
            i = 2
            new_label = f"{base_label} [{i}]"
            while new_label in used_labels:
                i += 1
                new_label = f"{base_label} [{i}]"
            base_label = new_label

        used_labels.add(base_label)
        pretty_labels[col] = base_label

    return {c: pretty_labels[c] for c in numeric_cols}


def is_downstream_active_lf() -> bool:
    """Return whether any of the four main workflow panels is open."""
    return (
        ss.get("show_global_select")
        or ss.get("show_overview")
        or ss.get("show_suite")
        or ss.get("show_report")
    )


def render_lfq_matrix_panel(df: pd.DataFrame, numeric_cols: list):
    """Render uploaded LFQ matrix preview and original-data downloads."""
    with st.expander(
        "Integrated LFQ Quantitative Proteomics Matrix",
        expanded=not is_downstream_active_lf()
    ):
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Proteins Detected", f"{df.shape[0]:,}")
        m2.metric("Total LFQ Sample Columns", len(numeric_cols))
        m3.metric("Data Format", "LFQ Matrix")

        st.markdown("<br>", unsafe_allow_html=True)

        dl_col1, dl_col2, spacer = st.columns([1.5, 1.5, 7])

        with dl_col1:
            add_bytes_download_button_tp_lf(
                label="Download CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                filename="uploaded_lfq_proteomics_data.csv",
                key="download_uploaded_lfq_csv",
                help_text="Download the uploaded LFQ matrix as CSV.",
            )

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Raw_LFQ_Data")

        with dl_col2:
            add_bytes_download_button_tp_lf(
                label="Download Excel",
                data=buffer.getvalue(),
                filename="uploaded_lfq_proteomics_data.xlsx",
                key="download_uploaded_lfq_excel",
                help_text="Download the uploaded LFQ matrix as Excel.",
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(df, width="stretch", height=450)

    st.markdown("<br>", unsafe_allow_html=True)


def reset_overview_flags_lf():
    """Clear overview-specific UI state when leaving that panel."""
    for k in ["qc_plot_type", "explore_mode_tp"]:
        if k in ss:
            del ss[k]


def render_navigation_buttons_lf():
    """Render the four main workflow buttons and the step guide below them."""
    c1, c2, c3, c4 = st.columns(4)
    panels = [
        (c1, "show_global_select", "btn_global_select", "Data Filtering & Group Specification",
         "Assign samples to biological groups and set a control/baseline."),
        (c2, "show_overview", "btn_overview", "Preprocessing, QC & Batch Correction",
         "Normalize, impute, review QC, and optionally correct technical batch effects."),
        (c3, "show_suite", "btn_suite", "Statistical Analysis Suite",
         "Perform differential protein abundance testing and visualize results (Volcano, Heatmaps, etc.)."),
        (c4, "show_report", "btn_report", "Results Download",
         "Compile and export a full PDF report and ZIP bundle of your analysis."),
    ]
    all_keys = [p[1] for p in panels]

    def _toggle(state_key):
        # Runs as a callback, before the page is redrawn, so the arrow label always
        # matches the open panel. Toggling inside "if st.button(...)" changed the
        # label one run late, and Streamlit then dropped the next click.
        if ss.get(state_key):
            ss[state_key] = False
            return
        for k in all_keys:
            ss[k] = (k == state_key)
        if state_key != "show_overview":
            reset_overview_flags_lf()

    for col, state_key, button_key, label, help_text in panels:
        prefix = "▾ " if ss.get(state_key) else "▸ "
        col.button(prefix + label, use_container_width=True, key=button_key, help=help_text,
                   on_click=_toggle, args=(state_key,))

    n_ready = sum(1 for g in (ss.get("global_group_samples") or []) if g)
    prepped = ss.get("preprocessing_applied", False) and not ss.get("preprocessing_dirty", False)
    done = ss.get("diff_results") is not None
    c1.caption(f"Step 1 · :green[✓ {n_ready} groups defined]" if n_ready >= 2
               else "Step 1 · Start here: assign samples to at least 2 groups")
    c2.caption(f"Step 2 · :green[✓ {ss.get('imputation_applied_method', '')}]" if prepped
               else ("Step 2 · Run normalization + imputation" if n_ready >= 2 else "Step 2 · Needs groups from step 1"))
    c3.caption(f"Step 3 · :green[✓ {str(ss.get('stat_method_label', 'Statistics done')).split(':')[0]}]" if done
               else ("Step 3 · Ready to run statistics" if prepped else "Step 3 · Needs the processed matrix from step 2"))
    c4.caption("Step 4 · PDF report and ZIP of tables and figures" if done else "Step 4 · Available after statistics")
    st.markdown("<br>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Shared common-library wrappers
# -----------------------------------------------------------------------------
# These wrappers keep the original LFQ function names used throughout this launcher
# while moving the actual plotting/export implementation into tp_common_utility.py.
def get_pairwise_group_labels(default_control: str = "Control", default_test: str = "Test") -> tuple[str, str]:
    return get_pairwise_group_labels_common(ss, default_control=default_control, default_test=default_test)


def make_pairwise_sig_mask(res: pd.DataFrame, metric: str, alpha_thr: float, fc_thresh: float) -> pd.Series:
    return make_pairwise_sig_mask_common(res, metric, alpha_thr, fc_thresh)


def create_static_volcano_plot_tp_lf(
    res: pd.DataFrame,
    gene_col_name: Optional[str],
    metric: str,
    alpha_thr: float,
    fc_thresh: float,
    top_n_annot: int = 0,
    control_label: str = "Control",
    test_label: str = "Test",
    top_mode: str = "up-down",
):
    return create_static_volcano_plot_common(
        res=res,
        gene_col_name=gene_col_name,
        metric=metric,
        alpha_thr=alpha_thr,
        fc_thresh=fc_thresh,
        top_n_annot=top_n_annot,
        top_mode=top_mode,
        control_label=control_label,
        test_label=test_label,
        show_fc_lines=False,
        show_title=False,
    )


def create_interactive_volcano_plot_tp_lf(
    res: pd.DataFrame,
    sig_mask: pd.Series,
    gene_col_name: Optional[str],
    metric: str,
    alpha_thr: float,
    fc_thresh: float,
    control_label: str,
    test_label: str,
):
    return create_interactive_volcano_plot_common(
        res=res,
        sig_mask=sig_mask,
        gene_col_name=gene_col_name,
        metric=metric,
        alpha_thr=alpha_thr,
        fc_thresh=fc_thresh,
        control_label=control_label,
        test_label=test_label,
        show_fc_lines=True,
    )


def create_static_ma_plot_tp_lf(
    res: pd.DataFrame,
    gene_col_name: Optional[str],
    metric: str,
    alpha_thr: float,
    fc_thresh: float,
    mean_cols: list,
    top_n_annot: int = 0,
    control_label: str = "Control",
    test_label: str = "Test",
    top_mode: str = "up-down",
):
    return create_static_ma_plot_common(
        res=res,
        gene_col_name=gene_col_name,
        metric=metric,
        alpha_thr=alpha_thr,
        fc_thresh=fc_thresh,
        mean_cols=mean_cols,
        top_n_annot=top_n_annot,
        top_mode=top_mode,
        control_label=control_label,
        test_label=test_label,
        show_title=False,
    )


def create_interactive_ma_plot_tp_lf(
    res: pd.DataFrame,
    sig_mask: pd.Series,
    gene_col_name: Optional[str],
    metric: str,
    fc_thresh: float,
    mean_cols: list,
    control_label: str,
    test_label: str,
):
    return create_interactive_ma_plot_common(
        res=res,
        sig_mask=sig_mask,
        gene_col_name=gene_col_name,
        metric=metric,
        fc_thresh=fc_thresh,
        mean_cols=mean_cols,
        control_label=control_label,
        test_label=test_label,
        show_title=False,
    )


# -----------------------------------------------------------------------------
# MAIN APP
# -----------------------------------------------------------------------------

# =============================================================================
# Browser-safe and desktop-safe downloads
# =============================================================================
# Posit/RStudio Connect runs Python on the server. Writing to Path.home()/Downloads
# writes inside the server container, not to the user's computer. Browser downloads
# must be supplied as bytes through st.download_button.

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


def _get_downloads_dir():
    """The folder a direct save writes to on this computer.

    Delegates so every direct save resolves its destination the same way, and so
    none can write to a server. See download_utility._get_downloads_dir.
    """
    from download_utility import _get_downloads_dir as _shared

    return _shared()


def _safe_download_filename(filename):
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
    if lower.endswith(".tsv"):
        return "text/tab-separated-values"
    if lower.endswith(".txt"):
        return "text/plain"
    if lower.endswith(".xlsx"):
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    if lower.endswith(".xls"):
        return "application/vnd.ms-excel"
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
    if hasattr(data, "getvalue"):
        value = data.getvalue()
        return value if isinstance(value, bytes) else bytes(value)
    return bytes(data)


def _save_bytes_to_downloads(data, filename):
    """
    Legacy local-desktop helper. Hosted applications must use browser downloads.
    """
    file_bytes = _coerce_to_bytes_for_downloads(data)
    safe_name = _safe_download_filename(filename)

    if _is_hosted_mode():
        raise RuntimeError(
            "Direct saving is disabled in hosted mode. "
            "Use add_bytes_download_button_tp_lf() instead."
        )

    outdir = _get_downloads_dir()
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / safe_name

    base_outpath = outpath
    counter = 1
    while outpath.exists():
        outpath = base_outpath.with_name(
            f"{base_outpath.stem}_{counter}{base_outpath.suffix}"
        )
        counter += 1

    outpath.write_bytes(file_bytes)
    return outpath


def _save_file_to_downloads(source_path, filename=None):
    source_path = Path(source_path)
    return _save_bytes_to_downloads(
        source_path.read_bytes(),
        filename or source_path.name,
    )


def add_bytes_download_button_tp_lf(
    label: str,
    data,
    filename: str,
    key: str,
    help_text: str = "Download file.",
    type: str = "secondary",
    use_container_width: bool = True,
):
    """Render a browser-native button for CSV/XLSX/TXT/HTML/PDF/ZIP/image bytes."""
    try:
        safe_name = _safe_download_filename(filename)
        file_bytes = _coerce_to_bytes_for_downloads(data)
    except Exception as e:
        st.error(f"Could not prepare {filename} for download: {e}")
        return False

    clicked = st.download_button(
        label=label,
        data=file_bytes,
        file_name=safe_name,
        mime=_guess_mime_from_filename(safe_name),
        key=key,
        help=help_text,
        type=type,
        width=("stretch" if use_container_width else "content"),
    )
    if clicked:
        st.success(f"Downloaded {safe_name}")
    return clicked


def add_hosted_safe_file_download_button(
    label,
    data,
    file_name,
    key,
    use_container_width=True,
    help_text=None,
    type="secondary",
):
    """Compatibility wrapper that always returns the file through the browser."""
    return add_bytes_download_button_tp_lf(
        label=label,
        data=data,
        filename=file_name,
        key=key,
        help_text=help_text or "Download file.",
        type=type,
        use_container_width=use_container_width,
    )


def add_figure_download_buttons_tp_lf(
    fig,
    base_filename: str,
    key_suffix: str = "",
    include_pdf: bool = True,
):
    """Browser-native PNG/SVG/PDF exports for Matplotlib figures."""
    if fig is None:
        return

    if not key_suffix:
        key_suffix = uuid.uuid4().hex[:8]

    base_filename = _safe_download_filename(base_filename)
    png_bytes = _figure_to_bytes_tp_lf(fig, "png")
    svg_bytes = _figure_to_bytes_tp_lf(fig, "svg")
    pdf_bytes = _figure_to_bytes_tp_lf(fig, "pdf") if include_pdf else None

    cols = st.columns(3 if include_pdf else 2)

    with cols[0]:
        add_bytes_download_button_tp_lf(
            label="Download PNG",
            data=png_bytes,
            filename=f"{base_filename}.png",
            key=f"save_png_{base_filename}_{key_suffix}",
            help_text="Download the figure as a high-resolution PNG.",
        )

    with cols[1]:
        add_bytes_download_button_tp_lf(
            label="Download SVG",
            data=svg_bytes,
            filename=f"{base_filename}.svg",
            key=f"save_svg_{base_filename}_{key_suffix}",
            help_text="Download the figure as a vector SVG.",
        )

    if include_pdf:
        with cols[2]:
            add_bytes_download_button_tp_lf(
                label="Download PDF",
                data=pdf_bytes,
                filename=f"{base_filename}.pdf",
                key=f"save_pdf_{base_filename}_{key_suffix}",
                help_text="Download the figure as a PDF.",
            )


def add_plotly_html_download_button_tp_lf(
    fig,
    base_filename: str,
    key_suffix: str = "",
):
    """Browser-native interactive Plotly HTML export."""
    if fig is None:
        return
    if not key_suffix:
        key_suffix = uuid.uuid4().hex[:8]

    base_filename = _safe_download_filename(base_filename)
    try:
        html_bytes = fig.to_html(
            include_plotlyjs="cdn",
            full_html=True,
        ).encode("utf-8")
    except Exception as e:
        st.warning(f"Could not prepare interactive HTML export: {e}")
        return

    add_bytes_download_button_tp_lf(
        label="Download Interactive HTML",
        data=html_bytes,
        filename=f"{base_filename}.html",
        key=f"save_html_{base_filename}_{key_suffix}",
        help_text="Download the interactive Plotly figure as HTML.",
    )



# The test names live in ge/diff_results_utility.py and are shared with the
# other launchers. A copy of this app can be newer than that shared file, and
# a missing name there used to stop the app at import with a NameError before
# anything was drawn. The name is resolved here instead, falling back to its
# text and then to a search, so an older shared file costs the preselection
# and nothing else.
_STUDENT_T_NAME = "Student's t-test (Independent, Equal Variance)"


def _default_pairwise_test_index() -> int:
    """Where Student's t sits in the shared list of tests, however it is named."""
    wanted = globals().get("STUDENT_T", _STUDENT_T_NAME)
    try:
        return PAIRWISE_TESTS.index(wanted)
    except ValueError:
        pass
    for position, name in enumerate(PAIRWISE_TESTS):
        if "student" in str(name).lower():
            return position
    return 0


def default_pairwise_test() -> str:
    """The test this workbench preselects."""
    return PAIRWISE_TESTS[_default_pairwise_test_index()]


def main():
    init_session_state_defaults()
    ss["report_analysis_type"] = "Total Proteomics (label-free)"

    file = render_sidebar_controls_lf()
    handle_file_change_lf(file)

    if not file:
        render_professional_tp_lf_start_panel(upload_disabled=True)
        st.markdown("<br>", unsafe_allow_html=True)
        faq_section()
        return

    # Load data once
    df = load_raw_lfq_data_lf(file)
    if df is None:
        return


    numeric_cols = detect_lfq_numeric_columns(df)

    if not numeric_cols:
        st.error("No valid numeric sample columns found. Please ensure your file contains quantitative data.")
        st.stop()

    pretty_labels = make_pretty_lfq_labels(numeric_cols)

    render_lfq_matrix_panel(df, numeric_cols)

    # =========================================================================
    # THE 4-PILLAR NAVIGATION LAYOUT
    # =========================================================================
    render_navigation_buttons_lf()

    # =========================================================================
    # PILLAR 1: DATA FILTERING & Group Specification
    # =========================================================================
    if ss["show_global_select"]:
        _uniq = _uniq_lf
        _sanitize = _sanitize_lf
        left, right = st.columns([0.42, 0.58], gap="large")
        with left:
            with st.container(border=True):
                st.markdown("#### Define Experimental Groups")
                if "global_sample_cols_ui" not in ss:
                    default_samples = ss.get("global_sample_cols") or suggest_default_lfq_samples(numeric_cols)
                    ss["global_sample_cols_ui"] = _sanitize(default_samples, numeric_cols)
                ss["global_sample_cols_ui"] = _sanitize(ss["global_sample_cols_ui"], numeric_cols)
                sample_cols = st.multiselect(
                    "Active LFQ Samples",
                    help="Intensity columns to analyse. When the table has LFQ columns (MaxQuant 'LFQ intensity', "
                         "FragPipe 'MaxLFQ Intensity') only those are pre-selected.",
                    options=numeric_cols,
                    format_func=lambda x: pretty_labels.get(x, x),
                    key="global_sample_cols_ui",
                )
                sample_cols = _sanitize(sample_cols, numeric_cols)
                if not sample_cols:
                    st.warning("Select at least 1 Active Sample column.")
                    ss["global_sample_cols"] = []
                    ss["global_group_samples"] = []
                    ss["global_group_labels"] = []
                    ss["global_all_groups"] = []
                    ss["global_batch_samples"] = []
                    ss["global_batch_labels"] = []
                else:
                    ss["global_sample_cols"] = sample_cols
                st.divider()
                if "global_n_groups_ui" not in ss:
                    ss["global_n_groups_ui"] = 2 if ss.get("global_n_groups", 2) == 2 else 3
                n_groups = st.radio(
                    "Number of groups",
                    [2, 3],
                    index=0 if ss["global_n_groups_ui"] == 2 else 1,
                    horizontal=True,
                    key="global_n_groups_ui",
                )
                ss["global_n_groups"] = n_groups
                n = len(sample_cols)
                d1 = sample_cols[: max(1, n // 3)]
                d2 = sample_cols[max(1, n // 3): max(2, 2 * n // 3)]
                d3 = sample_cols[max(2, 2 * n // 3):]
                g_groups = ss.get("global_group_samples") or []
                g_labels = ss.get("global_group_labels") or []
                if "global_grp1" not in ss:
                    grp1_default = (g_groups[0] if len(g_groups) > 0 else d1)
                    ss["global_grp1"] = _sanitize(grp1_default, sample_cols)
                ss["global_grp1"] = _sanitize(ss["global_grp1"], sample_cols)
                grp1 = st.multiselect(
                    "Group 1 columns",
                    options=sample_cols,
                    format_func=lambda x: pretty_labels.get(x, x),
                    key="global_grp1",
                )
                grp1 = _sanitize(grp1, sample_cols)
                if "global_g1_label" not in ss:
                    ss["global_g1_label"] = g_labels[0] if len(g_labels) > 0 else "Group1"
                g1_label = st.text_input("Group 1 label", key="global_g1_label")
                options_g2 = [c for c in sample_cols if c not in set(grp1)]
                if "global_grp2" not in ss:
                    grp2_default = (g_groups[1] if len(g_groups) > 1 else d2)
                    ss["global_grp2"] = _sanitize(grp2_default, options_g2)
                ss["global_grp2"] = _sanitize(ss["global_grp2"], options_g2)
                grp2 = st.multiselect(
                    "Group 2 columns",
                    options=options_g2,
                    format_func=lambda x: pretty_labels.get(x, x),
                    key="global_grp2",
                )
                grp2 = _sanitize(grp2, options_g2)
                if "global_g2_label" not in ss:
                    ss["global_g2_label"] = g_labels[1] if len(g_labels) > 1 else "Group2"
                g2_label = st.text_input("Group 2 label", key="global_g2_label")
                grp3, g3_label = [], None
                if n_groups == 3:
                    options_g3 = [c for c in sample_cols if c not in set(grp1) and c not in set(grp2)]
                    if "global_grp3" not in ss:
                        grp3_default = (g_groups[2] if len(g_groups) > 2 else d3)
                        ss["global_grp3"] = _sanitize(grp3_default, options_g3)
                    ss["global_grp3"] = _sanitize(ss["global_grp3"], options_g3)
                    grp3 = st.multiselect(
                        "Group 3 columns",
                        options=options_g3,
                        format_func=lambda x: pretty_labels.get(x, x),
                        key="global_grp3",
                    )
                    grp3 = _sanitize(grp3, options_g3)
                    if "global_g3_label" not in ss:
                        ss["global_g3_label"] = g_labels[2] if len(g_labels) > 2 else "Group3"
                    g3_label = st.text_input("Group 3 label", key="global_g3_label")
                else:
                    ss.pop("global_grp3", None)
                    ss.pop("global_g3_label", None)
                grp1 = _sanitize(grp1, sample_cols)
                grp2 = _sanitize([c for c in grp2 if c not in set(grp1)], sample_cols)
                if n_groups == 3:
                    grp3 = _sanitize([c for c in grp3 if c not in set(grp1) and c not in set(grp2)], sample_cols)
                global_group_samples = [grp1, grp2] + ([grp3] if n_groups == 3 else [])
                global_group_labels  = [g1_label, g2_label] + ([g3_label] if n_groups == 3 else [])
                ss["global_group_samples"] = global_group_samples
                ss["global_group_labels"]  = global_group_labels
                ss["global_all_groups"]    = _uniq(grp1 + grp2 + (grp3 if n_groups == 3 else []))
                nonempty_groups = [(i, lbl, cols) for i, (lbl, cols) in enumerate(zip(global_group_labels, global_group_samples)) if cols]
                if nonempty_groups:
                    ss.setdefault("global_control_group_idx", nonempty_groups[0][0])
                    valid_idxs = [i for i, _, _ in nonempty_groups]
                    current = ss.get("global_control_group_idx", valid_idxs[0])
                    if current not in valid_idxs:
                        current = valid_idxs[0]
                    control_choice = st.selectbox(
                        "Global Reference (Baseline) Group",
                        options=valid_idxs,
                        format_func=lambda i: global_group_labels[i],
                        index=valid_idxs.index(current),
                        key="global_control_choice",
                    )
                    ss["global_control_group_idx"] = control_choice
                else:
                    ss["global_control_group_idx"] = 0
                    st.info("Assign samples to groups to select a global reference.")
                st.divider()
                st.caption("Batch correction is set later, in **Preprocessing, QC & Batch Correction**.")

        with right:
            with st.container(border=True):
                st.markdown("#### Sample Mapping Summary")
                if not ss["global_all_groups"]:
                    st.info("No groups assigned yet. Select samples on the left.")
                else:
                    rows = []
                    for c in ss.get("global_sample_cols", []):
                        grp_name = "Unassigned"
                        grp_num = None
                        is_ctrl = False

                        for i, g_cols in enumerate(ss.get("global_group_samples", [])):
                            if c in g_cols:
                                grp_name = ss["global_group_labels"][i] if i < len(ss["global_group_labels"]) else f"Group{i+1}"
                                grp_num = i + 1
                                is_ctrl = (ss.get("global_control_group_idx") is not None and i == ss["global_control_group_idx"])
                                break

                        batch_name = "N/A"
                        if ss.get("enable_batch_correction", False):
                            batch_name = "Unassigned"
                            for j, b_cols in enumerate(ss.get("global_batch_samples", [])):
                                if c in (b_cols or []):
                                    labels_tmp = ss.get("global_batch_labels", [])
                                    batch_name = labels_tmp[j] if j < len(labels_tmp) else f"Batch {j+1}"
                                    break

                        rows.append({
                            "Column": c,
                            "Sample": pretty_labels.get(c, c),
                            "Group": grp_name,
                            "Group #": grp_num,
                            "Batch": batch_name,
                            "Is_Reference": is_ctrl
                        })

                    meta_df = pd.DataFrame(rows)
                    assigned_df = meta_df[meta_df["Group"] != "Unassigned"].copy()

                    if assigned_df.empty:
                        st.info("No selected samples are assigned to a group yet.")
                    else:
                        st.dataframe(assigned_df, width="stretch", hide_index=True)
    # =========================================================================
    # PILLAR 2: PREPROCESSING, QC & OPTIONAL BATCH CORRECTION
    # =========================================================================
    if ss["show_overview"]:
        if not ss["global_all_groups"]:
            st.warning("Please assign groups in Data Filtering & Group Specification first.")
            st.stop()

        pretty_group_samples = [
            [pretty_labels.get(c, c) for c in gcols]
            for gcols in ss["global_group_samples"]
        ]
        all_pretty_samples = [pretty_labels.get(c, c) for c in ss["global_all_groups"]]

        contam_mask, contam_desc = detect_contaminants_lf(df)
        n_contam = int(contam_mask.sum())
        drop_contam = n_contam > 0 and bool(_setting("pre_drop_contaminants", True))
        src_df = df.loc[~contam_mask] if drop_contam else df
        expr_raw_current = (
            src_df[["RowID"] + ss["global_all_groups"]]
            .groupby("RowID")
            .mean()
            .apply(pd.to_numeric, errors="coerce")
        )
        expr_raw_current.rename(columns=pretty_labels, inplace=True)
        ss["expr_raw"] = expr_raw_current.copy()

        with st.container(border=True):
            st.markdown("#### Step 1 — Normalize and Impute LFQ Matrix")

            with st.expander("Help: what each step does, and which imputation to pick", expanded=False):
                st.markdown(
                    "Preprocessing is done once here. QC, batch correction and statistics all use this matrix; "
                    "statistics never re-impute or re-normalize.\n\n"
                    "**Order:** remove contaminants → 0 becomes missing → drop sparse proteins → log2 → "
                    "normalize → impute missing values. Batch correction (step 2) is optional.\n\n"
                    "- **0 → missing:** in LFQ tables a 0 means *not detected*, not *zero protein*.\n"
                    "- **Drop sparse proteins:** proteins measured in too few samples cannot be tested reliably "
                    "and make imputation guess most of their values.\n"
                    "- **log2:** makes intensities roughly normal and turns ratios into differences, so log2FC = "
                    "mean log2(test) − mean log2(reference).\n"
                    "- **Normalization:** shifts each sample so the sample medians (or means) line up. It corrects "
                    "for different loading or instrument response.\n"
                    "- **Imputation:** fills the remaining missing values. The method you pick is the method that runs.\n\n"
                    "**Choosing an imputation method**\n\n"
                    "| Your situation | Good choices |\n"
                    "|---|---|\n"
                    "| Missing values are mostly low-abundance proteins (typical for DDA label-free) | "
                    "Perseus (PI), MinProb, MinDet, QRILC, 1/5 minimum |\n"
                    "| Missing values look random (often DIA data, or few missing values) | "
                    "KNN, BPCA, SVD, LLS, RF (need R) |\n"
                    "| You will use limma and prefer not to invent values | None — limma uses only measured values |\n\n"
                    "Methods marked **built-in** run inside this app. Methods marked **needs R** run the NAguideR "
                    "code in R; they work in the Windows/macOS/Docker builds, which ship R, but not on a server "
                    "without R. The bar chart below shows which situation your data is in."
                )
                profile = missingness_profile_lfq(expr_raw_current)
                if profile is not None:
                    pc1, pc2 = st.columns([0.45, 0.55])
                    with pc1:
                        fig_m, ax_m = plt.subplots(figsize=(4.6, 2.4))
                        ax_m.bar(profile["Intensity group"], profile["% missing"], color="#6b8fb5")
                        ax_m.set_ylabel("% missing", fontsize=8, fontweight="normal")
                        ax_m.set_xlabel("Proteins grouped by mean intensity", fontsize=8, fontweight="normal")
                        ax_m.tick_params(axis="both", labelsize=7)
                        for _lbl in ax_m.get_xticklabels() + ax_m.get_yticklabels():
                            _lbl.set_fontweight("normal")
                        sns.despine(ax=ax_m)
                        fig_m.tight_layout()
                        show_figure(fig_m)
                        plt.close(fig_m)
                    with pc2:
                        st.info(missingness_verdict_lfq(profile))

            pcol1, pcol2, pcol3 = st.columns(3, gap="large")
            with pcol1:
                if n_contam:
                    drop_contam = st.checkbox(
                        f"Remove contaminants/decoys ({n_contam:,} rows)",
                        key=_pw("pre_drop_contaminants", True),
                        help="Rows flagged by the search engine: " + contam_desc,
                    )
                    ss["pre_drop_contaminants"] = bool(drop_contam)
                pre_zero = st.checkbox("Treat 0 as missing (NA)", key=_pw("pre_treat_zero", True))
                ss["pre_treat_zero"] = bool(pre_zero)
                pre_presence_filter = st.checkbox(
                    "Filter sparse proteins before imputation", key=_pw("pre_presence_filter", True)
                )
                ss["pre_presence_filter"] = bool(pre_presence_filter)
                rule_labels = {
                    "OR: total samples OR one group": "or",
                    "Total samples only": "all_only",
                    "At least one group only": "group_only",
                    "AND: total samples AND one group": "and",
                }
                if pre_presence_filter:
                    presence_min_frac = st.slider(
                        "Presence threshold", 0.05, 1.00, step=0.05,
                        key=_pw("pre_presence_min_frac", 0.40),
                        help="Fraction of samples (or of one group's samples) that must have a measured value.",
                    )
                    ss["pre_presence_min_frac"] = float(presence_min_frac)
                    rule_from_key = {v: k for k, v in rule_labels.items()}
                    if "_w_pre_presence_rule" not in ss:
                        ss["_w_pre_presence_rule"] = rule_from_key.get(ss.get("pre_presence_rule", "or"), list(rule_labels)[0])
                    presence_rule_label = st.selectbox(
                        "Presence rule", list(rule_labels.keys()), key="_w_pre_presence_rule",
                        help="'At least one group' keeps proteins seen in one condition but absent in another "
                             "(often the most interesting ones).",
                    )
                    presence_rule_key = rule_labels[presence_rule_label]
                    ss["pre_presence_rule"] = presence_rule_key
                else:
                    presence_min_frac = float(ss.get("pre_presence_min_frac", 0.40))
                    presence_rule_key = ss.get("pre_presence_rule", "or")

            with pcol2:
                pre_log2 = st.checkbox(
                    "Log2 transform", key=_pw("pre_log2", True),
                    help="Keep this on. Statistics and batch correction need log2 values.",
                )
                ss["pre_log2"] = bool(pre_log2)
                normalization_options = ["None", "Median centering (log2)", "Mean centering (log2)"]
                normalization_method = st.selectbox(
                    "Normalization method", normalization_options,
                    key=_pw("pre_normalization_method", "Median centering (log2)", normalization_options),
                    disabled=not pre_log2,
                    help="Median centering is the safer default: it is not pulled by a few very bright proteins.",
                )
                ss["pre_normalization_method"] = normalization_method
                if not pre_log2:
                    normalization_method = "None"
                    st.warning("Normalization and statistics need log2 values. Turn log2 back on before testing.")

            with pcol3:
                family_options = [BUILTIN_FAMILY, "All methods", "Single value", "Global structure", "Local similarity"]
                imputation_family = st.selectbox(
                    "Show imputation methods", family_options,
                    key=_pw("pre_imputation_family", "All methods", family_options),
                    help="Filter the list below. NAguideR groups methods into single-value, global-structure and "
                         "local-similarity families.",
                )
                ss["pre_imputation_family"] = imputation_family
                filtered_methods = [
                    m["label"] for m in IMPUTATION_METHODS
                    if imputation_family == "All methods"
                    or (imputation_family == BUILTIN_FAMILY and m["engine"] == "python")
                    or m["family"] == imputation_family
                ]
                imputation_options = [IMPUTE_NONE] + filtered_methods
                current_imp = ss.get("_w_pre_imputation_method", ss.get("pre_imputation_method", DEFAULT_IMPUTATION_METHOD))
                if current_imp not in imputation_options and current_imp in IMPUTATION_BY_LABEL:
                    # Keep the user's choice visible even when the family filter would hide it.
                    imputation_options.insert(1, current_imp)
                r_base_ok, r_base_msg = r_backend_available_lfq()

                def _imp_fmt(label):
                    m = IMPUTATION_BY_LABEL.get(label)
                    if not m:
                        return label
                    if m["engine"] == "python":
                        return f"{label}  · built-in"
                    return f"{label}  · needs R" + ("" if r_base_ok else " (R not found)")

                imputation_method = st.selectbox(
                    "Missing-value imputation", imputation_options,
                    key=_pw("pre_imputation_method", DEFAULT_IMPUTATION_METHOD, imputation_options),
                    format_func=_imp_fmt,
                    help="The method you pick here is the one that runs. Open **Help: what each step does** "
                         "above to choose.",
                )
                ss["pre_imputation_method"] = imputation_method
                mmeta = IMPUTATION_BY_LABEL.get(imputation_method)
                if mmeta:
                    st.caption(
                        f"Runs: **{imputation_engine_text(imputation_method)}** · Speed: {mmeta['speed']} · "
                        f"Suited when missing = {mmeta['assumes']}"
                    )

            pi_width = 0.3
            pi_downshift = 1.8
            rf_ntree = 20
            if imputation_method == "Perseus imputation (PI)":
                acol1, acol2, _ = st.columns([1, 1, 2])
                with acol1:
                    pi_width = st.number_input("PI width (x SD)", min_value=0.01, max_value=2.0, step=0.05,
                                               key=_pw("pre_pi_width", 0.3))
                    ss["pre_pi_width"] = float(pi_width)
                with acol2:
                    pi_downshift = st.number_input("PI downshift (x SD)", min_value=0.0, max_value=5.0, step=0.1,
                                                   key=_pw("pre_pi_downshift", 1.8))
                    ss["pre_pi_downshift"] = float(pi_downshift)
            elif imputation_method == "Random forest (RF)":
                acol1, _ = st.columns([1, 3])
                with acol1:
                    rf_ntree = st.number_input("RF number of trees", min_value=10, max_value=1000, step=10,
                                               key=_pw("pre_rf_ntree", 20))
                    ss["pre_rf_ntree"] = int(rf_ntree)

            # Is the selected method able to run here?
            method_ready, method_msg = True, ""
            if mmeta and mmeta["engine"] == "R":
                if not r_base_ok:
                    method_ready = False
                    method_msg = (
                        f"**{imputation_method}** needs R, and R was not found here ({r_base_msg}). "
                        "Pick a **built-in** method (for example Perseus (PI), MinProb or the 1/5 minimum rule), "
                        "or run this method in the Windows/macOS/Docker build, which includes R."
                    )
                else:
                    method_ready, detail = r_method_status_lfq(imputation_method)
                    if not method_ready:
                        method_msg = (
                            f"R was found, but **{imputation_method}** cannot run: the R package "
                            f"'{mmeta['package']}' is not installed. Pick another method, or install the package "
                            f"(install_naguider_r_dependencies.R).\n\nDetails: {detail[-600:]}"
                        )

            setup_col, run_col = st.columns([0.35, 0.65])
            with setup_col:
                if mmeta and mmeta["engine"] == "R":
                    if st.button("Re-check R setup", width="stretch", key="check_naguider_r_lfq",
                                 help="Run the R package check again (for example after installing a package)."):
                        ok, msg = r_method_status_lfq(imputation_method, refresh=True)
                        method_ready = ok
                        (st.success if ok else st.error)(msg)
                    elif method_ready:
                        st.caption(":green[R and the required package are ready.]")
            with run_col:
                run_preprocessing = st.button(
                    "Run Normalization + Imputation",
                    type="primary",
                    width="stretch",
                    key="run_preprocessing_lfq",
                    disabled=not method_ready,
                )
            if not method_ready:
                st.warning(method_msg)

            preprocessing_signature = (
                tuple(ss.get("global_all_groups", [])),
                bool(drop_contam), bool(pre_zero), bool(pre_presence_filter), float(presence_min_frac), str(presence_rule_key),
                bool(pre_log2), str(normalization_method), str(imputation_method),
                float(pi_width), float(pi_downshift), int(rf_ntree),
            )

            if run_preprocessing:
                try:
                    work = expr_raw_current.copy()
                    if pre_zero:
                        work = work.replace(0, np.nan)

                    if pre_presence_filter:
                        before_n = work.shape[0]
                        work = filter_by_presence_rule(
                            df=work,
                            all_samples=all_pretty_samples,
                            group_samples=pretty_group_samples,
                            min_frac=presence_min_frac,
                            presence_rule=presence_rule_key,
                        )
                        removed_n = before_n - work.shape[0]
                    else:
                        removed_n = 0

                    if pre_log2:
                        nonpositive = int(((work <= 0) & work.notna()).sum().sum())
                        if nonpositive:
                            st.warning(f"{nonpositive:,} non-positive observed values were converted to NA before log2 transformation.")
                        work = work.where(work > 0)
                        work = np.log2(work)
                    transformed = work.copy()

                    normalized = normalize_lfq_log2(work, normalization_method if pre_log2 else "None")
                    missing_before = int(normalized.isna().sum().sum())

                    if imputation_method == IMPUTE_NONE:
                        imputed = normalized.copy()
                    elif IMPUTATION_BY_LABEL[imputation_method]["engine"] == "python":
                        with st.spinner(f"Imputing: {imputation_method} ..."):
                            imputed = impute_builtin_lfq(
                                normalized, imputation_method, transformed=transformed,
                                log2_scale=bool(pre_log2), pi_width=float(pi_width), pi_downshift=float(pi_downshift),
                            )
                    else:
                        with st.spinner(f"Running NAguideR method in R: {imputation_method} ..."):
                            imputed = run_naguider_imputation_lfq(
                                normalized,
                                method_label=imputation_method,
                                pi_width=pi_width,
                                pi_downshift=pi_downshift,
                                rf_ntree=int(rf_ntree),
                            )
                    missing_after = int(imputed.isna().sum().sum())

                    ss["expr_normalized"] = normalized.copy()
                    ss["expr_imputed"] = imputed.copy()
                    ss["expr_pre_batch"] = imputed.copy()
                    ss["expr_processed"] = imputed.copy()
                    ss["expr_final"] = imputed.copy()
                    ss["preprocessing_applied"] = True
                    ss["preprocessing_run_signature"] = preprocessing_signature
                    ss["imputation_applied_method"] = imputation_method
                    ss["imputation_applied_engine"] = imputation_engine_text(imputation_method)
                    ss["normalization_applied_method"] = normalization_method if pre_log2 else "None"
                    ss["preprocessing_dirty"] = False
                    ss["batch_correction_applied"] = False
                    ss["batch_correction_applied_method"] = "None"
                    ss["batch_correction_run_signature"] = None
                    ss["diff_results"] = None
                    ss.pop("stat_method_label", None)
                    ss.pop("diff_pair_labels", None)
                    ss["filtered_df"] = None
                    ss["filtered_ready"] = False
                    ss.pop("qc_data_source_lfq", None)  # QC below then shows the new matrix
                    ss["tp_preprocessing_label"] = describe_preprocessing_lf(
                        drop_contam=drop_contam, n_contam=n_contam, pre_zero=pre_zero,
                        presence=(presence_min_frac, presence_rule_key) if pre_presence_filter else None,
                        removed_n=removed_n, pre_log2=pre_log2, normalization=normalization_method if pre_log2 else "None",
                        imputation=imputation_method, missing_before=missing_before, missing_after=missing_after,
                        n_proteins=imputed.shape[0],
                    )

                    st.success(
                        f"Preprocessing complete: {imputed.shape[0]:,} proteins kept; "
                        f"{removed_n:,} sparse proteins removed; missing values {missing_before:,} → {missing_after:,} "
                        f"({imputation_engine_text(imputation_method)})."
                    )
                    if missing_after and imputation_method != IMPUTE_NONE:
                        st.warning(
                            f"{missing_after:,} values are still missing (proteins with no measured value to work from). "
                            "Statistics will skip them; ComBat needs a complete matrix."
                        )
                except Exception as e:
                    st.error(f"Preprocessing failed: {e}")

            if ss.get("preprocessing_applied", False):
                if ss.get("preprocessing_run_signature") != preprocessing_signature:
                    ss["preprocessing_dirty"] = True
                    st.warning("Preprocessing settings have changed. Click **Run Normalization + Imputation** to update the processed matrix before statistics.")
                else:
                    ss["preprocessing_dirty"] = False
                    st.success(
                        f"Current matrix: {ss['expr_processed'].shape[0]:,} proteins · "
                        f"{ss.get('normalization_applied_method', 'None')} · imputation: "
                        f"{ss.get('imputation_applied_method', 'None')} ({ss.get('imputation_applied_engine', '')})"
                    )

        # ------------------------------------------------------------------
        # Optional batch correction, right after normalization/imputation (as in the glyco apps).
        # ------------------------------------------------------------------
        st.markdown("#### Step 2 — Optional Technical Batch Correction")
        help_popover(
            "Use this only for known technical batches/runs. Look at PCA in the QC plots below first. "
            "ComBat preserves the biological group as a categorical covariate.",
            label="When to use this",
        )

        if not ss.get("preprocessing_applied", False) or not isinstance(ss.get("expr_imputed"), pd.DataFrame):
            st.info("Run Normalization + Imputation first.")
        elif not ss.get("pre_log2", True):
            st.warning("Batch correction in this workflow requires log2-transformed abundances.")
        else:
            if "_enable_batch_correction_widget" not in ss:
                ss["_enable_batch_correction_widget"] = bool(ss.get("enable_batch_correction", False))
            apply_batch = st.toggle(
                "Apply Batch Effect Correction",
                key="_enable_batch_correction_widget",
                help="Define technical batches only after reviewing normalized/imputed QC.",
            )
            ss["enable_batch_correction"] = bool(apply_batch)

            if not apply_batch:
                ss["batch_correction_applied"] = False
                ss["batch_correction_applied_method"] = "None"
                ss["expr_pre_batch"] = ss["expr_imputed"].copy()
                ss["expr_processed"] = ss["expr_imputed"].copy()
                ss["expr_final"] = ss["expr_imputed"].copy()
                st.caption("Batch correction is off.")
            else:
                bcol1, bcol2 = st.columns([0.35, 0.65], gap="large")
                with bcol1:
                    batch_methods = [
                        "ComBat (Empirical Bayes)",
                        "Median Centering",
                        "Mean Centering",
                        "Standardize (Mean + Variance)",
                    ]
                    previous_method = ss.get("batch_method_ui", "ComBat (Empirical Bayes)")
                    if previous_method not in batch_methods:
                        previous_method = batch_methods[0]
                    batch_method = st.selectbox(
                        "Batch Correction Method",
                        batch_methods,
                        index=batch_methods.index(previous_method),
                        key="batch_method_ui_sel",
                    )
                    ss["batch_method_ui"] = batch_method
                    previous_n = int(ss.get("global_n_batches", 2) or 2)
                    if previous_n not in [2, 3, 4]:
                        previous_n = 2
                    num_batches = st.radio(
                        "Number of Batches", [2, 3, 4], index=[2, 3, 4].index(previous_n), horizontal=True,
                        key="num_batches_ui",
                    )
                    ss["global_n_batches"] = num_batches

                with bcol2:
                    batch_allowed_samples = list(ss.get("global_all_groups", []))
                    stored_batch_samples = ss.get("global_batch_samples", []) or []
                    batch_samples = []
                    selected_so_far = []
                    for b in range(num_batches):
                        key = f"batch_sel_{b}"
                        previous = ss.get(key, stored_batch_samples[b] if b < len(stored_batch_samples) else [])
                        previous = _sanitize_lf(previous, batch_allowed_samples)
                        available = [c for c in batch_allowed_samples if c not in selected_so_far or c in previous]
                        previous = _sanitize_lf(previous, available)
                        ss[key] = previous
                        b_cols = st.multiselect(
                            f"Batch {b + 1} Samples",
                            available,
                            format_func=lambda x: pretty_labels.get(x, x),
                            key=key,
                        )
                        b_cols = _sanitize_lf(b_cols, batch_allowed_samples)
                        batch_samples.append(b_cols)
                        selected_so_far = _uniq_lf(selected_so_far + b_cols)

                    assigned = _uniq_lf([c for cols in batch_samples for c in cols])
                    unassigned = [c for c in batch_allowed_samples if c not in assigned]
                    nonempty = [cols for cols in batch_samples if cols]
                    if unassigned:
                        st.warning("Unassigned samples: " + ", ".join(pretty_labels.get(c, c) for c in unassigned))
                    if len(nonempty) < 2:
                        st.warning("At least two non-empty technical batches are required.")

                    ss["global_batch_samples"] = batch_samples
                    ss["global_batch_labels"] = [f"Batch {i+1}" for i in range(num_batches)]

                    translated_batches = [
                        [pretty_labels.get(c, c) for c in cols]
                        for cols in batch_samples
                    ]
                    batch_signature = (
                        ss.get("preprocessing_run_signature"), batch_method, int(num_batches),
                        tuple(tuple(cols) for cols in batch_samples),
                    )

                    # Never keep using a correction generated from old batch assignments/methods.
                    if (
                        ss.get("batch_correction_applied", False)
                        and ss.get("batch_correction_run_signature") != batch_signature
                    ):
                        ss["batch_correction_applied"] = False
                        ss["batch_correction_applied_method"] = "None"
                        ss["batch_correction_run_signature"] = None
                        ss["expr_pre_batch"] = ss["expr_imputed"].copy()
                        ss["expr_processed"] = ss["expr_imputed"].copy()
                        ss["expr_final"] = ss["expr_imputed"].copy()
                        ss["diff_results"] = None
                        st.warning("Batch settings changed. The previous correction was removed; run batch correction again.")

                    can_run_batch = not unassigned and len(nonempty) >= 2
                    if st.button(
                        "Run Batch Correction",
                        type="primary",
                        disabled=not can_run_batch,
                        width="stretch",
                        key="run_batch_correction_btn_lfq",
                    ):
                        corrected = apply_batch_correction(
                            ss["expr_imputed"],
                            translated_batches,
                            method=batch_method,
                            biological_groups=_group_map_pretty_lfq(pretty_labels),
                        )
                        if not ss.get("batch_correction_last_error"):
                            ss["expr_pre_batch"] = ss["expr_imputed"].copy()
                            ss["expr_processed"] = corrected.copy()
                            ss["expr_final"] = corrected.copy()
                            ss["batch_correction_applied"] = True
                            ss["batch_correction_applied_method"] = batch_method
                            ss["batch_correction_run_signature"] = batch_signature
                            ss["diff_results"] = None
                            st.success(
                                f"{batch_method} applied. The box plot and the QC plots below use the corrected matrix."
                            )

                if ss.get("batch_correction_applied", False):
                    st.success(f"Current final matrix includes {ss.get('batch_correction_applied_method', 'batch correction')}.")

        # ------------------------------------------------------------------
        # Samples before / after normalization (and batch correction)
        # ------------------------------------------------------------------
        if isinstance(ss.get("expr_normalized"), pd.DataFrame) and ss.get("preprocessing_applied", False):
            st.divider()
            st.markdown("#### Samples before and after normalization")
            help_popover(
                "Each box is one sample (log2 intensity of the proteins measured in every sample, before "
                "imputation). Boxes at different heights mean unequal loading. After normalization they "
                "should line up. The last panel shows the batch-corrected matrix when batch correction is on.",
            )
            _group_of = {
                pretty_labels.get(c, c): ss["global_group_labels"][i]
                for i, cols in enumerate(ss["global_group_samples"]) for c in cols
            }
            _samples = [pretty_labels.get(c, c) for c in ss["global_all_groups"]]
            _raw_log = to_log2_for_display(expr_raw_current, False)
            _panels = [("Before normalization (raw, log2)", _raw_log)]
            _norm = ss["expr_normalized"]
            _norm_disp = to_log2_for_display(_norm, bool(ss.get("pre_log2", True)))
            _panels.append((f"After normalization ({ss.get('normalization_applied_method', '')})", _norm_disp))
            if ss.get("batch_correction_applied", False) and isinstance(ss.get("expr_processed"), pd.DataFrame):
                _bc = to_log2_for_display(ss["expr_processed"], bool(ss.get("pre_log2", True)))
                # imputed values would hide loading differences; show measured cells only
                _bc = _bc.where(_norm_disp.reindex(index=_bc.index, columns=_bc.columns).notna())
                _panels.append((f"After batch correction ({ss.get('batch_correction_applied_method', '')})", _bc))
            bx_l, bx_r = st.columns([0.62, 0.38])
            with bx_l:
                _fig = loading_boxplot_figure(_panels, _samples, group_of=_group_of,
                                              palette=ss.get("pca_palette") or None, ylabel="log$_2$ intensity")
                show_figure(_fig)
                plt.close(_fig)
                ss["report_norm_fig"] = _fig
                add_plot_download_buttons(_fig, "LFQ_protein_sample_loading_normalization")

        # ------------------------------------------------------------------
        # QC after normalization/imputation, with raw and before/after views.
        # ------------------------------------------------------------------
        st.divider()
        st.markdown("#### Quality Control Plots")
        design_rows = []
        for i, cols in enumerate(ss["global_group_samples"]):
            for c in cols:
                design_rows.append({"Sample": pretty_labels[c], "Group": ss["global_group_labels"][i]})
        design_df = pd.DataFrame(design_rows)

        qc_sources = {"Raw selected abundances": expr_raw_current}
        if isinstance(ss.get("expr_normalized"), pd.DataFrame):
            qc_sources["Normalized (before imputation)"] = ss["expr_normalized"]
        if isinstance(ss.get("expr_imputed"), pd.DataFrame) and ss.get("imputation_applied_method") != IMPUTE_NONE:
            qc_sources["Imputed (before batch correction)"] = ss["expr_imputed"]
        if ss.get("batch_correction_applied", False) and isinstance(ss.get("expr_processed"), pd.DataFrame):
            qc_sources["After batch correction"] = ss["expr_processed"]

        left_qc, right_qc = st.columns([0.35, 0.65], gap="large")
        with left_qc:
            with st.container(border=True):
                source_names = list(qc_sources.keys())
                current_source = ss.get("qc_data_source_lfq", source_names[-1])
                if current_source not in source_names:
                    current_source = source_names[-1]
                    ss["qc_data_source_lfq"] = current_source
                qc_source_name = st.selectbox(
                    "Data Source",
                    source_names,
                    index=source_names.index(current_source),
                    key="qc_data_source_lfq",
                )
                qc_target = qc_sources[qc_source_name]

                qc_mode = st.radio(
                    "Select QC Plot",
                    ["PCA", "Density", "Correlation Heatmap", "QC Heatmap", "Boxplot", "Missing Values", "Dendrogram"],
                    key="qc_plot_type",
                )

                topn = 50
                if qc_mode == "PCA":
                    st.divider()
                    st.markdown("**PCA Display Options**")
                    n_comps = max(2, min(10, qc_target.shape[0], qc_target.shape[1]))
                    pc_cols = [f"PC{i+1}" for i in range(n_comps)]
                    col_x, col_y = st.columns(2)
                    with col_x:
                        ss["pca_x"] = st.selectbox("X-axis Component", pc_cols, index=0, key="pca_x_ui")
                    with col_y:
                        ss["pca_y"] = st.selectbox("Y-axis Component", pc_cols, index=1 if len(pc_cols) > 1 else 0, key="pca_y_ui")
                    colA, colB = st.columns(2)
                    with colA:
                        ss["pca_hide_outliers"] = st.checkbox("Hide outliers", value=False, key="pca_hide_outliers_ui")
                        ss["pca_draw_ellipses"] = st.checkbox("Draw ellipses", value=True, key="pca_draw_ellipses_ui")
                    with colB:
                        ss["pca_label_outliers"] = st.checkbox("Label outliers", value=True, key="pca_label_outliers_ui")
                    ss["pca_zoom_q"] = st.slider("Zoom (quantile)", 0.90, 1.0, 1.0, 0.01, key="pca_zoom_q_ui")

                    unique_groups = design_df["Group"].unique()
                    default_colors = sns.color_palette("Set2", n_colors=max(1, len(unique_groups))).as_hex()
                    pca_palette = {}
                    if len(unique_groups):
                        st.markdown("**Group Colors**")
                        color_cols = st.columns(len(unique_groups))
                        for idx, grp in enumerate(unique_groups):
                            with color_cols[idx]:
                                pca_palette[grp] = st.color_picker(grp, default_colors[idx], key=f"pca_color_{grp}_ui")
                    ss["pca_palette"] = pca_palette

                elif qc_mode == "QC Heatmap":
                    topn = st.slider("Top N variable proteins", 10, 200, 50, key="qc_topn_proc")
                    unique_groups = design_df["Group"].unique()
                    default_colors = sns.color_palette("Set2", n_colors=max(1, len(unique_groups))).as_hex()
                    qc_hm_palette = {}
                    for idx, grp in enumerate(unique_groups):
                        qc_hm_palette[grp] = st.color_picker(
                            f"Color for {grp}", default_colors[idx], key=f"qc_hm_color_{grp}"
                        )
                    ss["qc_hm_palette"] = qc_hm_palette

        with right_qc:
            qc_target = qc_sources[qc_source_name]
            if qc_mode == "PCA":
                pca_input = qc_target.copy().replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="all")
                # PCA needs a complete matrix. Fill only for the QC calculation; the stored matrix is unchanged.
                pca_input = pca_input.apply(lambda r: r.fillna(r.median()), axis=1).dropna(axis=0, how="any")
                if pca_input.shape[0] < 2 or pca_input.shape[1] < 2:
                    st.warning("Not enough complete information to calculate PCA for this data source.")
                else:
                    create_pca_plot(
                        df=pca_input,
                        group_samples=pretty_group_samples,
                        group_labels=ss["global_group_labels"],
                        title=f"PCA — {qc_source_name}",
                        pc_x=ss.get("pca_x", "PC1"),
                        pc_y=ss.get("pca_y", "PC2"),
                        hide_outliers=ss.get("pca_hide_outliers", False),
                        label_outliers=ss.get("pca_label_outliers", True),
                        draw_ellipses=ss.get("pca_draw_ellipses", False),
                        zoom_q=ss.get("pca_zoom_q", 1.0),
                        palette=ss.get("pca_palette", None),
                    )

            elif qc_mode == "Density":
                # Canvas, line weight, palette and axis titles as the glyco
                # density plot has them.
                fig, ax = plt.subplots(figsize=figure_style.DENSITY_FIGSIZE)
                density_samples = list(qc_target.columns)
                density_colors = sns.color_palette("husl", n_colors=max(1, len(density_samples)))
                for colour, sample in zip(density_colors, density_samples):
                    vals = qc_target[sample].replace([np.inf, -np.inf], np.nan).dropna()
                    if len(vals) >= 2:
                        sns.kdeplot(vals, ax=ax, label=sample, lw=2.0, alpha=0.7, color=colour)
                figure_style.finalize_density(
                    fig, ax, f"Log2 Abundance Density per Sample \u2014 {qc_source_name}")
                show_figure(fig)
                ss["report_density_proc_fig"] = fig
                add_plot_download_buttons(fig, "density_plot")

            elif qc_mode == "Correlation Heatmap":
                fig, ax = plt.subplots(figsize=(7, 6))
                sns.heatmap(qc_target.corr(), cmap="vlag", ax=ax, cbar_kws={"shrink": 0.5})
                ax.set_title(qc_source_name)
                show_figure(fig)
                ss["report_corr_fig"] = fig
                add_plot_download_buttons(fig, "correlation_heatmap")

            elif qc_mode == "QC Heatmap":
                var = qc_target.var(axis=1, skipna=True)
                top_idx = var.nlargest(topn).index
                hm = qc_target.loc[top_idx].copy().replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="all")
                z = hm.sub(hm.mean(axis=1), axis=0).div(hm.std(axis=1), axis=0)
                z = z.apply(lambda r: r.fillna(r.median()), axis=1).fillna(0.0)
                if not np.isfinite(z.to_numpy()).all():
                    st.error("QC heatmap contains non-finite values.")
                else:
                    sample_to_group = design_df.set_index("Sample")["Group"]
                    unique_groups = design_df["Group"].unique()
                    fallback_colors = {
                        g: c for g, c in zip(unique_groups, sns.color_palette("Set2", len(unique_groups)).as_hex())
                    }
                    group_palette = ss.get("qc_hm_palette", fallback_colors)
                    col_colors = pd.Series(z.columns).map(sample_to_group).map(group_palette).values
                    # Canvas and tree styling as the glyco QC heatmap has them.
                    fig = sns.clustermap(
                        z, cmap="vlag", col_colors=col_colors,
                        figsize=(figure_style.QC_CLUSTERMAP_WIDTH, 10),
                        xticklabels=True, yticklabels=True,
                        tree_kws=figure_style.CLUSTERMAP_TREE_KWS,
                    )
                    handles = [
                        mpatches.Patch(color=group_palette[g], label=g)
                        for g in unique_groups if g in group_palette
                    ]
                    figure_style.finalize_qc_clustermap(
                        fig,
                        cbar_label="Z-score",
                        legend_handles=handles,
                        xlabel="Samples",
                        ylabel="",
                    )
                    show_figure(fig.fig)
                    ss["report_qc_heatmap_fig"] = fig.fig
                    add_plot_download_buttons(fig.fig, "qc_heatmap")

            elif qc_mode == "Boxplot":
                fig, ax = plt.subplots(figsize=(10, 4))
                sns.boxplot(data=qc_target, ax=ax)
                ax.set_title(qc_source_name)
                ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
                show_figure(fig)
                ss["report_qc_boxplot_fig"] = fig
                add_plot_download_buttons(fig, "qc_boxplot")

            elif qc_mode == "Missing Values":
                miss = qc_target.isna().mean() * 100
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.barplot(x=miss.index, y=miss.values, ax=ax)
                ax.set_title(f"% Missing Values — {qc_source_name}")
                plt.xticks(rotation=45, ha="right")
                show_figure(fig)
                ss["report_qc_missing_fig"] = fig
                add_plot_download_buttons(fig, "missing_values")

            elif qc_mode == "Dendrogram":
                X = qc_target.T.copy().replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
                X = X.loc[:, X.std(axis=0) > 0].apply(lambda c: c.fillna(c.median()), axis=0).fillna(0.0)
                if X.shape[0] < 2 or X.shape[1] < 2:
                    st.warning("Not enough data to build dendrogram.")
                else:
                    Z = linkage(X.to_numpy(), method="ward")
                    # Width grows with the sample count and the leaf labels
                    # shrink, as in the glyco dendrogram.
                    dendro_labels = [str(s) for s in X.index.tolist()]
                    fig, ax = plt.subplots(
                        figsize=figure_style.dendrogram_figsize(len(dendro_labels)))
                    dendrogram(
                        Z,
                        labels=dendro_labels,
                        ax=ax,
                        leaf_rotation=figure_style.DENDROGRAM_LEAF_ROTATION,
                        leaf_font_size=figure_style.dendrogram_leaf_fontsize(len(dendro_labels)),
                        color_threshold=None,
                        above_threshold_color=figure_style.DENDROGRAM_ABOVE_THRESHOLD_COLOR,
                    )
                    dendro_group_of = {}
                    for grp_label, grp_cols in zip(ss.get("global_group_labels", []),
                                                   ss.get("global_group_samples", [])):
                        for c in grp_cols:
                            dendro_group_of[pretty_labels.get(c, c)] = grp_label
                    dendro_palette = figure_style.group_colors(
                        [g for g in ss.get("global_group_labels", []) if g],
                        figure_style.BOXPLOT_GROUP_COLORS)
                    leaf_colors = {
                        name: dendro_palette.get(dendro_group_of.get(name), "#333333")
                        for name in dendro_labels
                    }
                    figure_style.finalize_dendrogram(
                        ax, distance_label="Distance (ward)", xlabel="Samples",
                        leaf_colors=leaf_colors)
                    fig.tight_layout()
                    show_figure(fig)
                    ss["report_dendrogram_fig"] = fig
                    add_plot_download_buttons(fig, "dendrogram")


    # =========================================================================
    # PILLAR 3: STATISTICAL ANALYSIS SUITE
    # =========================================================================
    if ss["show_suite"]:
        if not ss.get("preprocessing_applied", False) or ss.get("expr_processed") is None or ss["expr_processed"].empty:
            st.warning("Run normalization + imputation in 'Preprocessing, QC & Batch Correction' first.")
            st.stop()

        applied_signature = ss.get("preprocessing_run_signature")
        current_sample_signature = tuple(ss.get("global_all_groups", []))
        if not applied_signature or tuple(applied_signature[0]) != current_sample_signature:
            st.error("The selected samples/groups changed after preprocessing. Re-run normalization + imputation before statistics.")
            st.stop()
        if ss.get("preprocessing_dirty", False):
            st.error("Preprocessing settings changed after the last run. Re-run normalization + imputation before statistics.")
            st.stop()

        if not ss.get("pre_log2", True):
            st.error("Differential analysis requires the log2 preprocessing option to be enabled.")
            st.stop()
        tabs = st.tabs(["Differential Analysis", "Results Visualization", "Pathway Enrichment"])
        with tabs[0]:
            expr = ss["expr_processed"]
            groups = [[pretty_labels[c] for c in gcols] for gcols in ss["global_group_samples"]]
            labels = ss["global_group_labels"]
            ctrl_idx = ss["global_control_group_idx"]
            active = [(lbl, cols, i) for i, (lbl, cols) in enumerate(zip(labels, groups)) if cols]

            with st.expander("Current global groups (read-only)", expanded=False):
                st.write(f"**Number of groups:** {ss['global_n_groups']}")
                control_label = labels[ctrl_idx] if ctrl_idx < len(labels) else "Unknown"
                st.write(f"**Reference group (Baseline):** {control_label}")
                for i, (lbl, cols) in enumerate(zip(labels, groups), start=1):
                    st.write(f"**Group {i} — {lbl}:** {len(cols)} samples")
                    st.caption(", ".join([str(c) for c in cols]) if cols else "(empty)")
            if len(active) < 2:
                st.error("Need at least 2 non-empty groups to run stats. Check Section ①.")
                st.stop()
            with st.container(border=True):
                st.markdown("#### Test Parameters and Execution")
                st.markdown(
                    "<p class='subtitle-text'>Configure the parameters for identifying differentially "
                    "abundant proteins. Expand the guide below for a detailed explanation of each setting.</p>",
                    unsafe_allow_html=True
                )

                with st.expander("Which test should I use?", expanded=False):
                    st.markdown(
                        "- **limma moderated t-test (recommended):** label-free studies usually have 3–6 samples per "
                        "group. With so few values, ordinary t-tests give many false hits (tiny variance by chance) and "
                        "miss real ones. limma borrows variance information from all proteins (empirical Bayes), which "
                        "makes the test more reliable and more powerful. It also copes with missing values: it fits each "
                        "protein on the values that were measured.\n"
                        "- **Welch / Student t-test:** classic tests, fine with many replicates. Welch does not assume "
                        "equal spread in both groups.\n"
                        "- **Paired tests:** only when samples are matched (same patient before/after) and listed in the "
                        "same order in both groups.\n"
                        "- **Mann-Whitney / Wilcoxon:** rank tests; with 3 vs 3 samples they cannot reach small p-values.\n"
                        "- **Three groups:** the limma F-test asks *does any group differ?* and also reports log2FC and "
                        "q-value for every pair. One-way ANOVA is the classical version.\n\n"
                        "**Fully imputed groups:** if a protein was missing in a whole group and was imputed, its fold change "
                        "and p-value depend on the imputation method, not on a measurement. Check such proteins in the "
                        "Protein Profile view before reporting them.\n\n"
                        "**q-value** is the Benjamini-Hochberg adjusted p-value (false discovery rate)."
                    )

                st.caption(
                    f"Matrix: {ss.get('tp_preprocessing_label', '')} · Batch correction: "
                    f"{ss.get('batch_correction_applied_method', 'None')}. Change it in Preprocessing, QC & Batch Correction."
                )

                can_pairwise = len(active) >= 2
                can_anova = (len(active) == 3 and ss["global_n_groups"] == 3)
                labels_unique = len({lbl for lbl, _, _ in active}) == len(active)

                # No st.form on purpose: inside a form the options below would not
                # update when the design or the test is changed.
                DESIGN_TWO = "Two groups (pairwise)"
                DESIGN_THREE = "All three groups (limma F-test or ANOVA)"
                comparison_choices = [
                    DESIGN_TWO if can_pairwise else DESIGN_TWO + " — need ≥2 non-empty groups",
                    DESIGN_THREE if can_anova else DESIGN_THREE + " — need exactly 3 non-empty groups",
                ]
                if ss.get("stat_design") not in comparison_choices:
                    ss.pop("stat_design", None)
                comparison_type = st.radio(
                    "Select experimental design:",
                    comparison_choices,
                    index=1 if can_anova else 0,
                    horizontal=True,
                    key="stat_design",
                    help="Two groups: compares one pair and gives a fold change (volcano, waterfall, MA). "
                         "All three groups: tests whether any group differs; limma also reports every pair.",
                )
                is_pairwise_design = comparison_type.startswith(DESIGN_TWO)

                selected_pair = None
                pairs = {}
                specific_test = PAIRWISE_TESTS[_default_pairwise_test_index()]
                multigroup_test = MULTIGROUP_TESTS[0]
                limma_all_groups = True
                if is_pairwise_design:
                    if can_pairwise:
                        pairs = {
                            f"{labels[i]} vs {labels[j]}": (i, j)
                            for a, (_, _, i) in enumerate(active)
                            for (_, _, j) in active[a + 1:]
                        }
                        col1, col2 = st.columns(2)
                        with col1:
                            selected_pair = st.selectbox(
                                "Select pairwise comparison:", list(pairs.keys()), key="stat_pair",
                                help="log2FC is reported as the other group versus the reference group.",
                            )
                        with col2:
                            specific_test = st.selectbox(
                                "Select statistical test:", PAIRWISE_TESTS,
                                index=_default_pairwise_test_index(), key="stat_test",
                                help="\n\n".join(f"**{_t}**: {LF_TEST_HELP.get(_t, '')}" for _t in PAIRWISE_TESTS)
                                     + "\n\nNot sure? Open **Which test should I use?** above.",
                            )
                        if specific_test == LIMMA_T and len(active) > 2:
                            limma_all_groups = st.checkbox(
                                "Use all groups to estimate variance (recommended)", value=True,
                                key="stat_limma_all_groups",
                                help="Standard limma practice: the third group adds information about measurement "
                                     "noise and gives more power. Turn off to use only the two compared groups.",
                            )
                else:
                    selected_pair = "Three-group test"
                    if can_anova:
                        multigroup_test = st.radio(
                            "Select statistical test:", MULTIGROUP_TESTS, key="stat_multigroup_test",
                            captions=[
                                "Recommended. Stable with few replicates. Also gives log2FC and q-value for every pair of groups.",
                                "Classical test. Only says whether any group differs.",
                            ],
                            help=LF_TEST_HELP[LIMMA_F],
                        )
                    else:
                        st.warning("Define exactly three non-empty groups in Data Filtering & Group Specification.")

                min_n = 2
                if not (is_pairwise_design and specific_test == LIMMA_T) and not (not is_pairwise_design and multigroup_test == LIMMA_F):
                    min_n = int(st.number_input(
                        "Minimum measured values per group", min_value=2, max_value=10, value=2, step=1,
                        key="stat_min_n",
                        help="Proteins with fewer measured (or imputed) values in a group get no p-value.",
                    ))

                run_button = st.button(
                    "Run Analysis", type="primary", key="btn_run_diff_lf",
                    help="Run the selected test on the final preprocessed matrix.",
                )

                if run_button:
                    ss["filtered_df"] = None
                    ss["filtered_ready"] = False
                    try:
                        if not labels_unique:
                            raise ValueError("Group labels must be different from each other. Rename the groups in Data Filtering & Group Specification.")
                        meta_df = df.drop_duplicates(subset="RowID").set_index("RowID")
                        meta_cols = [c for c in ["GeneID", "Genes", "Description", "Accession", "Master Protein Accessions"] if c in meta_df.columns]
                        analysis_df = meta_df[meta_cols].join(expr, how="right").reset_index()

                        if is_pairwise_design:
                            if not can_pairwise or not selected_pair:
                                raise ValueError("Define at least two non-empty groups and pick a comparison.")
                            i, j = pairs[selected_pair]
                            c_i, t_i = (j, i) if ctrl_idx == j else (i, j)
                            control_lab, test_lab = labels[c_i], labels[t_i]
                            with st.spinner(f"Running {specific_test}..."):
                                if specific_test == LIMMA_T:
                                    diff_df = compute_diffexp_limma_lf(
                                        analysis_df, groups, labels, c_i, t_i, use_all_groups=limma_all_groups,
                                    )
                                else:
                                    diff_df = compute_diffexp_tp_lf(
                                        df=analysis_df, control_cols=groups[c_i], test_cols=groups[t_i],
                                        control_label=control_lab, test_label=test_lab, test_type=specific_test,
                                        min_n_per_group=min_n,
                                    )
                            method_label = f"{specific_test}: {test_lab} vs {control_lab}"
                            if specific_test == LIMMA_T and limma_all_groups and len(active) > 2:
                                method_label += " (variance from all groups)"
                            ss["diff_pair_labels"] = (control_lab, test_lab)
                        else:
                            if not can_anova:
                                raise ValueError("Provide exactly three non-empty groups for the three-group test.")
                            with st.spinner(f"Running {multigroup_test}..."):
                                if multigroup_test == LIMMA_F:
                                    diff_df = compute_diffexp_limma_f_lf(analysis_df, groups, labels, ctrl_idx)
                                else:
                                    diff_df = compute_diffexp_anova_tp_lf(
                                        df=analysis_df,
                                        group1_cols=groups[0], group2_cols=groups[1], group3_cols=groups[2],
                                        group1_label=labels[0], group2_label=labels[1], group3_label=labels[2],
                                        min_n_per_group=min_n,
                                    )
                            method_label = f"{multigroup_test}: {', '.join(labels[:3])}"
                            ss.pop("diff_pair_labels", None)

                        ss["diff_results"] = diff_df
                        ss["stat_method_label"] = method_label
                    except Exception as e:
                        st.error(f"Differential analysis failed: {e}")
            if ss.get("diff_results") is not None:
                _res = ss["diff_results"]
                _q = pd.to_numeric(_res["q-value"], errors="coerce") if "q-value" in _res.columns else pd.Series(dtype=float)
                st.success(
                    f"**{ss.get('stat_method_label', 'Differential analysis complete')}**: "
                    f"{len(_res):,} proteins in the results, {int((_q < 0.05).sum()):,} with q < 0.05."
                )
                if "AveExpr" in _res.columns:
                    if "F" in _res.columns:
                        help_popover(
                            "limma columns: **AveExpr** = mean log2 abundance; **F** = moderated F statistic; "
                            "**p-value / q-value** = does any group differ; **log2FC (B vs A)** and "
                            "**q-value (B vs A)** = each pair of groups (moderated t-test).", label="Column guide"
                        )
                    else:
                        help_popover(
                            "limma columns: **log2FC** = mean log2(test) − mean log2(reference); "
                            "**AveExpr** = mean log2 abundance; **t** = moderated t statistic; "
                            "**q-value** = Benjamini-Hochberg adjusted p-value.", label="Column guide"
                        )
                st.dataframe(_res, width="stretch")

                with st.expander("📥 Download Full Dataset (Unfiltered)", expanded=False):
                    download_diff_df = ss["diff_results"].copy()
                    dl_col1, dl_col2 = st.columns(2)

                    csv_diff = download_diff_df.to_csv(index=False).encode("utf-8")
                    with dl_col1:
                        add_bytes_download_button_tp_lf(
                            label="Download Results (CSV)",
                            data=csv_diff,
                            filename="differential_analysis_results_lfq_totalproteome.csv",
                            key="dl_diff_csv",
                            help_text="Download the complete differential-analysis table as CSV.",
                        )

                    buffer_diff = BytesIO()
                    with pd.ExcelWriter(buffer_diff, engine="openpyxl") as writer:
                        download_diff_df.to_excel(
                            writer,
                            index=False,
                            sheet_name="LFQ_Differential_Results",
                        )
                    with dl_col2:
                        add_bytes_download_button_tp_lf(
                            label="Download Results (Excel)",
                            data=buffer_diff.getvalue(),
                            filename="differential_analysis_results_lfq_totalproteome.xlsx",
                            key="dl_diff_xlsx",
                            help_text="Download the complete differential-analysis table as Excel.",
                        )
        # ---------------------------------------------------------------------
        # EXPLORE RESULTS TAB
        # ---------------------------------------------------------------------
        with tabs[1]:
            if ss.get("diff_results") is None:
                st.info("Run Differential Analysis first.")
            else:
                res = ss["diff_results"]
                expr = ss["expr_processed"]

                gene_col_name = next((c for c in ["GeneID", "Genes", "Gene", "Description"] if c in res.columns), None)
                accession_col_name = next((c for c in ["Accession", "Master Protein Accessions", "Protein Accessions", "Protein ID", "ProteinID", "Protein.IDs", "UniProt", "Uniprot"] if c in res.columns), None)

                left, right = st.columns([0.35, 0.65], gap="large")

                for key in ["show_volcano", "show_waterfall", "show_ma", "show_density", "show_heatmap",  "show_profile"]:
                    ss.setdefault(key, False)

                with left:
                    with st.container(border=True):

                        is_anova = "log2FC" not in res.columns
                        modes = ["Heatmap", "Protein Profile"] if is_anova else ["Volcano", "Waterfall", "MA Plot", "Heatmap", "Protein Profile"]

                        mode = st.radio(
                            "Select Analysis Module",
                            modes,
                            index=None,
                            key="explore_mode_tp",
                            horizontal=False,
                            label_visibility="collapsed"
                        )

                        flags = {
                            "Volcano": dict(show_volcano=True, show_waterfall=False, show_ma=False, show_density=False, show_heatmap=False, show_profile=False),
                            "Waterfall": dict(show_volcano=False, show_waterfall=True, show_ma=False, show_density=False, show_heatmap=False, show_profile=False),
                            "MA Plot": dict(show_volcano=False, show_waterfall=False, show_ma=True, show_density=False, show_heatmap=False, show_profile=False),
                            "Heatmap": dict(show_volcano=False, show_waterfall=False, show_ma=False, show_density=False, show_heatmap=True, show_profile=False),
                            "Protein Profile": dict(show_volcano=False, show_waterfall=False, show_ma=False, show_density=False, show_heatmap=False, show_profile=True),
                        }

                        for k in ["show_volcano", "show_waterfall", "show_ma", "show_density", "show_heatmap", "show_profile"]:
                            ss[k] = False

                        if mode is not None:
                            ss.update(flags.get(mode, {}))

                        # --- MODULE SPECIFIC OPTIONS ---
                        if ss.get("show_volcano", False):
                            st.markdown("**Volcano Plot Options**")
                            ss["volcano_plot_type"] = st.radio(
                                "Volcano display",
                                ["Static", "Interactive"],
                                horizontal=True,
                                key="volcano_plot_type_ui",
                                help="Interactive uses Plotly for hover/zoom. Static uses Matplotlib and can be exported as PNG/SVG/PDF."
                            )
                            metric_opts = ["p-value", "q-value"] if "q-value" in res.columns else ["p-value"]
                            ss["volcano_sig_col"] = st.radio(
                                "Significance metric",
                                metric_opts,
                                horizontal=True,
                                key="volcano_sig_metric_ui"
                            )
                            ss["volcano_alpha_thr"] = st.slider(
                                f"{ss['volcano_sig_col']} cutoff",
                                0.0001,
                                0.2,
                                0.05,
                                format="%.4f",
                                key="volcano_alpha_thr_ui"
                            )
                            ss["volcano_fc_thresh"] = st.slider(
                                "|log2FC| threshold",
                                0.0,
                                4.0,
                                1.0,
                                key="volcano_fc_thresh_ui"
                            )

                            sig_tmp = (res[ss["volcano_sig_col"]] <= ss["volcano_alpha_thr"]) & (
                                res["log2FC"].abs() >= ss["volcano_fc_thresh"]
                            )
                            max_annot = int(sig_tmp.sum())
                            if max_annot > 0:
                                ss["volcano_top_n_annot"] = st.slider(
                                    "Number of significant proteins to annotate in downloaded static plot",
                                    min_value=0,
                                    max_value=min(max_annot, 100),
                                    value=min(10, max_annot),
                                    step=1,
                                    key="volcano_top_n_annot_ui",
                                    help="Annotations are applied to the static Matplotlib volcano plot and exported PNG/SVG/PDF."
                                )
                                # Same control, wording and default as the glyco
                                # app's volcano. "up-down" splits the budget
                                # between the two directions, so a comparison
                                # where one direction dominates still labels
                                # something on the other.
                                ss["volcano_top_mode"] = st.radio(
                                    "Highlight Top Hits:",
                                    options=figure_style.TOP_HIT_MODES,
                                    index=3,
                                    key="volcano_topmode_ui",
                                    horizontal=True,
                                )
                            else:
                                # No protein passes both thresholds, so there is nothing
                                # to annotate and the slider would have an empty range.
                                ss["volcano_top_n_annot"] = 0
                                st.caption(
                                    "No proteins pass both thresholds, so there is nothing to annotate. "
                                    "Raise the significance threshold or lower the |log2FC| cutoff to "
                                    "include some."
                                )

                        elif ss.get("show_waterfall", False):
                            st.markdown("**Waterfall Plot Options**")
                            metric_opts = ["p-value", "q-value"] if "q-value" in res.columns else ["p-value"]
                            ss["waterfall_sig_col"] = st.radio(
                                "Significance metric",
                                metric_opts,
                                horizontal=True,
                                key="waterfall_sig_metric_ui"
                            )
                            ss["waterfall_alpha_thr"] = st.slider(
                                f"{ss['waterfall_sig_col']} cutoff",
                                0.0001,
                                0.2,
                                0.05,
                                format="%.4f",
                                key="waterfall_alpha_thr_ui"
                            )
                            ss["waterfall_fc_thresh"] = st.slider(
                                "|log2FC| threshold",
                                0.0,
                                4.0,
                                1.0,
                                key="waterfall_fc_thresh_ui"
                            )
                            ss["waterfall_top_n"] = st.slider(
                                "Number of top up/down proteins to number",
                                3,
                                25,
                                10,
                                key="waterfall_top_n_ui"
                            )

                        elif ss.get("show_ma", False):
                            st.markdown("**MA Plot Options**")
                            ss["ma_plot_type"] = st.radio(
                                "MA plot display",
                                ["Static", "Interactive"],
                                horizontal=True,
                                key="ma_plot_type_ui",
                                help="Interactive uses Plotly for hover/zoom. Static uses Matplotlib and can be exported as PNG/SVG/PDF."
                            )
                            metric_opts = ["p-value", "q-value"] if "q-value" in res.columns else ["p-value"]
                            ss["ma_sig_col"] = st.radio("Significance metric", metric_opts, horizontal=True, key="ma_sig_metric_ui")
                            ss["ma_alpha_thr"] = st.slider(f"{ss['ma_sig_col']} cutoff", 0.0001, 0.2, 0.05, format="%.4f", key="ma_alpha_thr_ui")
                            ss["ma_fc_thresh"] = st.slider("|log2FC| threshold", 0.0, 4.0, 1.0, key="ma_fc_thresh_ui")
                            ss["ma_top_n"] = st.slider("Number of top proteins to annotate in static plot", 0, 50, 10, key="ma_top_n_ui")
                            # Same control, wording and default as the volcano's,
                            # which takes them from the glyco app.
                            ss["ma_top_mode"] = st.radio(
                                "Highlight Top Hits:",
                                options=figure_style.TOP_HIT_MODES,
                                index=3,
                                key="ma_topmode_ui",
                                horizontal=True,
                            )

                        elif ss.get("show_heatmap", False):
                            st.markdown("**Heatmap Options**")
                            metric_opts = ["p-value", "q-value"] if "q-value" in res.columns else ["p-value"]
                            ss["hm_sig_col"] = st.radio("Significance metric", metric_opts, horizontal=True)
                            ss["hm_alpha_thr"] = st.slider(f"{ss['hm_sig_col']} cutoff", 0.0001, 0.2, 0.05, format="%.4f")
                            if not is_anova:
                                ss["hm_fc_thresh"] = st.slider("|log2FC| threshold", 0.0, 4.0, 1.0)
                            else:
                                ss["hm_fc_thresh"] = 0.0

                            ss["hm_top_n"] = st.slider("Top N for Heatmap", 5, 200, 25)
                            ss["hm_norm"] = st.radio("Normalize data", ["Z-score", "Raw Abundance"], horizontal=True)
                            ss["hm_cluster"] = st.selectbox("Clustering", ["Hierarchical", "K-Means", "None"])

                            # Heading and pickers as the glyco heatmap has them:
                            # plain heading, the group's own name on the picker,
                            # and the pickers side by side rather than stacked.
                            st.markdown("Customize Group Colors")
                            active_groups = [g for g in ss.get("global_group_labels", []) if g]
                            default_colors = [
                                figure_style.HEATMAP_GROUP_COLORS[i % len(figure_style.HEATMAP_GROUP_COLORS)]
                                for i in range(max(1, len(active_groups)))
                            ]
                            diff_hm_palette = {}
                            hm_color_cols = st.columns(max(1, len(active_groups)))
                            for idx, grp in enumerate(active_groups):
                                with hm_color_cols[idx]:
                                    diff_hm_palette[grp] = st.color_picker(grp, default_colors[idx], key=f"diff_hm_color_{grp}")
                            ss["diff_hm_palette"] = diff_hm_palette

                        elif ss.get("show_profile", False):
                            st.markdown("**Protein Profile Options**")
                            metric_opts = ["p-value", "q-value"] if "q-value" in res.columns else ["p-value"]
                            ss["prof_sig_col"] = st.radio("Significance metric", metric_opts, horizontal=True)
                            ss["prof_alpha_thr"] = st.slider(f"{ss['prof_sig_col']} cutoff", 0.0001, 0.2, 0.05, format="%.4f")
                            if not is_anova:
                                ss["prof_fc_thresh"] = st.slider("|log2FC| threshold", 0.0, 4.0, 1.0)
                            else:
                                ss["prof_fc_thresh"] = 0.0

                            # Heading and picker wording as the glyco box plot
                            # has them, pickers side by side.
                            st.markdown("**Customize Group Colors**")
                            active_groups_prof = [g for g in ss.get("global_group_labels", []) if g]
                            default_colors_prof = [
                                figure_style.BOXPLOT_GROUP_COLORS[i % len(figure_style.BOXPLOT_GROUP_COLORS)]
                                for i in range(max(1, len(active_groups_prof)))
                            ]

                            prof_palette = {}
                            prof_color_cols = st.columns(max(1, len(active_groups_prof)))
                            for idx, grp in enumerate(active_groups_prof):
                                with prof_color_cols[idx]:
                                    prof_palette[grp] = st.color_picker(f"Color for {grp}", default_colors_prof[idx], key=f"prof_color_{grp}")
                            ss["prof_palette"] = prof_palette
                            st.markdown("<br>", unsafe_allow_html=True)

                            # Filter the dropdown dynamically
                            sig_mask = res[ss["prof_sig_col"]] <= ss["prof_alpha_thr"]
                            if "log2FC" in res.columns:
                                sig_mask = sig_mask & (res["log2FC"].abs() >= ss["prof_fc_thresh"])

                            if not gene_col_name:
                                st.warning("Cannot map to a specific protein. Protein/gene identifier column missing.")
                                st.selectbox("Search for a Protein:", options=[], key="pick_gene")
                            else:
                                ss["prof_plot_mode"] = st.radio(
                                    "Protein profile mode",
                                    ["Single selected protein", "Top significant proteins"],
                                    horizontal=False,
                                    key="prof_plot_mode_ui",
                                    help="Use the original single-protein picker or automatically plot the top significant proteins."
                                )
                                sig_gene_opts = res.loc[sig_mask, gene_col_name].dropna().unique().tolist()
                                all_gene_opts = res[gene_col_name].dropna().unique().tolist()
                                opts = sorted(sig_gene_opts) + ["---"] + sorted(list(set(all_gene_opts) - set(sig_gene_opts)))

                                if ss["prof_plot_mode"] == "Single selected protein":
                                    st.selectbox("Search for a Protein:", options=opts, key="pick_gene")
                                else:
                                    max_prof_genes = min(len(sig_gene_opts), 50)
                                    if max_prof_genes > 1:
                                        # Same wording, range and default as the
                                        # glyco app's box plot slider.
                                        ss["prof_top_n_genes"] = st.slider(
                                            "Top N markers to display",
                                            min_value=1,
                                            max_value=max_prof_genes,
                                            value=min(10, max_prof_genes),
                                            step=1,
                                            key="prof_top_n_genes_ui"
                                        )
                                        if not is_anova:
                                            ss["prof_top_mode"] = st.radio(
                                                "Top Hits Direction:",
                                                options=figure_style.TOP_HIT_MODES,
                                                index=3,
                                                key="prof_topmode_ui",
                                                horizontal=True,
                                            )
                                        else:
                                            # An ANOVA result has no fold change,
                                            # so there is no up or down to split.
                                            ss["prof_top_mode"] = "all"
                                    else:
                                        # One protein or none leaves the slider nothing to
                                        # choose between, and its range would be empty.
                                        ss["prof_top_n_genes"] = max_prof_genes
                                        st.caption(
                                            "Only one protein is significant, so it is plotted on its own."
                                            if max_prof_genes == 1 else
                                            "No proteins are significant at the current thresholds, so "
                                            "there is nothing to plot."
                                        )
                                    st.caption("Top proteins are selected by the chosen significance metric and exported as a multi-page PDF.")

                # --- RIGHT PANEL ---
                with right:
                    def display_sig_stats(mask):
                        sig_rows = res.loc[mask].copy()
                        n_features = int(mask.sum())

                        if gene_col_name and gene_col_name in res.columns:
                            sig_genes = (
                                sig_rows[gene_col_name]
                                .dropna()
                                .astype(str)
                                .replace("nan", np.nan)
                                .dropna()
                                .unique()
                                .tolist()
                            )
                            sig_genes = sorted(sig_genes)
                            n_genes = len(sig_genes)
                            st.success(
                                f"Significant features passing thresholds: **{n_features}** | "
                                f"Unique proteins: **{n_genes}**"
                            )
                        else:
                            sig_genes = []
                            n_genes = 0
                            st.success(f"Significant features passing thresholds: **{n_features}**")

                        if n_features > 0:
                            with st.expander("Export Significant Results", expanded=False):
                                st.caption(
                                    "The download includes all rows currently passing the selected p/q-value and |log2FC| thresholds. "
                                    "The protein identifier list is de-duplicated and can be pasted into pathway tools such as STRING, DAVID, or Enrichr."
                                )

                                c1, c2 = st.columns(2)
                                with c1:
                                    add_bytes_download_button_tp_lf(
                                        label="Download Significant Rows CSV",
                                        data=sig_rows.to_csv(index=False).encode("utf-8"),
                                        filename="significant_total_protein_results.csv",
                                        key=f"dl_sig_rows_{ss.get('explore_mode_tp', 'plot')}",
                                        help_text="Download rows passing the active significance thresholds.",
                                    )

                                if sig_genes:
                                    gene_txt = "\n".join(sig_genes)
                                    with c2:
                                        add_bytes_download_button_tp_lf(
                                            label=f"Download Protein List TXT ({n_genes})",
                                            data=gene_txt.encode("utf-8"),
                                            filename="significant_total_protein_identifier_list.txt",
                                            key=f"dl_sig_genes_{ss.get('explore_mode_tp', 'plot')}",
                                            help_text="Download the de-duplicated significant protein list.",
                                        )
                                    st.code(gene_txt, language="text")

                    if mode is None:
                        st.info("Select a Plot mode on the left to begin.")

                    elif ss.get("show_volcano", False):
                        if "log2FC" not in res.columns:
                            st.warning("Volcano plot requires log2FC data (Pairwise Test).")
                        else:
                            metric = ss["volcano_sig_col"]
                            alpha_thr = ss["volcano_alpha_thr"]
                            fc_thresh = ss["volcano_fc_thresh"]
                            top_n_annot = int(ss.get("volcano_top_n_annot", 0))

                            sig_mask = (res[metric] <= alpha_thr) & (res["log2FC"].abs() >= fc_thresh)
                            display_sig_stats(sig_mask)

                            volcano_plot_type = ss.get("volcano_plot_type", "Interactive")

                            control_label, test_label = get_pairwise_group_labels()

                            if volcano_plot_type == "Interactive":
                                fig = create_interactive_volcano_plot_tp_lf(
                                    res=res,
                                    sig_mask=sig_mask,
                                    gene_col_name=gene_col_name,
                                    metric=metric,
                                    alpha_thr=alpha_thr,
                                    fc_thresh=fc_thresh,
                                    control_label=control_label,
                                    test_label=test_label,
                                )

                                st.plotly_chart(fig, width="stretch")
                                add_plotly_html_download_button_tp_lf(fig, "lfq_total_protein_volcano_interactive", "volcano_interactive")

                            else:
                                static_volcano_fig = create_static_volcano_plot_tp_lf(
                                    res=res,
                                    gene_col_name=gene_col_name,
                                    metric=metric,
                                    alpha_thr=alpha_thr,
                                    fc_thresh=fc_thresh,
                                    top_n_annot=top_n_annot,
                                    top_mode=ss.get("volcano_top_mode", "up-down"),
                                    control_label=control_label,
                                    test_label=test_label,
                                )
                                show_figure(static_volcano_fig, use_container_width=True)
                                plot_help(
                                    what_it_shows="Every protein, with the size of its change "
                                                  "left to right and the strength of the evidence "
                                                  "for it going up.",
                                    how_it_is_made=[
                                        "The fold change is the difference of the two groups' "
                                        "means on the log2 scale, so it is a ratio.",
                                        "The vertical axis is the significance value from the "
                                        "test chosen in step 3, on a -log10 scale.",
                                        "Colour is the call made by the two thresholds set beside "
                                        "the plot.",
                                    ],
                                    formula="x = log2FC = mean(log2 group 2) - mean(log2 group 1)\n"
                                            "y = -log10(metric)\n\n"
                                            "significant if  metric <= alpha  AND  |log2FC| >= cutoff",
                                    read_it_as="Far from the centre and high up is a large change "
                                               "measured confidently. High but near the centre is "
                                               "a small change measured very precisely, which is "
                                               "often a housekeeping protein rather than a finding.",
                                    caveat="If the q-value is selected, the vertical axis already "
                                           "carries the multiple-testing correction; if the p-value "
                                           "is selected, it does not, and with thousands of proteins "
                                           "a p-value of 0.05 is expected hundreds of times by chance.",
                                )
                                ss["report_volcano_fig"] = static_volcano_fig
                                add_figure_download_buttons_tp_lf(
                                    static_volcano_fig,
                                    "lfq_total_protein_volcano_annotated",
                                    "volcano_static",
                                    include_pdf=True,
                                )

                    elif ss.get("show_waterfall", False):
                        if "log2FC" not in res.columns:
                            st.warning("Waterfall plot requires log2FC data (Pairwise Test).")
                        else:
                            metric = ss["waterfall_sig_col"]
                            alpha_thr = ss["waterfall_alpha_thr"]
                            fc_thresh = ss["waterfall_fc_thresh"]
                            top_n = int(ss.get("waterfall_top_n", 10))

                            sig_mask = (res[metric] <= alpha_thr) & (res["log2FC"].abs() >= fc_thresh)
                            display_sig_stats(sig_mask)

                            wf_fig, wf_df, wf_label_df = create_total_protein_waterfall_plot_tp_lf(
                                res=res,
                                gene_col_name=gene_col_name,
                                accession_col_name=accession_col_name,
                                metric=metric,
                                alpha_thr=alpha_thr,
                                fc_thresh=fc_thresh,
                                top_n=top_n,
                            )

                            show_figure(wf_fig, use_container_width=True)

                            # The report has a slot for this plot that nothing ever
                            # filled, so "14. Total Protein Waterfall Plot" was always
                            # absent. Saving a figure works after it has been drawn and
                            # closed, so keeping it here costs nothing.
                            ss["report_waterfall_fig"] = wf_fig
                            if wf_label_df is not None and not wf_label_df.empty:
                                ss["report_waterfall_table"] = wf_label_df.copy()

                            png_buf = BytesIO()
                            wf_fig.savefig(png_buf, format="png", dpi=300, bbox_inches="tight")
                            png_buf.seek(0)

                            svg_buf = BytesIO()
                            wf_fig.savefig(svg_buf, format="svg", bbox_inches="tight")
                            svg_buf.seek(0)

                            if not wf_label_df.empty:
                                display_cols = ["Rank"]
                                if gene_col_name and gene_col_name in wf_label_df.columns:
                                    display_cols.append(gene_col_name)
                                if accession_col_name and accession_col_name in wf_label_df.columns:
                                    display_cols.append(accession_col_name)
                                for c in ["log2FC", metric, "Status"]:
                                    if c in wf_label_df.columns:
                                        display_cols.append(c)
                                st.markdown("##### Numbered proteins in waterfall")
                                numbered_wf_table = wf_label_df[display_cols].copy()
                                st.dataframe(
                                    numbered_wf_table,
                                    width="stretch",
                                    hide_index=True,
                                )

                                add_bytes_download_button_tp_lf(
                                    label="Download Numbered Waterfall Table CSV",
                                    data=numbered_wf_table.to_csv(index=False).encode("utf-8"),
                                    filename="lfq_total_protein_waterfall_numbered_table.csv",
                                    key="dl_waterfall_numbered_table_csv",
                                    help_text="Download the numbered waterfall annotation table.",
                                )

                            plt.close(wf_fig)

                            dlc1, dlc2 = st.columns(2)
                            with dlc1:
                                add_bytes_download_button_tp_lf(
                                    label="Download PNG",
                                    data=png_buf.getvalue(),
                                    filename="lfq_total_protein_waterfall.png",
                                    key="dl_waterfall_png",
                                    help_text="Download the waterfall plot as PNG.",
                                )
                            with dlc2:
                                add_bytes_download_button_tp_lf(
                                    label="Download SVG",
                                    data=svg_buf.getvalue(),
                                    filename="lfq_total_protein_waterfall.svg",
                                    key="dl_waterfall_svg",
                                    help_text="Download the waterfall plot as SVG.",
                                )


                    elif ss.get("show_ma", False):
                        if "log2FC" not in res.columns:
                            st.warning("MA Plot requires log2FC data.")
                        else:
                            metric = ss["ma_sig_col"]
                            alpha_thr = ss["ma_alpha_thr"]
                            fc_thresh = ss["ma_fc_thresh"]
                            top_n_ma_annot = ss["ma_top_n"]

                            sig_mask = res[metric] <= alpha_thr
                            sig_mask = sig_mask & (res["log2FC"].abs() >= fc_thresh)
                            display_sig_stats(sig_mask)

                            mean_cols = [lbl for lbl in ss["global_group_labels"] if lbl in res.columns]
                            if len(mean_cols) >= 2:
                                ma_plot_type = ss.get("ma_plot_type", "Interactive")

                                control_label, test_label = get_pairwise_group_labels()

                                if ma_plot_type == "Interactive":
                                    fig = create_interactive_ma_plot_tp_lf(
                                        res=res,
                                        sig_mask=sig_mask,
                                        gene_col_name=gene_col_name,
                                        metric=metric,
                                        fc_thresh=fc_thresh,
                                        mean_cols=mean_cols,
                                        control_label=control_label,
                                        test_label=test_label,
                                    )

                                    st.plotly_chart(fig, width="stretch")
                                    add_plotly_html_download_button_tp_lf(fig, "ma_plot_interactive", "ma_interactive")

                                else:
                                    fig, _plot_df = create_static_ma_plot_tp_lf(
                                        res=res,
                                        gene_col_name=gene_col_name,
                                        metric=metric,
                                        alpha_thr=alpha_thr,
                                        fc_thresh=fc_thresh,
                                        mean_cols=mean_cols,
                                        top_n_annot=top_n_ma_annot,
                                        top_mode=ss.get("ma_top_mode", "up-down"),
                                        control_label=control_label,
                                        test_label=test_label,
                                    )
                                    show_figure(fig, use_container_width=True)
                                    ss["report_ma_fig"] = fig
                                    plot_help(
                                        what_it_shows="The same fold changes as the volcano, but "
                                                      "plotted against how abundant each protein is, "
                                                      "which is where normalization problems show up.",
                                        how_it_is_made=[
                                            "The horizontal axis is the mean log2 intensity of the "
                                            "protein across both groups.",
                                            "The vertical axis is the log2 fold change between them.",
                                        ],
                                        formula="x = A = mean(log2 intensity over all samples)\n"
                                                "y = M = log2FC between the two groups",
                                        read_it_as="The cloud should sit flat on zero across the whole "
                                                   "intensity range. A cloud that tilts or curves at the "
                                                   "low-abundance end means the fold changes depend on "
                                                   "abundance, which is a normalization problem rather "
                                                   "than biology.",
                                        caveat="Low-abundance proteins have wider scatter here for "
                                               "measurement reasons alone, so the fan shape at the left "
                                               "is expected and is not itself a fault.",
                                    )
                                    add_figure_download_buttons_tp_lf(fig, "ma_plot", "ma_static", include_pdf=True)
                            else:
                                st.warning("Insufficient mean columns found for MA Plot.")

                    elif ss.get("show_heatmap", False):
                        metric = ss["hm_sig_col"]
                        alpha_thr = ss["hm_alpha_thr"]
                        fc_thresh = ss["hm_fc_thresh"]
                        top_n_hm = ss["hm_top_n"]
                        normalize_heatmap = ss["hm_norm"]
                        cluster_option = ss["hm_cluster"]

                        sig_mask = res[metric] <= alpha_thr
                        if not is_anova:
                            sig_mask = sig_mask & (res["log2FC"].abs() >= fc_thresh)

                        display_sig_stats(sig_mask)

                        if sig_mask.sum() < 2:
                            st.warning("Heatmap requires at least 2 significant features to perform hierarchical clustering.")
                        else:
                            heat_idx = res[sig_mask].nsmallest(top_n_hm, metric)["RowID"]
                            hm_data = expr.loc[heat_idx]

                            if normalize_heatmap == "Z-score":
                                df_data = hm_data.sub(hm_data.mean(axis=1), axis=0).div(hm_data.std(axis=1), axis=0).fillna(0)
                            else:
                                df_data = hm_data.copy().fillna(0)

                            mapping_dict = {}
                            for grp_label, grp_cols in zip(ss["global_group_labels"], ss["global_group_samples"]):
                                for c in grp_cols:
                                    mapping_dict[pretty_labels[c]] = grp_label

                            sample_groups = pd.Series(df_data.columns).map(mapping_dict)
                            unique_groups = [g for g in ss["global_group_labels"] if g in sample_groups.values]

                            # The glyco heatmap's own pair, so an unconfigured
                            # proteome heatmap comes up the same colours.
                            fallback_colors = figure_style.group_colors(
                                unique_groups, figure_style.HEATMAP_GROUP_COLORS)
                            group_palette = ss.get("diff_hm_palette", fallback_colors)
                            col_colors = sample_groups.map(group_palette).values

                            row_cluster = False
                            col_cluster = False

                            if cluster_option == "K-Means":
                                row_cluster = True
                                col_cluster = True
                            elif cluster_option == "Hierarchical":
                                row_cluster = True
                                col_cluster = True

                            n_rows = df_data.shape[0]
                            fig_height = max(10, n_rows * 0.4)

                            # Same canvas, dendrogram proportions and tree styling
                            # as the glyco heatmap.
                            fig = sns.clustermap(
                                df_data,
                                figsize=(figure_style.CLUSTERMAP_WIDTH, fig_height),
                                cmap="vlag" if normalize_heatmap == "Z-score" else "YlGnBu",
                                center=0 if normalize_heatmap == "Z-score" else None,
                                col_cluster=col_cluster,
                                row_cluster=row_cluster,
                                col_colors=col_colors,
                                yticklabels=True,
                                dendrogram_ratio=figure_style.CLUSTERMAP_DENDROGRAM_RATIO,
                                colors_ratio=figure_style.CLUSTERMAP_COLORS_RATIO,
                                tree_kws=figure_style.CLUSTERMAP_TREE_KWS,
                            )

                            if gene_col_name:
                                rowid_to_gene = res.set_index("RowID")[gene_col_name].to_dict()
                                fig.ax_heatmap.set_yticklabels([
                                    str(rowid_to_gene.get(t.get_text(), t.get_text()))
                                    for t in fig.ax_heatmap.get_yticklabels()
                                ])

                            cbar_label = "Z-score" if normalize_heatmap == "Z-score" else "Abundance"
                            handles = [
                                mpatches.Patch(color=group_palette[g], label=g)
                                for g in unique_groups
                                if g in group_palette
                            ]
                            figure_style.finalize_clustermap(
                                fig,
                                cbar_label=cbar_label,
                                legend_handles=handles,
                                xlabel="Samples",
                                ylabel="Proteins",
                            )

                            show_figure(fig.fig)
                            plot_help(
                                what_it_shows="The selected proteins across every sample, with "
                                              "samples and proteins reordered so similar ones sit "
                                              "together.",
                                how_it_is_made=[
                                    "Each protein's row is turned into a z-score, so the colour "
                                    "shows how far that sample sits from that protein's own mean, "
                                    "not how abundant the protein is.",
                                    "Rows and columns are clustered and the dendrograms show the "
                                    "order they produced.",
                                ],
                                formula="z = (value - mean of that protein) / sd of that protein",
                                read_it_as="Samples of the same group clustering together is the "
                                           "result agreeing with the design. Samples clustering by "
                                           "run order or batch instead is a warning.",
                                caveat="Z-scoring forces every row to the same colour range, so a "
                                       "protein that barely moved looks as striking as one that "
                                       "moved a great deal. Read sizes off the volcano, not here.",
                            )
                            ss["report_heatmap_fig"] = fig.fig
                            add_plot_download_buttons(fig.fig, "differential_heatmap")

                    elif ss.get("show_profile", False):
                        metric = ss["prof_sig_col"]
                        alpha_thr = ss["prof_alpha_thr"]
                        fc_thresh = ss["prof_fc_thresh"]

                        sig_mask = res[metric] <= alpha_thr
                        if not is_anova:
                            sig_mask = sig_mask & (res["log2FC"].abs() >= fc_thresh)

                        display_sig_stats(sig_mask)

                        if not gene_col_name:
                            st.warning("Cannot draw protein profiles because the protein identifier column is missing.")
                        else:
                            profile_mode = ss.get("prof_plot_mode", "Single selected protein")
                            palette = ss.get("prof_palette", None)

                            if profile_mode == "Top significant proteins":
                                sig_profile_df = res.loc[sig_mask].copy()
                                if sig_profile_df.empty:
                                    st.warning("No significant proteins pass the selected thresholds.")
                                else:
                                    top_n_genes = int(ss.get("prof_top_n_genes", 10))
                                    # Chosen the way the glyco box plots choose
                                    # their markers, so "up-down" keeps both
                                    # directions on the page instead of filling
                                    # it with whichever one dominates.
                                    top_gene_names = select_top_profile_genes(
                                        sig_profile_df,
                                        gene_col_name=gene_col_name,
                                        metric=metric,
                                        top_n=top_n_genes,
                                        top_mode=ss.get("prof_top_mode", "up-down"),
                                    )

                                    if not top_gene_names:
                                        st.warning("No protein identifiers are available for the selected significant rows.")
                                    else:
                                        st.markdown(f"##### Protein profiles for top {len(top_gene_names)} significant proteins")
                                        # One set of pages serves both the screen
                                        # and the PDF, so the download cannot come
                                        # out at a different size from the display.
                                        profile_pages = build_protein_profile_pages_tp_lf(
                                            res=res,
                                            expr=expr,
                                            gene_col_name=gene_col_name,
                                            gene_names=top_gene_names,
                                            group_labels=ss["global_group_labels"],
                                            group_samples=ss["global_group_samples"],
                                            pretty_labels=pretty_labels,
                                            palette=palette,
                                            sig_metric=metric,
                                        )

                                        if profile_pages:
                                            for page_fig in profile_pages:
                                                show_figure(page_fig, use_container_width=True)
                                            ss["report_boxplot_fig"] = profile_pages[0]

                                            try:
                                                profile_pdf_bytes = build_profile_pdf_bytes_tp_lf(
                                                    figures=profile_pages,
                                                )
                                                add_bytes_download_button_tp_lf(
                                                    label="Download Protein Profiles PDF",
                                                    data=profile_pdf_bytes,
                                                    filename="lfq_top_significant_protein_profiles.pdf",
                                                    key="download_top_profile_pdf",
                                                    help_text="Download all displayed protein profiles as a multi-page PDF.",
                                                )
                                            except Exception as e:
                                                st.error(f"Could not prepare protein-profile PDF: {e}")
                                        else:
                                            st.warning("No profile plots could be generated for the selected proteins.")

                            else:
                                pick_gene = ss.get("pick_gene")
                                if pick_gene and pick_gene != "---":
                                    fig = create_protein_profile_figure_tp_lf(
                                        res=res,
                                        expr=expr,
                                        gene_col_name=gene_col_name,
                                        gene_name=pick_gene,
                                        group_labels=ss["global_group_labels"],
                                        group_samples=ss["global_group_samples"],
                                        pretty_labels=pretty_labels,
                                        palette=palette,
                                        annotate_stats=True,
                                        sig_metric=metric,
                                    )

                                    if fig is None:
                                        st.warning("No protein abundance values found for the selected protein.")
                                    else:
                                        show_figure(fig, use_container_width=True)
                                        ss["report_boxplot_fig"] = fig
                                        add_figure_download_buttons_tp_lf(
                                            fig,
                                            f"lfq_protein_profile_{pick_gene}",
                                            f"lfq_protein_profile_{_safe_download_filename(pick_gene)}",
                                            include_pdf=True,
                                        )

        # ---------------------------------------------------------------------
        # PATHWAY ENRICHMENT TAB (shared by all apps: enrichment/ui.py)
        # ---------------------------------------------------------------------
        with tabs[2]:
            from enrichment.ui import render_pathway_enrichment
            render_pathway_enrichment(ss.get("diff_results"), app_key="proteome-lfq")


    # =========================================================================
    # PILLAR 4: RESULTS DOWNLOAD
    # =========================================================================

    # ====================== FINAL ANALYSIS REPORT ======================
    if ss.get("show_report", False):
        with st.container(border=True):
            col_info, col_action = st.columns([0.65, 0.35], gap="large")
            with col_info:
                st.markdown(
                    "<p class='subtitle-text'>Generate a document summarizing your entire analysis workflow. "
                    "The compiled report includes:</p>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    """
                    - **Experimental Design:** Cohort definitions and sample mapping.
                    - **Data Integrity:** PCA, correlation matrices.
                    - **Differential Analysis:** Volcano plots, heatmaps, and statistical results.
                    - **Export Bundle:** A ZIP archive containing all report images and tabular outputs.
                    """
                )
            with col_action:
                st.write("")
                st.write("")
                def _fig_to_png_bytes(fig):
                    """
                    PNG bytes for a report slot, which may hold more than a figure.

                    Raw PNG bytes pass straight through, a matplotlib figure is
                    drawn, and a plotly figure is exported only where kaleido and
                    a Chrome install are present, which a hosted deployment and a
                    packaged build do not have.
                    """
                    if isinstance(fig, (bytes, bytearray)):
                        return bytes(fig)
                    if hasattr(fig, "savefig"):
                        buf = BytesIO()
                        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
                        buf.seek(0)
                        return buf.getvalue()
                    if hasattr(fig, "to_image"):
                        return fig.to_image(format="png", scale=2)
                    raise TypeError("Unsupported figure type for export.")

                def _add_fig_to_zip(zf, folder, name, fig):
                    """Add a session-state figure without closing the source figure."""
                    try:
                        png_bytes = _fig_to_png_bytes(fig)
                        if png_bytes:
                            zf.writestr(f"{folder}/{name}.png", png_bytes)
                    except Exception as e:
                        zf.writestr(
                            f"{folder}/{name}_EXPORT_WARNING.txt",
                            f"Could not export this figure: {e}",
                        )
                def _build_report_zip_tp_lf():
                    zip_buffer = BytesIO()
                    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                        if ss.get("final_pdf_bytes") is not None:
                            zf.writestr(
                                "report/final_report.pdf",
                                _coerce_to_bytes_for_downloads(ss["final_pdf_bytes"]),
                            )
                        if ss.get("raw_df") is not None and not ss["raw_df"].empty:
                            zf.writestr("tables/raw_data.csv", ss["raw_df"].to_csv(index=False))
                        if ss.get("expr_processed") is not None and not ss["expr_processed"].empty:
                            zf.writestr("tables/processed_matrix.csv", ss["expr_processed"].to_csv(index=True))
                        if ss.get("diff_results") is not None and not ss["diff_results"].empty:
                            zf.writestr("tables/differential_results.csv", ss["diff_results"].to_csv(index=False))
                        if ss.get("filtered_df") is not None and not ss["filtered_df"].empty:
                            zf.writestr("tables/filtered_results.csv", ss["filtered_df"].to_csv(index=False))

                        # Tables from the later modules, none of which used to reach
                        # the bundle.
                        for state_key, csv_name in (
                            ("report_enrichment_table", "tables/pathway_enrichment.csv"),
                            ("report_waterfall_table", "tables/waterfall_features.csv"),
                        ):
                            extra = ss.get(state_key)
                            if isinstance(extra, pd.DataFrame) and not extra.empty:
                                zf.writestr(csv_name, extra.to_csv(index=False))

                        methods_text = ss.get("report_enrichment_methods")
                        if isinstance(methods_text, str) and methods_text.strip():
                            zf.writestr("tables/pathway_enrichment_methods.txt", methods_text)
                        if (
                            ss.get("global_sample_cols")
                            and ss.get("global_group_samples") is not None
                            and ss.get("global_group_labels") is not None
                        ):
                            rows = []
                            group_samples = ss.get("global_group_samples", [])
                            group_labels = ss.get("global_group_labels", [])
                            control_idx = ss.get("global_control_group_idx", 0)

                            batch_samples = ss.get("global_batch_samples", [])
                            batch_labels = ss.get("global_batch_labels", [])
                            for col in ss.get("global_sample_cols", []):
                                grp_name = "Unassigned"
                                grp_num = None
                                for i, cols in enumerate(group_samples):
                                    if col in (cols or []):
                                        grp_name = group_labels[i] if i < len(group_labels) else f"Group{i+1}"
                                        grp_num = i + 1
                                        break

                                batch_name = "N/A"
                                for j, b_cols in enumerate(batch_samples):
                                    if col in (b_cols or []):
                                        batch_name = batch_labels[j] if j < len(batch_labels) else f"Batch{j+1}"
                                        break
                                rows.append({
                                    "Column": col,
                                    "Sample": pretty_labels.get(col, col),
                                    "Group": grp_name,
                                    "Group_Number": grp_num,
                                    "Batch": batch_name,
                                    "Is_Reference": (grp_num is not None and (grp_num - 1) == control_idx)
                                })
                            if rows:
                                sample_map_df = pd.DataFrame(rows)
                                zf.writestr("tables/sample_metadata_mapping.csv", sample_map_df.to_csv(index=False))
                        # Kept in step with the PDF's own list in tp/report_utility.py,
                        # which this disagreed with: the sample loading plot and the
                        # waterfall reached the PDF and not the bundle, while
                        # "report_log2fc_density_fig" is set by nothing at all.
                        plot_keys = [
                            "report_norm_fig",
                            "report_pca_fig", "report_corr_fig", "report_density_raw_fig", "report_density_proc_fig",
                            "report_qc_boxplot_fig", "report_qc_missing_fig", "report_qc_heatmap_fig",
                            "report_dendrogram_fig", "report_volcano_fig", "report_ma_fig",
                            "report_heatmap_fig", "report_waterfall_fig", "report_boxplot_fig",
                        ]
                        for plot_key in plot_keys:
                            if plot_key in ss and ss[plot_key] is not None:
                                safe_name = plot_key.replace("report_", "").replace("_fig", "")
                                _add_fig_to_zip(zf, "plots", safe_name, ss[plot_key])
                        manifest_lines = [
                            "Total Proteomics LFQ Report Bundle",
                            f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                            "",
                            "Contents:",
                            "- report/final_report.pdf (if generated)",
                            "- tables/*.csv",
                            "- plots/*.png",
                        ]
                        zf.writestr("README.txt", "\n".join(manifest_lines))
                    zip_buffer.seek(0)
                    return zip_buffer.getvalue()
                if "final_pdf_bytes" not in ss:
                    if st.button(
                        "Compile PDF Report & ZIP Bundle",
                        width="stretch",
                        type="primary",
                        help="Generate a PDF document and ZIP bundle containing all currently selected plots and parameters.",
                    ):
                        with st.spinner("Compiling plots and generating PDF... this may take a moment."):
                            try:
                                from tp.report_utility import generate_final_pdf

                                generated_pdf = generate_final_pdf()
                                ss["final_pdf_bytes"] = _coerce_to_bytes_for_downloads(generated_pdf)
                                ss["final_report_zip_bytes"] = _build_report_zip_tp_lf()
                                ss["final_report_timestamp"] = datetime.datetime.now().strftime("%Y%m%d_%H%M")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Failed to generate report: {e}")

                else:
                    st.success("Report generated successfully.")

                    if "final_report_timestamp" not in ss:
                        ss["final_report_timestamp"] = datetime.datetime.now().strftime("%Y%m%d_%H%M")
                    timestamp = ss["final_report_timestamp"]

                    try:
                        pdf_bytes = _coerce_to_bytes_for_downloads(ss.get("final_pdf_bytes"))
                        st.caption(f"PDF size: {len(pdf_bytes) / 1024 / 1024:.2f} MB")
                    except Exception as e:
                        pdf_bytes = None
                        st.error(f"PDF report data are invalid: {e}")

                    if "final_report_zip_bytes" not in ss or ss.get("final_report_zip_bytes") is None:
                        try:
                            ss["final_report_zip_bytes"] = _build_report_zip_tp_lf()
                        except Exception as e:
                            ss["final_report_zip_bytes"] = None
                            st.warning(f"PDF is ready, but ZIP bundle could not be prepared: {e}")

                    zip_bytes = ss.get("final_report_zip_bytes")
                    if zip_bytes is not None:
                        try:
                            zip_bytes = _coerce_to_bytes_for_downloads(zip_bytes)
                            st.caption(f"ZIP size: {len(zip_bytes) / 1024 / 1024:.2f} MB")
                        except Exception as e:
                            zip_bytes = None
                            st.warning(f"ZIP bundle data are invalid: {e}")

                    dl_col1, dl_col2 = st.columns(2)
                    with dl_col1:
                        if pdf_bytes is not None:
                            add_bytes_download_button_tp_lf(
                                label="Download PDF Report",
                                data=pdf_bytes,
                                filename=f"TotalProteomics_LFQ_Report_{timestamp}.pdf",
                                key="final_report_download",
                                help_text="Download the compiled PDF report through the browser.",
                                type="primary",
                            )

                    with dl_col2:
                        if zip_bytes is not None:
                            add_bytes_download_button_tp_lf(
                                label="Download ZIP Bundle",
                                data=zip_bytes,
                                filename=f"TotalProteomics_LFQ_Report_Bundle_{timestamp}.zip",
                                key="final_report_zip_download",
                                help_text="Download the PDF, images, and tables as one ZIP archive.",
                            )
                        else:
                            st.warning("ZIP bundle is not available. Regenerate the report.")

                    if st.button(
                        "Regenerate Report",
                        width="stretch",
                        help="Discard the current report and generate a new one with updated data/plots.",
                        key="regenerate_final_report",
                    ):
                        ss.pop("final_pdf_bytes", None)
                        ss.pop("final_report_zip_bytes", None)
                        ss.pop("final_report_timestamp", None)
                        st.rerun()
    # ====================== DEFAULT STATE & FAQ ======================
    any_tab_active = (
        ss.get("show_global_select", False) or
        ss.get("show_overview", False) or
        ss.get("show_suite", False) or
        ss.get("show_report", False)
    )
    if not any_tab_active:
        st.info("Choose a section above to begin.")
    faq_section()

# =============================================================================
# Optional shared download imports
# =============================================================================
# Import utility-only names, then restore this app's browser-safe implementations.
_tp_lf_local_download_functions = {
    "add_hosted_safe_file_download_button": add_hosted_safe_file_download_button,
    "add_bytes_download_button_tp_lf": add_bytes_download_button_tp_lf,
    "add_figure_download_buttons_tp_lf": add_figure_download_buttons_tp_lf,
    "add_plotly_html_download_button_tp_lf": add_plotly_html_download_button_tp_lf,
    "save_profile_pdf_to_downloads_tp_lf": save_profile_pdf_to_downloads_tp_lf,
    "_save_bytes_to_downloads": _save_bytes_to_downloads,
    "_save_file_to_downloads": _save_file_to_downloads,
}

try:
    from download_utility import (
        add_download_button,
        add_file_download_buttons,
        add_bytes_download_button,
        add_bytes_download_button_tp,
        add_dataframe_download_buttons,
        add_matplotlib_download_buttons,
        add_plot_download_buttons,
        add_plotly_download_buttons,
        add_figure_download_buttons_tp,
        add_plotly_html_download_button_tp,
        add_figure_download_buttons_common,
        add_plotly_html_download_button_common,
        save_profile_pdf_to_downloads_tp,
        explain_download_location,
    )
except Exception:
    pass

# Do not allow a shared helper to replace the tested LFQ browser-download path.
globals().update(_tp_lf_local_download_functions)

if __name__ == "__main__":
    if "session_initialized_tp_lf" not in st.session_state:
        _reset_all_data(clear_cache=True)
        st.session_state["session_initialized_tp_lf"] = True
    main()