"""
One set of figure conventions, taken from the glyco app.

The glyco and proteome apps grew their plotting code separately and drifted
apart: the same kind of label was 12 point in one and 8 in the other, axis ticks
were drawn in one and absent in the other, and a volcano was half the width.
Figures from the two sat side by side in one report and did not look like they
came from the same tool.

The values here are the ones the glyco app already uses, read out of its own
plotting code rather than chosen afresh, so adopting them changes the proteome
app and leaves the glyco app exactly as it was.

Point sizes
    AXIS_LABEL, TICK   12   the x and y titles, and the numbers along the axes
    PANEL_TITLE        12   the heading over a single panel
    FIGURE_TITLE       14   the heading over a whole figure, such as the PCA's
    ANNOTATION         10   labels on points, p-values, notes inside the axes
    LEGEND             10   legend entries and the legend's own title

Where the glyco app's own plot of a kind departs from these, its proteome
counterpart follows that plot rather than the table: the glyco PCA carries a 14
point title and a 12 point legend, so the proteome PCA does too. The aim is for
the two apps to agree plot by plot, not for every plot to look the same.

Anything genuinely cramped keeps its own smaller size: the per-sample loading
panels are 9/8/7 in both apps and are left alone. The point is one convention
where the two apps do the same thing, not one size everywhere.
"""

from __future__ import annotations

AXIS_LABEL = 12
TICK = 12
PANEL_TITLE = 12
FIGURE_TITLE = 14
ANNOTATION = 10
LEGEND = 10

# Weight is part of the look: the glyco app sets bold axis labels and tick
# labels through rcParams and repeats fontweight="bold" on the ones it draws
# itself.
LABEL_WEIGHT = "bold"

# The numbered point IDs on a waterfall plot. The glyco app sets 6, smaller
# than ANNOTATION, because a waterfall can carry a lot of them in a narrow
# band. Named here so both apps' waterfalls move together.
WATERFALL_POINT_ID = 6


def apply_global_style() -> None:
    """
    The matplotlib and seaborn defaults the glyco app sets, in one place.

    Two things here decide how a whole app looks before a single plot sets
    anything of its own:

      * the base font size, which every unlabelled tick and legend inherits.
        The glyco app sets 12. An app that sets 11 comes out a point smaller
        everywhere, which reads as a different tool rather than as a choice.
      * whether a grid is drawn. The glyco app draws none: axis lines only.
        A seaborn style of "whitegrid" puts horizontal and vertical rules
        behind every plot in the app, including ones where a stray vertical
        line looks like part of the data.
    """
    import matplotlib as mpl
    import seaborn as sns

    # Seaborn first. A seaborn style carries its own font list, Arial ahead of
    # everything else, and applying one overwrites whatever was set before it.
    # That is why the same figure came out in Helvetica in one app and Arial in
    # another: not a choice anyone made, just which import ran last. Setting
    # the style first and the fonts after means the fonts win.
    sns.set_style("ticks", {"axes.grid": False})

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans", "DejaVu Sans"],
        "font.weight": LABEL_WEIGHT,
        "font.size": AXIS_LABEL,
        "axes.labelweight": LABEL_WEIGHT,
        "axes.titleweight": LABEL_WEIGHT,
        "axes.grid": False,
        # Subscripts are written as mathtext, as in "log$_2$FC". Left to
        # itself matplotlib sets those few characters in Computer Modern, a
        # serif face, so the 2 in log2FC came out in a different typeface from
        # the rest of the label. These two keep mathtext in the same sans font
        # at the same weight.
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_plotly(fig, *, show_grid: bool = False):
    """
    An interactive plot given the same look as a static one.

    Plotly's default template draws a grid even on a white background, and
    sizes its text on its own scale, so an interactive plot and the static one
    beside it looked like they came from different tools. This sets the same
    axis lines, the same absence of a grid, and the same point sizes the
    static figures use.
    """
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="Helvetica, Arial, sans-serif", size=AXIS_LABEL),
        legend=dict(font=dict(size=LEGEND), title_font=dict(size=LEGEND)),
        title_font=dict(size=FIGURE_TITLE),
    )
    axis = dict(
        showgrid=show_grid,
        gridcolor="#e6e6e6",
        zeroline=False,
        showline=True,
        linecolor="#333333",
        linewidth=1,
        ticks="outside",
        tickfont=dict(size=TICK),
        title_font=dict(size=AXIS_LABEL),
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def clean_spines(ax, *, keep=("left", "bottom")) -> None:
    """
    Axis lines only: the box around the plot goes, the two axes stay.

    The glyco app does this on every plot it draws itself. Without it a plot
    sits inside a full rectangle, which is the other half of why a grid-styled
    app looks unlike it even once the grid is off.
    """
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)
    for side in keep:
        ax.spines[side].set_linewidth(1.0)
    ax.grid(False)


def style_axes(ax, *, ticks_outward: bool = True) -> None:
    """
    Put the axis numbers and tick marks of one plot on the shared convention.

    The proteome app mostly left tick labels at the matplotlib default of 10 and
    drew no tick marks at all, which is the difference that showed most next to
    a glyco figure. Called after the data is drawn and before the figure is laid
    out, so an explicit size set for a crowded axis still wins.
    """
    ax.tick_params(axis="both", labelsize=TICK,
                   left=ticks_outward, bottom=ticks_outward)


def style_labels(ax, xlabel=None, ylabel=None, title=None) -> None:
    """
    Set whichever of the three are given, at the shared size and weight.

    Passing None leaves that one as it is, so this can be used to correct a
    label already set without having to restate its text.
    """
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT)
    if title is not None:
        ax.set_title(title, fontsize=PANEL_TITLE, fontweight=LABEL_WEIGHT)


def restyle_existing_labels(ax) -> None:
    """
    Resize the labels and title a plot has already set, keeping their text.

    For the places where the text is built from the data and repeating it here
    would mean keeping two copies of the same wording in step.
    """
    ax.xaxis.label.set_fontsize(AXIS_LABEL)
    ax.xaxis.label.set_fontweight(LABEL_WEIGHT)
    ax.yaxis.label.set_fontsize(AXIS_LABEL)
    ax.yaxis.label.set_fontweight(LABEL_WEIGHT)
    if ax.get_title():
        ax.title.set_fontsize(PANEL_TITLE)
        ax.title.set_fontweight(LABEL_WEIGHT)


# ---------------------------------------------------------------------------
# Volcano annotation
#
# Ported from the glyco app's volcano so the proteome one labels its hits the
# same way. The glyco version is tangled with glycan images and multi-site
# asparagine labels; what is general is the choosing of hits and the fan that
# keeps their labels off each other and off the points. That part is here, with
# the label drawing left to the caller.
# ---------------------------------------------------------------------------

TOP_HIT_MODES = ["all", "up", "down", "up-down"]


def select_top_hits(df, sig_col, fc_col, sig_threshold, fc_threshold,
                    top_n, top_mode="up-down"):
    """
    The hits to label, chosen as the glyco app chooses them.

    "up-down" splits the budget between the two directions, giving the odd one
    to the up side, so a comparison where one direction dominates still labels
    something on the other. Plain "all" takes the most significant regardless of
    direction and can label one side only, which is why the glyco app defaults
    to "up-down" rather than this.
    """
    import pandas as pd

    passed = df[sig_col] < sig_threshold
    if top_mode == "up":
        hits = df[passed & (df[fc_col] > fc_threshold)].nsmallest(top_n, sig_col)
    elif top_mode == "down":
        hits = df[passed & (df[fc_col] < -fc_threshold)].nsmallest(top_n, sig_col)
    elif top_mode == "up-down":
        half, extra = top_n // 2, top_n % 2
        up = df[passed & (df[fc_col] > fc_threshold)].nsmallest(half + extra, sig_col)
        down = df[passed & (df[fc_col] < -fc_threshold)].nsmallest(half, sig_col)
        hits = pd.concat([up, down], ignore_index=True)
    else:
        hits = df[passed & (df[fc_col].abs() > fc_threshold)].nsmallest(top_n, sig_col)
    return hits.copy()


def _assign_anchors(points, anchors):
    """
    Pair each hit with one anchor so the total length of the leader lines is as
    small as it can be, rather than pairing them in whatever order they arrive.
    Without this the lines cross each other and the reader cannot tell which
    label belongs to which point.
    """
    import numpy as np
    if len(points) == 0 or not anchors:
        return list(range(len(points))), anchors
    try:
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist
        cost = cdist(np.asarray(points, dtype=float), np.array(anchors), metric="euclidean")
        rows, cols = linear_sum_assignment(cost)
        return list(rows), [anchors[i] for i in cols]
    except Exception:
        return list(range(len(points))), anchors


def _spread_y(anchors, min_gap):
    """Push anchors apart vertically just enough that two labels cannot collide."""
    import numpy as np
    if not anchors:
        return anchors
    order = np.argsort([a[1] for a in anchors])
    adjusted = []
    for position, index in enumerate(order):
        x, y = anchors[index]
        if adjusted and y - adjusted[-1][1] < min_gap:
            y = adjusted[-1][1] + min_gap
        adjusted.append((x, y))
    out = [None] * len(anchors)
    for position, index in enumerate(order):
        out[index] = adjusted[position]
    return out


def fan_anchors(hits, plot_df, fc_col, y_col, sig_threshold, top_n):
    """
    Where each hit's label goes, and the bounds the axes need to show them.

    The labels are placed on an arc around the point cloud, left-hand hits to
    the left and right-hand hits to the right, so they sit outside the data
    rather than on top of it. Returns (left, right, x_lo, x_hi, y_hi), each side
    a list of (row, (x, y)) pairs already paired to the nearest free anchor.

    All the constants are the glyco app's, including how the arc widens as more
    labels are asked for.
    """
    import numpy as np

    cx, cy = 0.0, -np.log10(sig_threshold)
    left = hits[hits[fc_col] < 0].reset_index(drop=True)
    right = hits[hits[fc_col] >= 0].reset_index(drop=True)

    x_min = float(plot_df[fc_col].min())
    x_max = float(plot_df[fc_col].max())
    y_max = float(plot_df[y_col].max())

    push_x = 1.8 + 0.14 * top_n
    push_y = 1.6 + 0.18 * top_n
    rx_left = abs(x_min) + push_x + 0.05 * len(left)
    rx_right = abs(x_max) + push_x + 0.05 * len(right)
    ry = (y_max - cy) + push_y

    extra = min(0.22, 0.006 * top_n)
    spans = {
        "left": (np.pi - (0.18 + extra), np.pi / 2 + (0.16 + extra), rx_left, left),
        "right": (np.pi / 2 - (0.16 + extra), 0.18 + extra, rx_right, right),
    }

    placed, all_y = {}, []
    for side, (start, end, radius, side_hits) in spans.items():
        if side_hits.empty:
            placed[side] = []
            continue
        angles = np.linspace(start, end, len(side_hits))
        anchors = [(cx + radius * np.cos(a), cy + ry * np.sin(a)) for a in angles]
        rows, anchors = _assign_anchors(
            side_hits[[fc_col, y_col]].to_numpy(), anchors)
        anchors = _spread_y(anchors, 0.09 + 0.010 * top_n)
        placed[side] = [(side_hits.iloc[r], a) for r, a in zip(rows, anchors)]
        all_y.extend(a[1] for a in anchors)

    y_hi = (max(all_y) if all_y else cy + ry) + 2.5
    return placed["left"], placed["right"], cx - rx_left - 2.0, cx + rx_right + 2.0, y_hi


def draw_leader(ax, point_xy, anchor_xy, text_spacing):
    """
    The arrow from a point up to its label, stopping just short of the text.
    Returns the y the label should sit at.
    """
    text_y = anchor_xy[1] + text_spacing * 0.20
    ax.annotate(
        "", xy=(anchor_xy[0], text_y - text_spacing * 0.24), xytext=point_xy,
        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="gray",
                        shrinkA=2, shrinkB=0, mutation_scale=10),
        zorder=3,
    )
    return text_y


# ---------------------------------------------------------------------------
# Clustered heatmap
#
# The glyco app's finishing steps for a seaborn clustermap, so a proteome
# heatmap is laid out the same way: same canvas, same dendrogram proportions,
# same tick weight, the colour bar titled above itself in the top left corner
# and the group legend outside the top right.
# ---------------------------------------------------------------------------

CLUSTERMAP_WIDTH = 14
CLUSTERMAP_DENDROGRAM_RATIO = (0.20, 0.05)
CLUSTERMAP_COLORS_RATIO = (0.02, 0.02)
CLUSTERMAP_TREE_KWS = {"linewidth": 1.5, "color": "#333333"}
CLUSTERMAP_CAX_POSITION = [0.02, 0.85, 0.02, 0.10]
CLUSTERMAP_ADJUST = dict(left=0.10, right=0.65, top=0.90, bottom=0.15)


# The glyco app's QC overview heatmap is laid out differently from its
# differential heatmap: narrower canvas, smaller row labels, the colour bar
# tucked into the top right rather than the top left. Kept as its own set of
# numbers so a proteome QC heatmap matches a glyco QC heatmap, rather than
# matching the other kind of glyco heatmap.
QC_CLUSTERMAP_WIDTH = 12
QC_CLUSTERMAP_ROW_LABEL = 10
QC_CLUSTERMAP_CAX_ANCHOR = (0.88, 0.85)
QC_CLUSTERMAP_ADJUST = dict(right=0.85, top=0.92)


def finalize_qc_clustermap(g, cbar_label, legend_handles=None,
                           xlabel="Samples", ylabel="", title=""):
    """Put a QC overview clustermap on the glyco app's layout."""
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(),
                                 fontsize=QC_CLUSTERMAP_ROW_LABEL,
                                 fontweight=LABEL_WEIGHT, rotation=0)
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(),
                                 fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT,
                                 rotation=45, ha="right")
    g.ax_heatmap.set_xlabel(xlabel, fontweight=LABEL_WEIGHT, labelpad=15)
    g.ax_heatmap.set_ylabel(ylabel, fontweight=LABEL_WEIGHT, labelpad=15)

    g.fig.subplots_adjust(**QC_CLUSTERMAP_ADJUST)

    # Shrunk to a quarter of its default area and parked in the top right
    # corner, which is where the glyco QC heatmap puts it.
    position = g.cax.get_position()
    g.cax.set_position([QC_CLUSTERMAP_CAX_ANCHOR[0], QC_CLUSTERMAP_CAX_ANCHOR[1],
                        position.width * 0.5, position.height * 0.5])
    g.cax.tick_params(labelsize=8)
    g.cax.set_title(cbar_label, fontsize=ANNOTATION, fontweight=LABEL_WEIGHT, pad=10)

    if legend_handles:
        g.ax_col_dendrogram.legend(handles=legend_handles, title="Group",
                                   loc="center left", bbox_to_anchor=(1.02, 0.5),
                                   frameon=True, fontsize=LEGEND,
                                   title_fontsize=LEGEND)

    if title:
        g.fig.suptitle(title, fontsize=FIGURE_TITLE, fontweight=LABEL_WEIGHT, y=0.98)
    return g.fig


def finalize_clustermap(g, cbar_label, legend_handles=None,
                        xlabel="Samples", ylabel="Proteins", title=""):
    """
    Put a clustermap on the glyco app's layout.

    ylabel is the one thing that differs between the apps, since one is
    plotting glycopeptides and the other proteins.
    """
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(),
                                 fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT, rotation=0)
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(),
                                 fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT,
                                 rotation=45, ha="right")
    g.ax_heatmap.set_xlabel(xlabel, fontsize=FIGURE_TITLE, fontweight=LABEL_WEIGHT, labelpad=15)
    g.ax_heatmap.set_ylabel(ylabel, fontsize=FIGURE_TITLE, fontweight=LABEL_WEIGHT, labelpad=15)

    # The label sits above the bar as a title rather than rotated beside it,
    # which is what the glyco heatmap does and is easier to read.
    g.cax.set_title(cbar_label, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT, pad=12)
    g.cax.set_ylabel("")
    g.cax.tick_params(labelsize=ANNOTATION)
    g.cax.set_position(CLUSTERMAP_CAX_POSITION)

    if legend_handles:
        g.ax_heatmap.legend(handles=legend_handles, title="Group", loc="upper left",
                            bbox_to_anchor=(0.95, 1.2), fontsize=AXIS_LABEL,
                            title_fontsize=AXIS_LABEL, frameon=True)

    g.fig.subplots_adjust(**CLUSTERMAP_ADJUST)
    if title:
        g.fig.suptitle(title, fontsize=16, fontweight=LABEL_WEIGHT, y=0.98)
    return g.fig


# ---------------------------------------------------------------------------
# Box plots
#
# Taken from the glyco app's box plot grid (ge/boxplot.py), which is the plot
# the proteome apps were furthest from. Three things there are easy to miss and
# all three are what made a proteome panel look unlike a glyco one:
#
#   * the panel is tall and narrow, 3.2 by 5.0, five to a row, ten to a page
#   * the y title appears on the first panel of a row only, not on all of them
#   * the stars go to four, not three: **** is p <= 0.0001
#
# The grid itself is drawn as real axes in one figure. The proteome apps used
# to draw each panel as its own figure, save it to a PNG and paste the pictures
# into a second figure, which silently rescaled every label: a grid of four
# proteins and a grid of twelve came out with different text sizes even though
# both asked for 12 point.
# ---------------------------------------------------------------------------

BOX_PANEL_WIDTH = 3.2
BOX_PANEL_HEIGHT = 5.0
BOX_COLS_PER_ROW = 5
BOX_PLOTS_PER_PAGE = 10
BOX_WIDTH = 0.5
BOX_STRIP_SIZE = 4
BOX_STRIP_ALPHA = 0.5
BOX_STRIP_JITTER = 0.08
SIG_STAR = 11
SIG_LEGEND = 12
# The glyco grid leaves a wide band over every panel because a glycan drawing,
# a composition line and a two-part gene/site label go there. A proteome panel
# has only its protein name, so copying 1.3 would copy an empty band rather
# than the look. Same panel size, same five to a row, the gap closed to what
# the title needs.
BOX_GRID_ADJUST = dict(top=0.80, bottom=0.15, hspace=1.3)
BOX_GRID_ADJUST_PLAIN = dict(top=0.92, bottom=0.12, hspace=0.42)

STAR_CUTOFFS = [(1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (5e-2, "*")]


def stars_for(value) -> str:
    """
    Star notation for a significance value, or 'ns' if it clears 0.05.

    Four tiers, as the glyco app has always had. The proteome apps stopped at
    three, so a protein at p = 1e-9 and one at p = 5e-4 were both marked ***
    while the same two glycopeptides were marked **** and ***.
    """
    import numpy as np

    try:
        number = float(value)
    except (TypeError, ValueError):
        return "ns"

    if not np.isfinite(number):
        return "ns"

    for cutoff, stars in STAR_CUTOFFS:
        if number <= cutoff:
            return stars

    return "ns"


def significance_legend_text(metric: str = "p-value") -> str:
    """
    The footer under a box plot grid, worded as the glyco app words it.

    It names the column the stars were read from, so nobody has to assume
    whether a star means a raw p-value or a corrected one.
    """
    metric = str(metric) if metric else "p-value"
    return (
        f"Significance from {metric} in the results table:  "
        f"ns ({metric} > 0.05)   * (≤ 0.05)   ** (≤ 0.01)   "
        f"*** (≤ 0.001)   **** (≤ 0.0001)"
    )


def annotate_pair_significance(ax, value, color="black"):
    """
    The significance bracket over a two-group panel.

    Placed as a fraction of the axis rather than at a fixed value, so it lands
    in the same spot whether the panel is on a percentage scale or a log2 one.
    """
    bottom, top = ax.get_ylim()
    span = (top - bottom) or 1.0

    y = bottom + 0.86 * span
    h = 0.03 * span

    ax.plot([0, 0, 1, 1], [y, y + h, y + h, y], lw=1.2, c=color, clip_on=False)
    ax.text(
        0.5, y + h, stars_for(value),
        ha="center", va="bottom",
        fontsize=SIG_STAR, fontweight=LABEL_WEIGHT, color=color, clip_on=False,
    )


def style_box_axis(ax, y_label, show_ylabel, xticklabels,
                   y_limits=None, y_ticks=None, rotation=0):
    """
    One box plot panel, styled as the glyco app styles it.

    show_ylabel is the part worth keeping: in a grid only the first panel of a
    row carries the y title, so the panels sit close together instead of each
    one reserving room for the same words.
    """
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    if y_ticks is not None:
        ax.set_yticks(y_ticks)

    ax.set_xlabel("")
    # Fix the tick positions before naming them, as the glyco grid does. Naming
    # them against an automatic locator makes matplotlib warn that the labels
    # may not land on the ticks they were meant for.
    ax.set_xticks(range(len(xticklabels)))
    ax.set_xticklabels(xticklabels, fontsize=AXIS_LABEL,
                       fontweight=LABEL_WEIGHT, rotation=rotation)

    ax.set_ylabel(y_label if show_ylabel else "",
                  fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT)

    ax.grid(False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_linewidth(1.0)

    ax.tick_params(axis="both", labelsize=TICK, left=True, bottom=True)


def finalize_box_grid(fig, legend_text=None, header_room=False):
    """
    Spacing and footer for a finished box plot page, as the glyco app has them.

    header_room is for panels that carry a drawing above them, as the glyco
    ones do. Without it the gap between rows closes to what a plain title
    needs.
    """
    fig.tight_layout()
    fig.subplots_adjust(**(BOX_GRID_ADJUST if header_room else BOX_GRID_ADJUST_PLAIN))
    if legend_text:
        fig.text(0.5, 0.02, legend_text, ha="center", va="bottom",
                 fontsize=SIG_LEGEND, fontweight=LABEL_WEIGHT, color="black")
    return fig


# ---------------------------------------------------------------------------
# QC density and dendrogram
#
# Both were bare in the proteome apps: a default-size title, no axis titles at
# all, and a legend crammed inside the plot. The glyco app names both axes,
# puts the key outside on the right, and gives the dendrogram a width that
# grows with the number of samples so the leaf labels stay apart.
# ---------------------------------------------------------------------------

DENSITY_FIGSIZE = (8.5, 6)
DENSITY_LEGEND_RECT = [0, 0, 0.85, 1]


def finalize_density(fig, ax, title, xlabel="Log$_2$ Abundance", ylabel="Density",
                     legend_title="Sample"):
    """A per-sample density plot on the glyco app's layout."""
    ax.set_title(title, fontsize=FIGURE_TITLE, fontweight=LABEL_WEIGHT, pad=15)
    ax.set_xlabel(xlabel, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT)

    ax.tick_params(axis="both", labelsize=TICK, left=True, bottom=True,
                   color="black", width=1.2)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)

    # Outside on the right. A per-sample key inside the axes covers the curves
    # it is there to name once there are more than a handful of samples.
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                  title=legend_title, title_fontsize=AXIS_LABEL,
                  fontsize=LEGEND, frameon=True)
    fig.tight_layout(rect=DENSITY_LEGEND_RECT)
    return fig


def dendrogram_figsize(n_samples):
    """Wide enough that the leaf labels do not run into each other."""
    return (max(9.5, min(28, 0.48 * int(n_samples) + 5)), 6.8)


def dendrogram_leaf_fontsize(n_samples):
    """Leaf labels shrink as samples are added, down to a floor of 7."""
    return max(7, min(11, 13 - int(n_samples) // 8))


DENDROGRAM_LEAF_ROTATION = 75
DENDROGRAM_ABOVE_THRESHOLD_COLOR = "#555555"


def finalize_dendrogram(ax, distance_label="Distance", xlabel="Samples",
                        leaf_colors=None):
    """
    A sample dendrogram on the glyco app's layout.

    leaf_colors maps a leaf's displayed label to a colour, which is how the
    glyco app shows at a glance whether the clustering agrees with the groups.
    """
    ax.set_xlabel(xlabel, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT, labelpad=18)
    ax.set_ylabel(distance_label, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT)

    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)

    ax.tick_params(axis="x", which="major", bottom=True, top=False,
                   labelbottom=True, labeltop=False, length=5, width=1, pad=6)
    ax.tick_params(axis="y", which="major", left=True, right=False,
                   labelleft=True, length=5, width=1, pad=4)

    for tick in ax.get_xticklabels():
        tick.set_fontweight(LABEL_WEIGHT)
        tick.set_rotation(DENDROGRAM_LEAF_ROTATION)
        tick.set_ha("right")
        if leaf_colors:
            tick.set_color(leaf_colors.get(tick.get_text(), "#333333"))
    return ax


# ---------------------------------------------------------------------------
# Static twins for the interactive plots
#
# An interactive plot cannot go in a paper: it is a web page, and exporting one
# as an image needs a browser installed on the machine, which is not there on
# the hosted site or in the packaged builds. So every interactive plot needs a
# matplotlib twin that can be saved as PNG, SVG or PDF.
#
# Rather than a hand-written twin for each of the sixteen, these three cover
# the shapes they come in: a scatter coloured by category, a bar chart either
# way up, and a histogram. The caller passes the same columns it passed to
# plotly, so the two show the same thing.
# ---------------------------------------------------------------------------


# Plotly's own default categorical colours. The static twin uses the same
# list, so switching between the two views does not change which colour a
# category is.
PLOTLY_QUALITATIVE = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]


def categorical_colors(labels, defaults=None):
    """A colour per category, in the order the categories first appear."""
    palette = defaults or PLOTLY_QUALITATIVE
    seen = []
    for label in labels:
        text = str(label)
        if text not in seen:
            seen.append(text)
    return {text: palette[i % len(palette)] for i, text in enumerate(seen)}


def _new_axes(figsize):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    clean_spines(ax)
    return fig, ax


def _finish(fig, ax, xlabel, ylabel, title, legend_title=None, legend=True):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=AXIS_LABEL, fontweight=LABEL_WEIGHT)
    if title:
        ax.set_title(title, fontsize=PANEL_TITLE, fontweight=LABEL_WEIGHT, pad=12)
    style_axes(ax)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
                  fontsize=LEGEND, title=legend_title,
                  title_fontsize=LEGEND if legend_title else None)
        fig.tight_layout(rect=[0, 0, 0.80, 1])
    else:
        fig.tight_layout()
    return fig


def static_scatter(df, x, y, color=None, size=None, color_map=None,
                   xlabel=None, ylabel=None, title="", legend_title=None,
                   hlines=(), vlines=(), figsize=(9.0, 6.5),
                   size_range=(20, 220), alpha=0.85,
                   rotate_xticks=None, cmap="coolwarm", tick_size=None):
    """
    A scatter drawn the way the glyco app draws its scatters.

    The colour column may be categories or numbers, and the two need entirely
    different treatment. A fold change coloured as if it were a list of
    categories gives one legend entry per distinct value, which on a real
    dataset is one entry per point: the key then fills the figure and the plot
    is squeezed into a corner. Numbers get a colour bar instead.
    """
    import numpy as np
    import pandas as pd

    fig, ax = _new_axes(figsize)

    for value in (hlines or ()):
        ax.axhline(value, color="#555555",
                   ls="--" if value == 0 else ":", lw=1.0)
    for value in (vlines or ()):
        ax.axvline(value, color="#555555",
                   ls="--" if value == 0 else ":", lw=1.0)

    if size is not None and size in df.columns:
        raw = df[size].astype(float).to_numpy()
        lo, hi = np.nanmin(raw), np.nanmax(raw)
        span = (hi - lo) or 1.0
        marker_size = size_range[0] + (raw - lo) / span * (size_range[1] - size_range[0])
    else:
        marker_size = 40

    numeric_color = False
    if color and color in df.columns:
        values = pd.to_numeric(df[color], errors="coerce")
        # Treated as a measurement, not a label, when nearly every value parses
        # as a number and there are more distinct values than a key could hold.
        numeric_color = (values.notna().mean() > 0.9
                         and df[color].nunique(dropna=True) > 12)

    if numeric_color:
        values = pd.to_numeric(df[color], errors="coerce")
        limit = float(np.nanmax(np.abs(values.to_numpy()))) if values.notna().any() else 1.0
        points = ax.scatter(df[x], df[y], c=values, s=marker_size, alpha=alpha,
                            cmap=cmap, vmin=-limit, vmax=limit, edgecolors="none")
        bar = fig.colorbar(points, ax=ax, fraction=0.035, pad=0.02)
        bar.set_label(legend_title or color, fontsize=AXIS_LABEL,
                      fontweight=LABEL_WEIGHT)
        bar.ax.tick_params(labelsize=ANNOTATION)
    elif color and color in df.columns:
        for name, part in df.groupby(color, dropna=False, sort=False):
            part_size = (marker_size[df[color].eq(name).to_numpy()]
                         if hasattr(marker_size, "__len__") else marker_size)
            ax.scatter(part[x], part[y], s=part_size, alpha=alpha,
                       label=str(name), edgecolors="none",
                       color=(color_map or {}).get(str(name)))
    else:
        ax.scatter(df[x], df[y], s=marker_size, alpha=alpha, edgecolors="none")

    if rotate_xticks:
        for label in ax.get_xticklabels():
            label.set_rotation(rotate_xticks)
            label.set_ha("right")

    fig = _finish(fig, ax, xlabel or x, ylabel or y, title, legend_title,
                  legend=not numeric_color)
    if tick_size:
        # A crowded axis is one of the cases the shared sizes leave alone: 75
        # site names down the side at 12 point are a solid block of ink.
        ax.tick_params(axis="both", labelsize=tick_size)
    return fig


def static_bar(df, category, value, color_map=None, horizontal=False,
               xlabel=None, ylabel=None, title="", figsize=None):
    """A bar chart, upright or on its side, with no grid behind it."""
    names = df[category].astype(str).tolist()
    values = df[value].astype(float).tolist()
    colors = [(color_map or {}).get(n) for n in names] if color_map else None

    if horizontal:
        fig, ax = _new_axes(figsize or (9.0, max(4.0, 0.34 * len(names) + 1.2)))
        ax.barh(range(len(names)), values, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=TICK, fontweight=LABEL_WEIGHT)
    else:
        fig, ax = _new_axes(figsize or (9.0, 5.2))
        ax.bar(range(len(names)), values, color=colors)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=TICK, fontweight=LABEL_WEIGHT,
                           rotation=35, ha="right")

    return _finish(fig, ax, xlabel, ylabel, title, legend=False)


def static_histogram(df, value, group=None, bins=60, color_map=None,
                     xlabel=None, ylabel="count", title="", legend_title=None,
                     vlines=(), figsize=(10.0, 5.5)):
    """Overlaid histograms, one per group, with no grid behind them."""
    fig, ax = _new_axes(figsize)

    for line in (vlines or ()):
        ax.axvline(line, color="#555555", ls="--" if line == 0 else ":", lw=1.0)

    if group and group in df.columns:
        for name, part in df.groupby(group, dropna=False, sort=False):
            ax.hist(part[value].dropna(), bins=bins, alpha=0.6,
                    label=str(name), color=(color_map or {}).get(str(name)))
    else:
        ax.hist(df[value].dropna(), bins=bins, alpha=0.85)

    return _finish(fig, ax, xlabel or value, ylabel, title, legend_title)


# ---------------------------------------------------------------------------
# Group colours
#
# Read out of the glyco app, which uses a different pair for its heatmap than
# for its box plots. Matched plot for plot rather than flattened to one pair,
# so a proteome heatmap looks like a glyco heatmap and a proteome box plot
# looks like a glyco box plot.
# ---------------------------------------------------------------------------

HEATMAP_GROUP_COLORS = ["#87CEEB", "#FA8072"]
BOXPLOT_GROUP_COLORS = ["#1f77b4", "#d62728"]
ANOVA_GROUP_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def group_colors(labels, defaults):
    """A colour for each group label, cycling the list if there are more."""
    return {label: defaults[i % len(defaults)] for i, label in enumerate(labels)}