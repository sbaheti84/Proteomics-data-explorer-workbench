"""
Matplotlib figure helpers.

Why this file exists
--------------------
Matplotlib keeps a reference to every figure built through pyplot in a global
registry. Streamlit re-runs the whole script whenever a widget changes, so a
figure that is never closed stays in memory until the process exits. Over a
working session that shows up as memory use that only ever climbs, and on a
hosted server it ends with the app being killed.

How to use it
-------------
Draw figures with show_figure() instead of st.pyplot(). It draws the figure and
releases it in the same step:

    from figure_utils import show_figure

    fig, ax = plt.subplots()
    ax.plot(x, y)
    show_figure(fig)

Call close_all_figures() once at the start of a run to drop anything an earlier
run left behind.

Closing a figure does not make it unusable. The object stays valid, so code that
keeps a figure for a PDF report or a download button can still call savefig on
it afterwards. Only the pyplot registry entry goes away.
"""

from __future__ import annotations

import logging

import matplotlib

# fontTools reads the font files Matplotlib embeds when a figure is saved as a
# PDF or PS, and complains about two harmless things in some system fonts: a
# few spare bytes at the end of the font's name table, and a creation date too
# small to be the format's own kind of timestamp. Neither says anything about
# the data or the figure. Set here as well as in app.py so a launcher started
# on its own is as quiet as one started from the hub. Errors still get through.
logging.getLogger("fontTools").setLevel(logging.ERROR)

# Matplotlib reports that it cannot find a bold cut of its maths fonts and
# falls back to the regular one. That is the right fallback and there is no
# bold cut to install, so the line is noise: it fires once per face per
# figure that contains a subscript, which is most of them.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# The app renders plots to an image buffer and never opens a window, so use the
# non-interactive backend. This keeps GUI toolkits from being loaded, which
# matters most in the packaged desktop builds.
try:
    matplotlib.use("Agg")
except Exception:
    pass

import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

__all__ = [
    "show_figure",
    "close_figure",
    "close_all_figures",
    "open_figure_count",
    "plot_help",
]

# Streamlit still accepts use_container_width but prints a deprecation notice on
# every call. Translating it here keeps the call sites unchanged and the logs quiet.
_WIDTH_FOR_FLAG = {True: "stretch", False: "content"}


def _as_figure(obj):
    """
    Return the Figure behind obj, or None if there is none.

    Accepts a Figure, or a Seaborn grid such as the value returned by
    sns.clustermap, which holds its Figure in .figure (and .fig).
    """
    if isinstance(obj, Figure):
        return obj

    for name in ("figure", "fig"):
        candidate = getattr(obj, name, None)
        if isinstance(candidate, Figure):
            return candidate

    return None


def _normalise_width(kwargs: dict) -> dict:
    """Convert the retired use_container_width flag into the width argument."""
    flag = kwargs.pop("use_container_width", None)

    if flag is not None and "width" not in kwargs:
        width = _WIDTH_FOR_FLAG.get(bool(flag))
        if width is not None:
            kwargs["width"] = width

    return kwargs


def show_figure(obj, **kwargs):
    """
    Draw a figure in the app, then release it.

    Takes the same keyword arguments as st.pyplot. Pass a Figure or a Seaborn
    grid. The figure is closed once it has been drawn, so it stops taking up
    memory, but the object itself remains usable for savefig.
    """
    figure = _as_figure(obj)
    kwargs = _normalise_width(kwargs)

    try:
        st.pyplot(figure if figure is not None else obj, **kwargs)
    finally:
        close_figure(figure)


def close_figure(obj):
    """Release a single figure. Accepts a Figure, a Seaborn grid, or None."""
    figure = _as_figure(obj) if obj is not None else None

    if figure is None:
        return

    try:
        plt.close(figure)
    except Exception:
        pass


def close_all_figures():
    """
    Release every figure pyplot is still holding.

    Safe to call at the start of a run. A figure that has already been drawn, or
    that is being kept for a report, can still be written to a file afterwards.
    """
    try:
        plt.close("all")
    except Exception:
        pass


def open_figure_count() -> int:
    """
    How many figures pyplot is holding right now.

    Useful when checking whether figures are being released. Returns -1 if the
    count cannot be read.
    """
    try:
        from matplotlib import _pylab_helpers

        return len(_pylab_helpers.Gcf.figs)
    except Exception:
        return -1


def plot_help(what_it_shows: str,
              how_it_is_made=None,
              formula=None,
              read_it_as: str = None,
              caveat: str = None,
              title: str = "How this is made",
              expanded: bool = False,
              key: str = None):
    """
    A folded note under a plot saying what it is and how it was worked out.

    Every plot in these apps is the end of a calculation, and until now the
    calculation lived only in the code. Someone reading a figure in a meeting
    could not say what the number on the axis was, and someone writing a
    methods section had to come and ask. This puts it under the plot, folded
    away so it costs nothing to the person who already knows.

    Pass what you have. Anything left out is simply not drawn:

      what_it_shows   one or two sentences, in words, no symbols
      how_it_is_made  the steps, as a list of strings or one string
      formula         the arithmetic, shown as code so it can be copied
      read_it_as      what a reader should conclude from a given shape
      caveat          what the plot cannot tell them, where that matters

    Nothing here is computed: it is written by the call site, which is the
    only place that knows what was actually done.
    """
    import streamlit as st

    with st.expander(title, expanded=expanded):
        if what_it_shows:
            st.markdown(f"**What it shows.** {what_it_shows}")

        if how_it_is_made:
            steps = ([how_it_is_made] if isinstance(how_it_is_made, str)
                     else list(how_it_is_made))
            st.markdown("**How it is worked out.**")
            if len(steps) == 1:
                st.markdown(steps[0])
            else:
                for number, step in enumerate(steps, start=1):
                    st.markdown(f"{number}. {step}")

        if formula:
            st.markdown("**Formula.**")
            st.code(formula.strip("\n"), language="text")

        if read_it_as:
            st.markdown(f"**Reading it.** {read_it_as}")

        if caveat:
            st.markdown(f"**What it cannot tell you.** {caveat}")