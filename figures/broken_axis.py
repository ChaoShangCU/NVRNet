# broken_axis.py — one column of stacked one-curve-per-segment panels drawn as a single broken PL axis
# (denores_v2 (a-c), hfresexp_v2 (a-c), hfresexp_v2_supp time panels).
#
#   * the segments of a column touch (gridspec hspace = 0); the horizontal spines between them are removed, the left
#     and right spines are kept (right=False drops the right one), and every break is marked on both kept spines by a
#     pair of slanted dashes (upper segment: bottom end, lower segment: top end; d = 0.012 in axes coordinates as in the
#     standard matplotlib broken-axis construction, each dash moved 1.5 d into its own segment so that the pair stays
#     visible with hspace = 0);
#   * every segment of a column gets the same PL span (largest data range of the column + 10 %), centred on its own
#     data, so amplitudes compare directly between rows; tick values are the true PL of each trace (no offsets);
#   * 2-3 ticks per segment, kept clear of the breaks so labels of neighbouring segments do not collide;
#   * x ticks and labels on the bottom segment only (shared t axis).
from __future__ import annotations
import numpy as np
import matplotlib.ticker as mticker


def column_span(ranges, margin=0.10):
    """(lo, hi) of what each segment of a column shows -> the PL span shared by all of them"""
    return max(hi - lo for lo, hi in ranges) * (1 + margin)


def segment_ticks(y0, y1, edge=0.12):
    """2-3 round tick values inside (y0, y1), at least edge * (y1 - y0) away from both ends"""
    lo, hi = y0 + edge * (y1 - y0), y1 - edge * (y1 - y0)
    for nb in range(1, 8):
        t = mticker.MaxNLocator(nb, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
        t = t[(t >= lo - 1e-9) & (t <= hi + 1e-9)]
        if len(t) >= 2: return t if len(t) <= 3 else t[::2][:3]
    return t


def style_column(axes, ranges, span=None, d=0.012, gap=1.5, lw=0.8, right=True):
    """axes: the segments of one column, top -> bottom; ranges: (lo, hi) of each segment's data.
    With hspace = 0 the two dashes of a break would coincide on the join, so each is moved gap * d (axes coordinates
    of its own segment) away from it, into its segment: two parallel dashes straddling the break.
    Returns the span used."""
    span = column_span(ranges) if span is None else span
    n = len(axes)
    for k, (ax, (lo, hi)) in enumerate(zip(axes, ranges)):
        c = 0.5 * (lo + hi); y0, y1 = c - span / 2, c + span / 2
        ax.set_ylim(y0, y1); ax.set_yticks(segment_ticks(y0, y1))
        ax.spines["right"].set_visible(right); ax.tick_params(axis="y", right=False)
        if k > 0: ax.spines["top"].set_visible(False)
        if k < n - 1:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax.tick_params(axis="x", top=False)
    for k, ax in enumerate(axes):                                 # paired slanted dashes at every break of the kept spines
        kw = dict(transform=ax.transAxes, color="k", clip_on=False, lw=lw)
        g = gap * d
        for x in ((0.0, 1.0) if right else (0.0,)):
            if k < n - 1: ax.plot((x - d, x + d), (g - d, g + d), **kw)         # upper segment, bottom end
            if k > 0: ax.plot((x - d, x + d), (1 - g - d, 1 - g + d), **kw)     # lower segment, top end
    return span
