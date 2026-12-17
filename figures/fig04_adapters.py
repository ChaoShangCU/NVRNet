# FIGURE 4 (adapters_v2.pdf in the manuscript): front adapter -> frozen two-stage UNet core -> back adapter.
#   python figures/fig04_adapters.py [--trace TRACE.npz] [--out STEM]       default output: <figures_out>/adapters_v2.{pdf,png}
#
# Single column (3.4 in). The 3-D geometry (blocks, core box, arrows, legend icons) is a Blender render shipped as
# figures/assets/fig04/adapters_v2_raw.png together with its pixel anchors (adapters_v2_anchors.json) and the legend
# icons. This script draws every text label as vector text and the input / output thumbnails from real data:
# NV 1 (2.23303GHz_Ramsey12_38), one 10-sweep input (panel (a) of Fig. 5) and its core output, from
# figures/assets/fig04/trace.npz. figures/fig04_export_trace.py recomputes that trace from the experiment data and
# the released weights. Needs nothing else.
import argparse
import json
import os
import sys
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread
from matplotlib.patches import Rectangle
from matplotlib.path import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures.style import register_fonts, out_dir  # noqa: E402

HERE = str(pathlib.Path(__file__).resolve().parent / "assets" / "fig04")
FIG_W_IN, DPI = 3.4, 600
PX_PT = DPI / 72.0                                   # render px per point (the render is 2040 px = 3.4 in)
FONTS = ["Liberation Sans", "Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"]   # paper: Liberation Sans (Arial metrics)
FS_BLOCK, FS_MODULE, FS_IO, FS_LEG = 8.0, 8.5, 8.0, 8.0
TEXT = "#1A1A1A"
C_SIG, C_UNC, C_DEN = "#C8373F", "#8B5A2B", "#D9622B"
C_LINE = "#2B3A42"
TAU_MAX_NS = 2000                                    # thumbnails show tau = 0 ... 2 us
THUMB_W, THUMB_H = 0.40, 0.25                        # in
OUT_W, OUT_H = 0.42, 0.30

BLOCK_TEXT = {"conv": "Conv1D", "res2": "ResBlock1D\n×2", "res": "ResBlock1D"}


def setup_fonts():
    register_fonts()                                  # Arial from config/paths.yaml, used if Liberation Sans is missing
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONTS, "pdf.fonttype": 42,
                         "axes.unicode_minus": False, "axes.linewidth": 0.5})


def pt(v):
    return v * PX_PT


def thumb(fig, W, H, x0, y0, w_in, h_in, series):
    """inset axes with its top-left corner at render px (x0, y0); size in inches; returns its px box"""
    w, h = w_in * DPI, h_in * DPI
    ax = fig.add_axes([x0 / W, 1 - (y0 + h) / H, w / W, h / H])
    for y, c, lw, lo in series:
        ax.plot(D["t"], y, color=c, lw=lw, solid_joinstyle="round")
        if lo is not None:
            ax.set_ylim(lo, None)
    ax.set_xlim(D["t"][0], D["t"][-1])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#9AA4AC"); s.set_linewidth(0.5)
    ax.set_facecolor("#F7F9FA")
    ax.margins(y=0.12)
    return (x0, y0, x0 + w, y0 + h)


def main():
    global D
    ap = argparse.ArgumentParser(description="Fig. 4 (adapters)")
    ap.add_argument("--trace", default=os.path.join(HERE, "trace.npz"), help="trace.npz (figures/fig04_export_trace.py)")
    ap.add_argument("--out", default=str(out_dir() / "adapters_v2"), help="output stem (.pdf and .png are written)")
    a = ap.parse_args()
    OUT = a.out
    setup_fonts()
    A = json.load(open(os.path.join(HERE, "adapters_v2_anchors.json")))
    img = imread(os.path.join(HERE, A["image"]))
    W, H = A["width"], A["height"]
    assert abs(W / DPI - FIG_W_IN) < 1e-6
    d = np.load(a.trace)
    m = d["t_ns"] <= TAU_MAX_NS
    D = dict(t=d["t_ns"][m] / 1000.0, noisy=d["noisy"][m], u=d["u"][m], core=d["core"][m])

    fig = plt.figure(figsize=(FIG_W_IN, FIG_W_IN * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.imshow(img, extent=(0, W, H, 0), interpolation="none", zorder=1)
    T = []                                            # (text, kind, ref) for the checks
    obst = []                                         # px boxes of thumbnails / legend icons

    def text(x, y, s, fs, kind, ref=None, **kw):
        kw.setdefault("linespacing", 1.0)
        t = ax.text(x, y, s, fontsize=fs, color=TEXT, zorder=5, **kw)
        T.append((t, kind, ref))
        return t

    # ---- block labels: vertical, centred on the block front faces
    for b in A["blocks"]:
        cx, cy = b["center_px"]
        text(cx, cy, BLOCK_TEXT[b["key"]], FS_BLOCK, "block", b, ha="center", va="center", rotation=90,
             rotation_mode="anchor", fontweight="bold")

    # ---- module labels
    gap = pt(4)
    mo = A["modules"]
    FRONT = A.get("view") in ("front", "oblique")
    if FRONT:   # one row of modules: adapter names (two lines) below, core name inside the core
        for k, s in (("front", "Front\nadapter"), ("back", "Back\nadapter")):
            bb, fp = mo[k]["bbox_px"], mo[k]["front_poly_px"]
            text(0.5 * (fp[0][0] + fp[1][0]), bb[3] + gap, s, FS_MODULE, "module", ha="center", va="top", fontweight="bold")
        fp = mo["core"]["front_poly_px"]                # core name inside the (frosted) core box, on its front face
        text(0.5 * (fp[0][0] + fp[1][0]), 0.5 * (fp[0][1] + fp[2][1]), "Frozen\ntwo-stage\nUNet\n(core)", FS_MODULE, "block",
             mo["core"], ha="center", va="center", fontweight="bold", linespacing=1.1)
    else:       # isometric: front / core below their front faces, back adapter below too
        f = mo["front"]["front_poly_px"]
        text(0.5 * (f[0][0] + f[1][0]), max(f[0][1], f[1][1]) + gap, "Front adapter", FS_MODULE, "module",
             ha="center", va="top", fontweight="bold")
        c = mo["core"]["front_poly_px"]                # right-aligned: the back adapter is just to the right
        text(mo["back"]["bbox_px"][0] - pt(3), max(c[0][1], c[1][1]) + gap, "Frozen two-stage\nUNet (core)",
             FS_MODULE, "module", ha="right", va="top", fontweight="bold", multialignment="center")
        f = mo["back"]["front_poly_px"]
        text(0.5 * (f[0][0] + f[1][0]), max(f[0][1], f[1][1]) + gap, "Back adapter", FS_MODULE, "module",
             ha="center", va="top", fontweight="bold")

    # ---- inputs: signal (above) and uncertainty (below), elbow connectors into the (+) node
    px, py = A["plus_px"]
    r = A["plus_r_px"]
    tw, th = THUMB_W * DPI, THUMB_H * DPI
    tx0 = px - r - pt(5) - tw
    vgap = pt(5)
    s_box = thumb(fig, W, H, tx0, py - vgap - th, THUMB_W, THUMB_H, [(D["noisy"], C_SIG, 0.6, None)])
    u_box = thumb(fig, W, H, tx0, py + vgap, THUMB_W, THUMB_H, [(D["u"], C_UNC, 0.6, 0.0)])
    obst += [s_box, u_box]
    for bx, sgn in ((s_box, -1), (u_box, 1)):
        ym = 0.5 * (bx[1] + bx[3])
        ax.plot([bx[2], px, px], [ym, ym, py + sgn * r], color=C_LINE, lw=0.6, zorder=3, solid_joinstyle="miter")
    xc = 0.5 * (s_box[0] + s_box[2])
    text(xc, s_box[1] - pt(1.5), "Signal\nchannel", FS_IO, "io", ha="center", va="bottom")
    text(xc, u_box[3] + pt(1.5), "Uncertainty\nchannel", FS_IO, "io", ha="center", va="top")

    # ---- output thumbnail at the tip of the last arrow
    ox, oy = A["out_tip_px"]
    ow, oh = OUT_W * DPI, OUT_H * DPI
    o_box = thumb(fig, W, H, ox + pt(2), oy - oh / 2, OUT_W, OUT_H, [(D["core"], C_DEN, 0.7, None)])
    obst.append(o_box)
    text(0.5 * (o_box[0] + o_box[2]), o_box[3] + pt(1.5), "Denoised\nsignal", FS_IO, "io", ha="center", va="top")

    # ---- legend: Trainable / Frozen. Front view: two rows centred under the core; iso: one row, top right
    ih = pt(11)
    items = [("train", "Trainable"), ("frozen", "Frozen")]
    icons = []
    for kind, _ in items:
        ic = imread(os.path.join(HERE, A["legend"][kind]))
        icons.append((ic, ih * ic.shape[1] / ic.shape[0]))
    if FRONT:
        bb = mo["core"]["bbox_px"]
        ts = [text(0, 0, label, FS_LEG, "legend", ha="left", va="center") for _, label in items]
        fig.canvas.draw()
        tws = [np.ptp(ax.transData.inverted().transform(t.get_window_extent(fig.canvas.get_renderer()))[:, 0]) for t in ts]
        iw = max(w for _, w in icons)
        tot = iw + pt(2) + max(tws)
        x = 0.5 * (bb[0] + bb[2]) - tot / 2
        y = bb[3] + pt(4)
        for (ic, w), t in zip(icons, ts):
            ax.imshow(ic, extent=(x + (iw - w) / 2, x + (iw + w) / 2, y + ih, y), interpolation="none", zorder=4)
            obst.append((x, y, x + iw, y + ih))
            t.set_position((x + iw + pt(2), y + ih / 2))
            y += ih + pt(2)
    else:
        lx, ly = W - pt(4), pt(4)
        for (ic, iw), (kind, label) in zip(icons[::-1], items[::-1]):   # right-aligned, laid out right -> left
            t = text(lx, ly + ih / 2, label, FS_LEG, "legend", ha="right", va="center")
            fig.canvas.draw()
            e = ax.transData.inverted().transform(t.get_window_extent(fig.canvas.get_renderer()))
            x1 = e[:, 0].min() - pt(2)
            ax.imshow(ic, extent=(x1 - iw, x1, ly + ih, ly), interpolation="none", zorder=4)
            obst.append((x1 - iw, ly, x1, ly + ih))
            lx = x1 - iw - pt(8)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)

    check(fig, ax, img, T, obst, W, H)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    fig.savefig(OUT + ".pdf", facecolor="white")
    fig.savefig(OUT + ".png", dpi=DPI, facecolor="white")
    print("[compose] wrote", os.path.abspath(OUT) + ".{pdf,png}", f"({FIG_W_IN} x {FIG_W_IN * H / W:.2f} in)")


def check(fig, ax, img, T, obst, W, H):
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    alpha = img[..., 3]
    boxes = []
    n = 0
    for t, kind, ref in T:
        e = inv.transform(t.get_window_extent(rnd))
        b = (e[:, 0].min(), e[:, 1].min(), e[:, 0].max(), e[:, 1].max())
        boxes.append((t.get_text().replace("\n", " "), b))
        if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
            print(f"[check] OUT OF CANVAS: {t.get_text()!r} {np.round(b)}"); n += 1
        if kind == "block":                           # must lie inside the block's front-face parallelogram
            poly = Path(ref["front_poly_px"])
            m = pt(1.5)
            corners = [(b[0] - m, b[1] - m), (b[2] + m, b[1] - m), (b[2] + m, b[3] + m), (b[0] - m, b[3] + m)]
            if not all(poly.contains_point(p) for p in corners):
                print(f"[check] block text does not fit its face: {t.get_text()!r}"); n += 1
        else:
            x0, y0, x1, y1 = (int(max(0, v)) for v in (b[0], b[1], b[2], b[3]))
            fr = (alpha[y0:min(y1, H), x0:min(x1, W)] > 0.15).mean() if x1 > x0 and y1 > y0 else 0
            if fr > 0.002:
                print(f"[check] text covers rendered geometry ({fr:.1%}): {t.get_text()!r}"); n += 1
    allb = boxes + [("thumb/icon", o) for o in obst]
    for i in range(len(allb)):
        for j in range(i + 1, len(allb)):
            a, c = allb[i][1], allb[j][1]
            if a[0] < c[2] and c[0] < a[2] and a[1] < c[3] and c[1] < a[3]:
                print(f"[check] overlap: {allb[i][0]!r} / {allb[j][0]!r}"); n += 1
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]
    print(f"[check] {n} warning(s); {len(sizes)} text objects; smallest font = {min(sizes):.1f} pt, "
          f"largest = {max(sizes):.1f} pt (figure width {fig.get_size_inches()[0]:.2f} in, printed 1:1)")


if __name__ == "__main__":
    main()
