"""
render_fig_s1_final.py - Publication-ready Supplementary Fig. S1 (visually verified layout).

Usage:
    python render_fig_s1_final.py
Writes Supplementary_Fig_S1_clean.pdf, .svg and .png (600 dpi) in the current folder.
Requires matplotlib only.
"""
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# --- fill before final rendering -------------------------------------------------------------
TODO_TRAIN_EMPTY = "27"  # training images without bacilli in the annotations (28 in the converted labels)
# ---------------------------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

EDGE, MAIN_FC, EXCL_FC, SIDE_FC, GROUP_FC, TXT = (
    "#3A3A3A", "#FFFFFF", "#F1F3F5", "#FFFFFF", "#F8F9FA", "#111111"
)

FIG_W, FIG_H = 7.4, 6.25
TOP, BOTTOM = 0.975, 0.10
AX_H = FIG_H * (TOP - BOTTOM)


def line_h(size, mult=1.32):
    return size * mult / 72.0 / AX_H


def draw_styled_box(ax, x, y, w, paragraphs, kind="main", size=6.8, h=None, align="center"):
    total_lh = sum(len(lines) * line_h(fs) for lines, _, fs in paragraphs)
    pad_v = line_h(size) * 0.92
    h = h if h is not None else total_lh + 2 * pad_v
    fc = {"main": MAIN_FC, "excl": EXCL_FC, "side": SIDE_FC}[kind]
    ls = "--" if kind == "side" else "-"
    lw = 0.72 if kind == "main" else 0.68
    patch = FancyBboxPatch(
        (x, y - h), w, h, boxstyle="square,pad=0",
        lw=lw, ec=EDGE, fc=fc, ls=ls, transform=ax.transAxes
    )
    ax.add_patch(patch)

    cur_y = y - (h - total_lh) / 2.0
    texts = []
    tx = x + w / 2.0 if align == "center" else x + 0.025
    ha = "center" if align == "center" else "left"
    for lines, is_bold, fs in paragraphs:
        lh = line_h(fs)
        for line in lines:
            cur_y -= lh / 2.0
            t = ax.text(
                tx, cur_y, line, ha=ha, va="center",
                fontsize=fs, color=TXT,
                fontweight="bold" if is_bold else "normal",
                transform=ax.transAxes
            )
            texts.append(t)
            cur_y -= lh / 2.0

    anchors = {
        "top": (x + w / 2.0, y),
        "bottom": (x + w / 2.0, y - h),
        "right": (x + w, y - h / 2.0),
        "left": (x, y - h / 2.0),
    }
    return h, anchors, patch, texts


def arrow(ax, p, q, dashed=False):
    ax.annotate(
        "", xy=q, xytext=p, xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>", lw=0.72, color=EDGE,
            shrinkA=0, shrinkB=0, mutation_scale=7.0,
            linestyle="--" if dashed else "-"
        )
    )


def panel_steps(ax, title, steps):
    ax.set_axis_off()
    ax.text(0.0, 1.0, title, ha="left", va="top", fontsize=8.0, fontweight="bold",
            color=TXT, transform=ax.transAxes)
    mx, mw = 0.0, 0.455
    ex, ew = 0.525, 0.475
    gap = 0.036
    y = 0.945
    prev = None
    info = []
    for main_paras, excl_paras, excl_kind in steps:
        h_main = sum(len(ls) * line_h(fs) for ls, _, fs in main_paras)
        h_excl = sum(len(ls) * line_h(fs) for ls, _, fs in excl_paras)
        h = max(h_main, h_excl) + 2 * line_h(6.8) * 0.92
        _, b, pb, tb = draw_styled_box(ax, mx, y, mw, main_paras, kind="main", size=6.8, h=h)
        _, e, pe, te = draw_styled_box(ax, ex, y, ew, excl_paras, kind=excl_kind, size=6.1, h=h)
        info.append(("main", pb, tb))
        info.append((excl_kind, pe, te))
        arrow(ax, b["right"], e["left"], dashed=(excl_kind == "side"))
        if prev is not None:
            arrow(ax, prev["bottom"], b["top"])
        prev = b
        y -= h + gap
    return y, prev, info


def draw_terminal_group(ax, top_y, bottom_y, prev, terminals):
    """Draw Downstream analyses container anchored between top_y and shared bottom_y."""
    group_h = top_y - bottom_y
    outer = FancyBboxPatch(
        (0.0, bottom_y), 1.0, group_h,
        boxstyle="square,pad=0", lw=0.72, ec=EDGE, fc=GROUP_FC,
        ls="-", transform=ax.transAxes
    )
    ax.add_patch(outer)
    arrow(ax, prev["bottom"], (prev["bottom"][0], top_y))

    hdr_h = line_h(6.5) + 0.016
    ax.text(0.5, top_y - hdr_h / 2.0 - 0.002,
            "Downstream analyses", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=TXT, transform=ax.transAxes)

    avail_h = group_h - hdr_h - 0.032
    row_gap = 0.014
    n = len(terminals)
    # distribute heights proportionally to line count + slight padding
    weights = [len(t) * 1.0 + 0.9 for t in terminals]
    total_w = sum(weights)
    sub_heights = [(avail_h - row_gap * (n - 1)) * (w / total_w) for w in weights]

    cy = top_y - hdr_h - 0.012
    info = []
    for t_lines, sh in zip(terminals, sub_heights):
        _, _, pt, tt = draw_styled_box(
            ax, 0.022, cy, 1.0 - 0.044, [(t_lines, False, 6.15)],
            kind="main", size=6.15, h=sh, align="left"
        )
        info.append(("term_item", pt, tt))
        cy -= sh + row_gap
    return info


fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
fig.subplots_adjust(left=0.02, right=0.98, top=TOP, bottom=BOTTOM, wspace=0.07)

steps_A = [
    (
        [(["Mendeley release"], True, 6.8), (["1,650 image files"], False, 6.45)],
        [(["212 PNG files set aside: same",
           "stem as a JPEG, different field.",
           "12 PNG-only images kept;",
           "1 box relabelled (class 1 → 0)"], False, 6.1)],
        "excl",
    ),
    (
        [(["Labelled images"], True, 6.8), (["1,438 images; 11,447 boxes"], False, 6.45)],
        [(["155 near-duplicates removed:",
           "291 images in 136 dHash groups",
           "reduced to 1 image per group"], False, 6.1)],
        "excl",
    ),
    (
        [(["Deduplicated images"], True, 6.8), (["1,283 images; 10,507 boxes"], False, 6.45)],
        [(["Camera-label test: 1,218 images",
           "(65 removed, 1 per group with",
           "conflicting camera labels)"], False, 6.1)],
        "side",
    ),
    (
        [(["Split 80/10/10, seed 42"], True, 6.8),
         (["Train: 1,026 (8,477 boxes)",
           "Validation: 128 (1,021 boxes)",
           "Test: 129 (1,009 boxes)"], False, 6.25)],
        [(["Images without bacilli:",
           "2 validation, 6 test;",
           f"training: {TODO_TRAIN_EMPTY}"], False, 6.1)],
        "excl",
    ),
]

terminals_A = [
    ["• Training: 1,026 images. Checkpoint selection: 128 validation images."],
    ["• Conformal risk control: 123 test images with bacilli (primary);",
     "  249 pooled validation + test images (secondary)."],
    ["• Source-only transfer calibration: 249 images with bacilli,",
     "  repeated on the 123 test images alone."],
]

steps_B = [
    (
        [(["ZNSM-iDB release"], True, 6.8), (["3,519 image files"], False, 6.45)],
        [(["756 byte-identical copies",
           "(546 groups) counted once"], False, 6.1)],
        "excl",
    ),
    (
        [(["Distinct images"], True, 6.8), (["2,763"], False, 6.45)],
        [(["Autofocus series: 559 files,",
           "558 distinct (M1: 159, M2: 200,",
           "M3: 200; 1 identical pair in",
           "M1 set 7); quality gate only"], False, 6.1)],
        "excl",
    ),
    (
        [(["Distinct non-autofocus", "images"], True, 6.65),
         (["2,205"], False, 6.45)],
        [(["62 distinct images with",
           "conflicting labels removed",
           "(134 raw files; 72 extra copies",
           "already counted in 756 above)"], False, 6.1)],
        "excl",
    ),
    (
        [(["Conflict-free images"], True, 6.8),
         (["2,143 total",
           "M1: 473 pos / 1 neg",
           "M2: 589 pos / 37 neg",
           "M3: 993 pos / 50 neg"], False, 6.25)],
        [(["M1 excluded from specificity,",
           "false-positive and referral",
           "analyses (only 1 negative)"], False, 6.1)],
        "excl",
    ),
]

terminals_B = [
    ["• Transfer & recalibration (incl. calibration-conditional):",
     "  positives M1: 473, M2: 589, M3: 993."],
    ["• Three-way rule per draw: M2 (20+20 cal / 569+17 test);",
     "  M3 (20+20 cal / 973+30 test)."],
    ["• Folder analyses: held-out-folder calibration over all positive",
     "  folders (12 / 11 / 16); pairwise separability for folders ≥10 images."],
]

yA, prevA, infoA = panel_steps(axA, "a   Mendeley ZN dataset (source)", steps_A)
yB, prevB, infoB = panel_steps(axB, "b   ZNSM-iDB (target)", steps_B)

# Share exact bottom alignment across both panels!
shared_bottom = 0.015
infoA += draw_terminal_group(axA, yA, shared_bottom, prevA, terminals_A)
infoB += draw_terminal_group(axB, yB, shared_bottom, prevB, terminals_B)

# Clean two-line footnote with no awkward break inside "M1–M3: Microscopes 1–3"
ft_lines = [
    "Reconciliation: 2,205 distinct non-autofocus + 558 distinct autofocus images = 2,763 = 3,519 files − 756 copies, so the two sets do not overlap.",
    "Training labels: one box (image sputum_val_0019) was lost in label conversion, so the detectors were trained on 8,476 boxes, with 28 empty images.",
    "Grey boxes: exclusions; dashed box: side analysis; bottom containers: downstream analyses. M1–M3: Microscopes 1–3; pos/neg: positive/negative; cal: calibration."
]
ft = fig.text(0.02, 0.072, "\n".join(ft_lines), ha="left", va="top", fontsize=6.05, color=TXT, linespacing=1.35)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
fig_bb = fig.get_window_extent(renderer)
ft_bb = ft.get_window_extent(renderer)

print(f"Panel A steps end y={yA:.4f} | Panel B steps end y={yB:.4f} | shared bottom={shared_bottom:.4f}")
print(f"Footnote y (fig norm): [{ft_bb.y0/fig_bb.height:.3f}, {ft_bb.y1/fig_bb.height:.3f}]")
for pname, info, ax in [("Panel A", infoA, axA), ("Panel B", infoB, axB)]:
    ax_bb = ax.get_window_extent(renderer)
    issues = 0
    min_hpad, min_vpad = 1e9, 1e9
    for kind, patch, texts in info:
        pb = patch.get_window_extent(renderer)
        if pb.y0 < ax_bb.y0 or pb.y0 < ft_bb.y1:
            print(f"  [BOUNDARY ISSUE] {kind}")
            issues += 1
        for t in texts:
            tb = t.get_window_extent(renderer)
            pl, pr = tb.x0 - pb.x0, pb.x1 - tb.x1
            pb_, pt_ = tb.y0 - pb.y0, pb.y1 - tb.y1
            min_hpad = min(min_hpad, pl, pr)
            min_vpad = min(min_vpad, pb_, pt_)
            if pl < 2.0 or pr < 2.0 or pb_ < 2.0 or pt_ < 2.0:
                print(f"  [TIGHT] {kind}: '{t.get_text()}' L={pl:.1f} R={pr:.1f} B={pb_:.1f} T={pt_:.1f}")
                issues += 1
    print(f"{pname}: issues={issues}, min inner pad h={min_hpad:.1f}px, v={min_vpad:.1f}px")

fig.savefig("Supplementary_Fig_S1_clean.pdf")
fig.savefig("Supplementary_Fig_S1_clean.svg")
fig.savefig("Supplementary_Fig_S1_clean.png", dpi=600)
