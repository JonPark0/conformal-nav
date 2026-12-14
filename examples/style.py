"""Shared figure style: one look for every figure in docs/img."""
import matplotlib as mpl

PATH = "tab:blue"          # this planner
PATH_ALT = "tab:cyan"      # tightened variant
PATH_TIME = "tab:orange"   # time cost
OPTIMAL = "k"              # reference shortest path (dashed)
BASELINE = "tab:purple"    # grid baselines
APF = "tab:red"
START, GOAL = "tab:green", "tab:red"
OBST, FREE = 0.25, 1.0     # grey levels
CMAP_DIST = "viridis"      # clearance / distance
CMAP_SPEED = "plasma_r"    # stretch / slowness
CMAP_IMP = "inferno_r"     # importance


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.framealpha": 0.9, "image.interpolation": "nearest",
    })


def endpoints(ax, A, B):
    ax.plot(A.real, A.imag, "o", color=START, ms=8, zorder=5)
    ax.plot(B.real, B.imag, "*", color=GOAL, ms=13, zorder=5)


def occupancy(ax, occ, res, origin=0j, alpha=1.0):
    import numpy as np
    H, W = occ.shape
    ext = (origin.real, origin.real + W * res, origin.imag, origin.imag + H * res)
    ax.imshow(np.where(occ, OBST, FREE), cmap="gray", origin="lower", vmin=0, vmax=1,
              extent=ext, alpha=alpha)
    return ext
