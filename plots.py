"""Charts for Part 2 (matplotlib only, no Tk). Both UIs draw into a Figure with these functions."""
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from annealing import DOCK, fmt_m

PALETTE = dict(
    bg="#FFFFFF", text="#25361A", muted="#6B705F", grid="#E3E6DF", edge="#C9CFC4",
    route="#1F5673", water="#12705A", skip="#5E6B76", dock="#1F5673",
    current="#E08A2E", best="#12705A",
)


def new_figure(palette=None, size=(5.0, 4.4)):
    p = {**PALETTE, **(palette or {})}
    return Figure(figsize=size, dpi=100, facecolor=p["bg"], layout="constrained")


def _style(ax, p):
    ax.set_facecolor(p["bg"])
    ax.grid(True, color=p["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(p["edge"])
    ax.tick_params(colors=p["muted"], labelsize=9)
    ax.xaxis.label.set_color(p["text"])
    ax.yaxis.label.set_color(p["text"])


# Label positions tried around each point, in points: right-up first, then the other sides.
_LABEL_OFFSETS = [(6, 6), (-6, 6), (6, -6), (-6, -6), (0, 9), (0, -9), (9, 0), (-9, 0),
                  (12, 12), (-12, 12), (12, -12), (-12, -12)]


def _place_labels(fig, ax, beds, p):
    """Label every bed (and the dock) without labels covering each other or other markers.

    Greedy: for each label try the offsets in _LABEL_OFFSETS and keep the first one whose text
    box hits nothing already placed; if every offset collides, keep the one with the least overlap.
    Works in display pixels, so it uses the axes size the figure has right now."""
    ax.apply_aspect()
    to_px = ax.transData.transform
    pt = fig.dpi / 72.0                                    # pixels per point

    def box(cx, cy, w, h, dx, dy):
        """Text box in pixels for a label anchored at offset (dx, dy) points from (cx, cy)."""
        x0 = cx + dx * pt - (w if dx < 0 else (w / 2 if dx == 0 else 0))
        y0 = cy + dy * pt - (h if dy < 0 else (h / 2 if dy == 0 else 0))
        return (x0, y0, x0 + w, y0 + h)

    def overlap(a, b):
        return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))

    r = 6 * pt                                             # marker radius in pixels
    taken = []
    for (x, y) in [DOCK] + [(b.x, b.y) for b in beds]:
        cx, cy = to_px((x, y))
        taken.append((cx - r, cy - r, cx + r, cy + r))

    items = [("Dock", DOCK, 9, "normal", p["muted"])] + \
            [(b.name, (b.x, b.y), 10, "bold", p["text"]) for b in beds]
    for text, (x, y), size, weight, color in items:
        cx, cy = to_px((x, y))
        w, h = (0.62 * size * len(text) + 2) * pt, (size + 2) * pt
        offsets = [(6, -14)] + _LABEL_OFFSETS if text == "Dock" else _LABEL_OFFSETS
        best = None
        for dx, dy in offsets:
            bx = box(cx, cy, w, h, dx, dy)
            cost = sum(overlap(bx, t) for t in taken)
            if best is None or cost < best[0]:
                best = (cost, dx, dy, bx)
            if cost == 0:
                break
        _, dx, dy, bx = best
        taken.append(bx)
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else ("center" if dx == 0 else "left"),
                    va="top" if dy < 0 else ("center" if dy == 0 else "bottom"),
                    fontsize=size, fontweight=weight, color=color, zorder=6)


def draw_route(fig, plan, palette=None):
    """x-y map of the best route: dock, every bed labelled, Water = circle, Skip = triangle."""
    p = {**PALETTE, **(palette or {})}
    fig.clear()
    ax = fig.add_subplot(111)
    _style(ax, p)
    order = plan.anneal.best_order
    pts = [DOCK] + [(b.x, b.y) for b in order] + [DOCK]

    bend = 0.22 if len(order) == 1 else 0.0          # out-and-back: draw the two legs apart
    for a, b in zip(pts, pts[1:]):
        ax.annotate("", xy=b, xytext=a, zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=p["route"], lw=2.0, shrinkA=7,
                                    shrinkB=7, mutation_scale=13,
                                    connectionstyle=f"arc3,rad={bend}"))
    ax.scatter([b.x for b in plan.water], [b.y for b in plan.water], s=95, marker="o",
               color=p["water"], edgecolor="white", linewidth=1.4, zorder=4)
    ax.scatter([b.x for b in plan.skip], [b.y for b in plan.skip], s=85, marker="^",
               color=p["skip"], edgecolor="white", linewidth=1.2, zorder=4)
    ax.scatter([DOCK[0]], [DOCK[1]], s=100, marker="s", color=p["dock"],
               edgecolor="white", linewidth=1.4, zorder=5)
    xs = [DOCK[0]] + [b.x for b in plan.beds]
    ys = [DOCK[1]] + [b.y for b in plan.beds]
    pad = max(1.0, 0.08 * max(max(xs) - min(xs), max(ys) - min(ys), 1))
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal", adjustable="box")

    _place_labels(fig, ax, plan.beds, p)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    title = (f"Best route  •  {fmt_m(plan.anneal.best_distance)} m" if order
             else "No bed needs water  •  0 m")
    ax.set_title(title, color=p["text"], fontsize=12, fontweight="bold", loc="left")
    handles = [Line2D([0], [0], color=p["route"], lw=2.2),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=p["water"],
                      markeredgecolor="white", markersize=9),
               Line2D([0], [0], marker="^", color="none", markerfacecolor=p["skip"],
                      markeredgecolor="white", markersize=9),
               Line2D([0], [0], marker="s", color="none", markerfacecolor=p["dock"],
                      markeredgecolor="white", markersize=8)]
    fig.legend(handles, ["Route", "Water", "Skip", "Dock"], loc="outside lower center", ncol=4,
               frameon=False, labelcolor=p["text"], fontsize=9)


def draw_convergence(fig, result, palette=None):
    """Current distance and best distance so far, against iteration number (both start at the
    starting route distance at iteration 0)."""
    p = {**PALETTE, **(palette or {})}
    fig.clear()
    ax = fig.add_subplot(111)
    _style(ax, p)
    iters = range(len(result.current_history))
    ax.plot(iters, result.current_history, color=p["current"], lw=1.1, alpha=0.9,
            label="Current distance")
    # steps-post + drawn on top, so the drop from the starting distance stays visible
    ax.plot(iters, result.best_history, color=p["best"], lw=2.4, drawstyle="steps-post",
            zorder=3, label="Best distance so far")
    start = result.current_history[0]
    ax.scatter([0], [start], s=55, marker="o", color=p["best"], edgecolor="white",
               linewidth=1.4, zorder=5, clip_on=False,
               label=f"Start (iteration 0): {fmt_m(start)} m")
    lo, hi = min(result.best_history), max(result.current_history)
    pad = (hi - lo) * 0.08 or 1.0
    ax.set_ylim(max(0, lo - pad), hi + pad)
    last = max(1, len(result.current_history) - 1)
    ax.set_xlim(-0.02 * last, last)            # small margin so iteration 0 is not on the axis line
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Distance (m)")
    ax.set_title("Convergence", color=p["text"], fontsize=12, fontweight="bold", loc="left")
    leg = ax.legend(loc="upper right", frameon=True, fontsize=9)
    leg.get_frame().set_edgecolor(p["edge"])
    leg.get_frame().set_facecolor(p["bg"])
    for t in leg.get_texts():
        t.set_color(p["text"])


def draw_learning_curve(fig, history, best_epoch, palette=None):
    """Training MSE after every epoch (epoch 0 = the untrained starting point).
    The dashed line marks the epoch whose weights the pocket rule kept."""
    p = {**PALETTE, **(palette or {})}
    fig.clear()
    ax = fig.add_subplot(111)
    _style(ax, p)
    ep = [h["epoch"] for h in history]
    ms = [h["mse"] for h in history]
    ax.plot(ep, ms, color=p["current"], lw=1.6, label="Training MSE per epoch")
    best = next((h for h in history if h["epoch"] == best_epoch), None)
    if best is not None:
        ax.axvline(best_epoch, color=p["best"], lw=1.2, ls="--")
        ax.scatter([best_epoch], [best["mse"]], color=p["best"], s=42, zorder=5,
                   label=f"Kept: epoch {best_epoch} (MSE {best['mse']:.3f})")
    if min(ms) > 0:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.set_ylabel("Training MSE (log scale)")
    else:
        ax.set_ylabel("Training MSE")
    ax.set_xlim(0, max(1, ep[-1]))
    ax.set_xlabel("Epoch")
    ax.set_title("Learning curve", color=p["text"], fontsize=12, fontweight="bold", loc="left")
    leg = ax.legend(loc="upper right", frameon=True, fontsize=9)
    leg.get_frame().set_edgecolor(p["edge"])
    leg.get_frame().set_facecolor(p["bg"])
    for t in leg.get_texts():
        t.set_color(p["text"])
