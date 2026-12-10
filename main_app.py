"""
Materials Screening Studio v3.0 - desktop GUI

ML-accelerated DFT pre-screening & auto-stabilization:
MACE-MPA-0 / MACE-MP-0b3 / MACE-OMAT-0 / MACE-MP-0 / CHGNet + phonopy + ASE + pymatgen + Materials Project.

All heavy work runs in a worker thread (studio_core.py).  The worker never touches
Tk: it sends progress / log / result messages through a queue that the GUI drains
on the main thread.
"""

import os
import sys

from studio_config import (APP_NAME, APP_TAGLINE, APP_TITLE, APP_VERSION, Settings,
                           app_data_dir, logs_dir, mask_key, resource_path)


def _ensure_std_streams():
    """Windowed (no-console) builds have sys.stdout/stderr = None; many libraries
    (tqdm, logging, torch) crash when writing to them.  Redirect to a log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        stream = open(os.path.join(logs_dir(), "console.log"), "a", encoding="utf-8", buffering=1)
    except OSError:
        stream = open(os.devnull, "w")
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


_ensure_std_streams()

import json  # noqa: E402
import logging  # noqa: E402
import logging.handlers  # noqa: E402
import queue  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import webbrowser  # noqa: E402
import tkinter as tk  # noqa: E402
import tkinter.font as tkfont  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402,F401  (registers the 3D projection)
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

# -----------------------------------------------------------------------------
# Logging to %APPDATA%\MaterialsScreeningStudio\logs\app.log
# -----------------------------------------------------------------------------
LOG = logging.getLogger("studio")
if not LOG.handlers:
    try:
        _fh = logging.handlers.RotatingFileHandler(os.path.join(logs_dir(), "app.log"),
                                                   maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(_fh)
    except OSError:
        pass
    LOG.setLevel(logging.INFO)

# -----------------------------------------------------------------------------
# Design tokens
# -----------------------------------------------------------------------------
P = {
    "bg": "#0a1020", "panel": "#0e162b", "card": "#131d34", "card2": "#18243f", "input": "#0b1325",
    "border": "#22314f", "border_hi": "#33507f",
    "text": "#e8eef8", "text2": "#b4c1d7", "muted": "#7584a0",
    "primary": "#3b82f6", "primary_hi": "#60a5fa", "violet": "#8b5cf6", "violet_hi": "#a78bfa",
    "teal": "#14b8a6", "teal_hi": "#2dd4bf", "rose": "#e11d48", "rose_hi": "#fb7185",
    "pass": "#34d399", "warn": "#fbbf24", "fail": "#f87171", "info": "#38bdf8",
    "pass_bg": "#0d2e25", "warn_bg": "#30260c", "fail_bg": "#381419", "info_bg": "#0b2638", "na_bg": "#172238",
}
STATE_COLORS = {
    "pass": (P["pass"], P["pass_bg"]), "warn": (P["warn"], P["warn_bg"]), "fail": (P["fail"], P["fail_bg"]),
    "info": (P["info"], P["info_bg"]), "na": (P["muted"], P["na_bg"]), "run": (P["primary_hi"], P["info_bg"]),
}
IMAGE_FORMATS = ["PNG", "JPG", "TIFF", "PDF", "SVG", "EPS"]
DPI_OPTIONS = ["150", "300", "600", "900", "1200", "1500", "1800"]
EXT_MAP = {"PNG": ".png", "JPG": ".jpg", "TIFF": ".tiff", "PDF": ".pdf", "SVG": ".svg", "EPS": ".eps"}
MP_KEY_URL = "https://next-gen.materialsproject.org/api"
UI_FONT = "Segoe UI"
UI_FONT_SB = "Segoe UI Semibold"
MONO_FONT = "Consolas"


def _enable_hidpi():
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _json_default(obj):
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def save_figure(fig, path, fmt, dpi):
    fmt = fmt.upper()
    ext = EXT_MAP.get(fmt, ".png")
    if not path.lower().endswith(ext):
        path += ext
    kwargs = dict(dpi=dpi, bbox_inches="tight", facecolor="white")
    if fmt == "JPG":
        fig.savefig(path, format="jpeg", pil_kwargs={"quality": 95}, **kwargs)
    elif fmt == "TIFF":
        fig.savefig(path, format="tiff", pil_kwargs={"compression": "tiff_lzw"}, **kwargs)
    else:
        fig.savefig(path, format=fmt.lower(), **kwargs)
    return path


def draw_logo(canvas, cx, cy, r):
    """Vector logo: gradient disc + hexagonal crystal motif."""
    steps = 18
    for i in range(steps):
        t = i / (steps - 1)
        c0 = np.array([0x8b, 0x5c, 0xf6])
        c1 = np.array([0x14, 0xb8, 0xa6])
        col = "#%02x%02x%02x" % tuple(int(v) for v in (c0 + (c1 - c0) * t))
        rr = r * (1.0 - 0.45 * t)
        canvas.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, fill=col, outline="")
    ang = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
    pts = [(cx + 0.58 * r * np.cos(a), cy + 0.58 * r * np.sin(a)) for a in ang]
    for x, y in pts:
        canvas.create_line(cx, cy, x, y, fill="#ffffff", width=max(1, int(r * 0.07)))
    for k in range(6):
        x0, y0 = pts[k]
        x1, y1 = pts[(k + 1) % 6]
        canvas.create_line(x0, y0, x1, y1, fill="#dbeafe", width=max(1, int(r * 0.04)))
    for x, y in pts:
        s = r * 0.13
        canvas.create_oval(x - s, y - s, x + s, y + s, fill="#e0f2fe", outline="")
    s = r * 0.2
    canvas.create_oval(cx - s, cy - s, cx + s, cy + s, fill="#ffffff", outline="")


# -----------------------------------------------------------------------------
# 3D rendering helpers
# -----------------------------------------------------------------------------
_LIGHT = np.array([-0.35, -0.45, 0.82]) / np.linalg.norm([-0.35, -0.45, 0.82])
_HALF = (_LIGHT + np.array([0.0, 0.0, 1.0])) / np.linalg.norm(_LIGHT + np.array([0.0, 0.0, 1.0]))
_SPHERE_CACHE = {}


def _shade(nx, ny, nz, rgb, spec_power=28, spec_amp=0.30):
    ndotl = nx * _LIGHT[0] + ny * _LIGHT[1] + nz * _LIGHT[2]
    wrap = np.clip((ndotl + 0.65) / 1.65, 0.0, 1.0)
    shading = 0.50 + 0.50 * wrap ** 0.85
    ndoth = np.clip(nx * _HALF[0] + ny * _HALF[1] + nz * _HALF[2], 0.0, 1.0)
    spec = (ndoth ** spec_power) * spec_amp
    out = np.empty(nx.shape + (4,))
    for c in range(3):
        out[..., c] = np.clip(rgb[c] * shading + spec, 0.0, 1.0)
    out[..., 3] = 1.0
    return out


def _unit_sphere(nu, nv):
    key = (nu, nv)
    if key not in _SPHERE_CACHE:
        u = np.linspace(0, 2 * np.pi, nu)
        v = np.linspace(0, np.pi, nv)
        _SPHERE_CACHE[key] = (np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
                              np.outer(np.ones_like(u), np.cos(v)))
    return _SPHERE_CACHE[key]


def _add_sphere(ax, center, radius, rgb, res):
    nx, ny, nz = _unit_sphere(*res)
    ax.plot_surface(center[0] + radius * nx, center[1] + radius * ny, center[2] + radius * nz,
                    rstride=1, cstride=1, facecolors=_shade(nx, ny, nz, rgb), linewidth=0,
                    antialiased=False, shade=False)


def _add_cylinder(ax, p1, p2, radius, rgb, sides=12):
    p1 = np.asarray(p1, float)
    vec = np.asarray(p2, float) - p1
    length = np.linalg.norm(vec)
    if length < 1e-6:
        return
    axis = vec / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n1 = np.cross(axis, ref)
    n1 /= np.linalg.norm(n1)
    n2 = np.cross(axis, n1)
    th, t = np.meshgrid(np.linspace(0, 2 * np.pi, sides), np.array([0.0, 1.0]), indexing="ij")
    rx = np.cos(th) * n1[0] + np.sin(th) * n2[0]
    ry = np.cos(th) * n1[1] + np.sin(th) * n2[1]
    rz = np.cos(th) * n1[2] + np.sin(th) * n2[2]
    ax.plot_surface(p1[0] + t * vec[0] + radius * rx, p1[1] + t * vec[1] + radius * ry,
                    p1[2] + t * vec[2] + radius * rz, rstride=1, cstride=1,
                    facecolors=_shade(rx, ry, rz, rgb, 24, 0.22), linewidth=0, antialiased=False, shade=False)


def element_rgb(core, sym, light=False):
    z = core.atomic_numbers.get(sym, 0)
    rgb = np.asarray(core.jmol_colors[z], dtype=float)[:3]
    if sym == "H" and light:
        rgb = np.array([0.80, 0.84, 0.90])
    return rgb


def draw_triad(tax, elev, azim, light=False):
    tax.clear()
    tax.patch.set_alpha(0.0)
    tax.set_axis_off()
    for setter in (tax.set_xlim, tax.set_ylim, tax.set_zlim):
        setter(-1.45, 1.45)
    tax.view_init(elev=elev, azim=azim)
    for (dx, dy, dz), col, lbl in [((1.05, 0, 0), "#ef4444", "X"), ((0, 1.05, 0), "#22c55e", "Y"),
                                   ((0, 0, 1.05), "#3b82f6", "Z")]:
        tax.quiver(0, 0, 0, dx, dy, dz, color=col, linewidth=2.0, arrow_length_ratio=0.26)
        tax.text(dx * 1.34, dy * 1.34, dz * 1.34, lbl, color=col, fontsize=8, fontweight="bold",
                 ha="center", va="center")


def draw_structure(ax, atoms, core, light=False, show_cell=True, show_bonds=True, show_labels=False,
                   triad_ax=None):
    elev, azim = getattr(ax, "elev", 24), getattr(ax, "azim", 36)
    ax.clear()
    ax.view_init(elev=elev, azim=azim)
    bg = "#ffffff" if light else P["input"]
    fg = "#0f172a" if light else P["text"]
    cell_col = "#334155" if light else "#7f93b5"
    ax.set_facecolor(bg)
    ax.set_axis_off()
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    if atoms is None:
        ax.text2D(0.5, 0.5, "No structure loaded\nFile > Open Structure (Ctrl+O)", transform=ax.transAxes,
                  ha="center", va="center", color=P["muted"], fontsize=10)
        if triad_ax is not None:
            draw_triad(triad_ax, elev, azim, light)
        return

    pos = atoms.get_positions()
    syms = atoms.get_chemical_symbols()
    zs = atoms.get_atomic_numbers()
    cell = np.asarray(atoms.cell.array)
    n = len(atoms)
    detail = "high" if n <= 40 else ("medium" if n <= 150 else "low")
    rgbs = [element_rgb(core, s, light) for s in syms]
    radii = [float(np.clip(core.covalent_radii[z] * 0.35, 0.16, 0.55)) for z in zs]

    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float) @ cell
    if show_cell:
        edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
        ax.add_collection3d(Line3DCollection([[corners[a], corners[b]] for a, b in edges],
                                             colors=cell_col, linewidths=1.0, alpha=0.8))
        for vec, col, lbl in [(cell[0], "#ef4444", "a"), (cell[1], "#16a34a", "b"), (cell[2], "#2563eb", "c")]:
            ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=col, linewidth=1.8)
            tip = vec * 1.06
            ax.text(tip[0], tip[1], tip[2], lbl, color=col, fontsize=9, fontweight="bold")

    if show_bonds and n > 1:
        cut = [float(core.covalent_radii[z]) * 1.18 for z in zs]
        i_idx, j_idx, dvec = core.neighbor_list("ijD", atoms, cut)
        if detail == "low":
            segs = [[pos[i], pos[i] + 0.5 * d] for i, d in zip(i_idx, dvec)]
            cols = [tuple(rgbs[i]) + (1.0,) for i in i_idx]
            if segs:
                ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=1.6))
        else:
            sides = 12 if detail == "high" else 8
            for i, d in zip(i_idx, dvec):
                _add_cylinder(ax, pos[i], pos[i] + 0.5 * d, 0.075, rgbs[i], sides)

    if detail == "low":
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=[(r * 38) ** 2 / 4 for r in radii],
                   c=[tuple(c) for c in rgbs], edgecolors="none", depthshade=True)
    else:
        res = (24, 16) if detail == "high" else (12, 8)
        for p, rgb, r in zip(pos, rgbs, radii):
            _add_sphere(ax, p, r, rgb, res)

    if show_labels and n <= 150:
        for idx, (p, s, r) in enumerate(zip(pos, syms, radii), 1):
            ax.text(p[0], p[1], p[2] + r + 0.1, f"{s}{idx}", color=fg, fontsize=7.5, ha="center")

    for el in sorted(set(syms)):
        ax.scatter([], [], [], s=90, color=element_rgb(core, el, light), edgecolors="none", label=el)
    leg = ax.legend(loc="upper right", frameon=True, fontsize=8, markerscale=0.9,
                    facecolor="#f8fafc" if light else P["card"], edgecolor="#cbd5e1" if light else P["border"])
    for txt in leg.get_texts():
        txt.set_color(fg)

    pts = np.vstack([pos, corners]) if show_cell else pos
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ctr = 0.5 * (lo + hi)
    half = max(float(np.max(hi - lo)) * 0.55, 1.5)
    ax.set_xlim(ctr[0] - half, ctr[0] + half)
    ax.set_ylim(ctr[1] - half, ctr[1] + half)
    ax.set_zlim(ctr[2] - half, ctr[2] + half)
    if triad_ax is not None:
        draw_triad(triad_ax, elev, azim, light)


# -----------------------------------------------------------------------------
# Small widgets
# -----------------------------------------------------------------------------
class Tooltip:
    def __init__(self, widget, text, delay=450):
        self.widget, self.text, self.delay = widget, text, delay
        self.tip = None
        self._after = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._after = self.widget.after(self.delay, self._show)

    def _show(self):
        if self.tip is not None:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", bg="#1e2a47", fg=P["text"], padx=10, pady=6,
                 font=(UI_FONT, 9), wraplength=340, highlightbackground=P["border_hi"],
                 highlightthickness=1).pack()

    def _hide(self, _e=None):
        if self._after:
            try:
                self.widget.after_cancel(self._after)
            except Exception:
                pass
            self._after = None
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


class MetricTile(tk.Frame):
    def __init__(self, parent, title, icon):
        super().__init__(parent, bg=P["card"], highlightbackground=P["border"], highlightthickness=1)
        self.stripe = tk.Frame(self, bg=P["muted"], height=3)
        self.stripe.pack(fill="x", side="top")
        body = tk.Frame(self, bg=P["card"], padx=14, pady=10)
        body.pack(fill="both", expand=True)
        top = tk.Frame(body, bg=P["card"])
        top.pack(fill="x")
        tk.Label(top, text=f"{icon}  {title.upper()}", bg=P["card"], fg=P["text2"],
                 font=(UI_FONT_SB, 9)).pack(side="left")
        self.pill = tk.Label(top, text="N/A", bg=P["na_bg"], fg=P["muted"], font=(UI_FONT_SB, 8), padx=8, pady=1)
        self.pill.pack(side="right")
        self.value = tk.Label(body, text="-", bg=P["card"], fg=P["text"], font=(UI_FONT_SB, 18), anchor="w")
        self.value.pack(fill="x", pady=(6, 0))
        self.sub = tk.Label(body, text="Awaiting run", bg=P["card"], fg=P["muted"], font=(UI_FONT, 9),
                            anchor="w", justify="left", wraplength=230)
        self.sub.pack(fill="x")

    def set(self, state, value, sub, pill=None):
        fg, bg = STATE_COLORS.get(state, STATE_COLORS["na"])
        self.stripe.configure(bg=fg)
        self.pill.configure(text=pill or {"pass": "PASS", "warn": "CHECK", "fail": "FAIL",
                                          "na": "N/A", "info": "INFO", "run": "RUNNING"}[state], bg=bg, fg=fg)
        self.value.configure(text=value, fg=fg if state in ("pass", "warn", "fail") else P["text"])
        self.sub.configure(text=sub)


class Splash:
    def __init__(self, root):
        self.top = tk.Toplevel(root)
        self.top.overrideredirect(True)
        self.top.configure(bg=P["border_hi"])
        w, h = 540, 300
        sw, sh = self.top.winfo_screenwidth(), self.top.winfo_screenheight()
        self.top.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 3}")
        inner = tk.Frame(self.top, bg=P["panel"])
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        cv = tk.Canvas(inner, width=96, height=96, bg=P["panel"], highlightthickness=0)
        cv.pack(pady=(34, 8))
        draw_logo(cv, 48, 48, 44)
        tk.Label(inner, text=APP_TITLE, bg=P["panel"], fg=P["text"], font=(UI_FONT_SB, 18)).pack()
        tk.Label(inner, text=f"v{APP_VERSION}  •  {APP_TAGLINE}", bg=P["panel"], fg=P["muted"],
                 font=(UI_FONT, 9)).pack(pady=(2, 16))
        self.status = tk.Label(inner, text="Starting...", bg=P["panel"], fg=P["info"], font=(UI_FONT, 9))
        self.status.pack()
        self.top.update()

    def set(self, text):
        self.status.configure(text=text)
        self.top.update()

    def close(self):
        self.top.destroy()


# =============================================================================
# Main application
# =============================================================================
class StudioApp:
    def __init__(self, root, core):
        self.root = root
        self.core = core
        self.settings = Settings()
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
        self.device = "cpu"
        self.device_ready = False
        self.msgq = queue.Queue()
        self.cancel_event = threading.Event()
        self.busy = False
        self.job_kind = None
        self.job_start = None
        self._last_progress_post = 0.0

        self.atoms = None
        self.source_path = None
        self.overview = None
        self.result = None
        self._settings_win = None
        self._chk_imgs = {}
        self._icon_img = None

        s = self.settings
        self.model_labels = {spec.label: key for key, spec in core.MODEL_CATALOG.items()}
        default_model = s.get("model") if s.get("model") in core.MODEL_CATALOG else core.DEFAULT_MODEL
        self.var_model = tk.StringVar(value=core.MODEL_CATALOG[default_model].label)
        self.var_keep_sym = tk.BooleanVar(value=bool(s.get("keep_symmetry")))
        self.var_aimd = tk.BooleanVar(value=bool(s.get("do_aimd")))
        self.var_elastic = tk.BooleanVar(value=bool(s.get("do_elastic")))
        self.var_hull = tk.BooleanVar(value=bool(s.get("do_hull")))
        self.var_temp = tk.StringVar(value=str(s.get("aimd_temp_k")))
        self.var_steps = tk.StringVar(value=str(s.get("aimd_steps")))
        self.var_fmax = tk.StringVar(value=str(s.get("fmax")))
        self.var_plot_fmt = tk.StringVar(value=s.get("plot_format"))
        self.var_plot_dpi = tk.StringVar(value=str(s.get("plot_dpi")))
        self.var_snap_fmt = tk.StringVar(value=s.get("snap_format"))
        self.var_snap_dpi = tk.StringVar(value=str(s.get("snap_dpi")))
        self.var_flow_fmt = tk.StringVar(value=s.get("flow_format"))
        self.var_flow_dpi = tk.StringVar(value=str(s.get("flow_dpi")))
        self.var_view = tk.StringVar(value="relaxed")
        self.var_cell = tk.BooleanVar(value=True)
        self.var_bonds = tk.BooleanVar(value=True)
        self.var_labels = tk.BooleanVar(value=False)
        self.var_repeat = tk.StringVar(value="1x1x1")
        self.var_status = tk.StringVar(value="Ready - open a crystal structure to begin (Ctrl+O)")
        self.var_stage = tk.StringVar(value="")
        self.var_pct = tk.StringVar(value="")
        self.var_elapsed = tk.StringVar(value="")

        self._setup_window()
        self._init_styles()
        self._build_menu()
        self._build_header()
        self._build_statusbar()
        self._build_body()
        self._bind_keys()
        self._set_running_ui(False)
        self._reset_dashboard()
        self.render_structure()
        self.draw_plots(None)
        self._refresh_badges()
        self.root.report_callback_exception = self._tk_exception
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(60, self._poll_queue)
        threading.Thread(target=self._detect_device_worker, daemon=True).start()
        self.log("info", f"{APP_TITLE} v{APP_VERSION} started. Settings: {self.settings.path}")
        if not self.settings.get_api_key()[0] and not self.settings.get("first_run_prompt_done"):
            self.root.after(900, lambda: self.open_settings(first_run=True))

    # ------------------------------------------------------------------ window
    def _px(self, v):
        return int(round(v * self.scale))

    def _setup_window(self):
        r = self.root
        r.title(f"{APP_TITLE} {APP_VERSION}")
        r.configure(bg=P["bg"])
        r.minsize(self._px(1120), self._px(720))
        geo = self.settings.get("window_geometry")
        if geo:
            try:
                r.geometry(geo)
            except tk.TclError:
                geo = ""
        if not geo:
            sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
            w, h = int(sw * 0.88), int(sh * 0.86)
            r.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}")
        try:
            png = resource_path("assets", "app.png")
            if os.path.exists(png):
                self._icon_img = tk.PhotoImage(file=png)
                r.iconphoto(True, self._icon_img)
            ico = resource_path("assets", "app.ico")
            if os.name == "nt" and os.path.exists(ico):
                r.iconbitmap(default=ico)
        except Exception:
            pass

    def _make_check_images(self):
        sz = self._px(16)
        off = tk.PhotoImage(width=sz, height=sz)
        off.put(P["input"], to=(0, 0, sz, sz))
        on = tk.PhotoImage(width=sz, height=sz)
        on.put(P["primary"], to=(0, 0, sz, sz))
        for img, edge in ((off, "#5b6b88"), (on, "#93c5fd")):
            img.put(edge, to=(0, 0, sz, 1))
            img.put(edge, to=(0, sz - 1, sz, sz))
            img.put(edge, to=(0, 0, 1, sz))
            img.put(edge, to=(sz - 1, 0, sz, sz))
        # tick mark
        k = sz / 16.0
        pts = [(3, 8), (4, 9), (5, 10), (6, 11), (7, 10), (8, 9), (9, 8), (10, 7), (11, 6), (12, 5)]
        for x, y in pts:
            for dy in (0, 1):
                xx, yy = int(x * k), int((y + dy) * k)
                on.put("#ffffff", to=(xx, yy, xx + max(1, int(k)), yy + max(1, int(k))))
        self._chk_imgs = {"off": off, "on": on}

    def _init_styles(self):
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        default = tkfont.nametofont("TkDefaultFont")
        default.configure(family=UI_FONT, size=10)
        tkfont.nametofont("TkTextFont").configure(family=UI_FONT, size=10)
        self.root.option_add("*TCombobox*Listbox.background", P["input"])
        self.root.option_add("*TCombobox*Listbox.foreground", P["text"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", P["primary"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", "{%s} 10" % UI_FONT)

        st.configure(".", background=P["bg"], foreground=P["text"], bordercolor=P["border"],
                     lightcolor=P["card"], darkcolor=P["card"], troughcolor=P["input"], focuscolor=P["primary"])
        st.configure("TFrame", background=P["bg"])
        st.configure("Card.TFrame", background=P["card"])

        def button(name, bg, hi, fg="#ffffff", bold=True, pad=(14, 8)):
            st.configure(name, background=bg, foreground=fg, bordercolor=bg, lightcolor=bg, darkcolor=bg,
                         focuscolor=bg, font=(UI_FONT_SB if bold else UI_FONT, 10), padding=pad, relief="flat")
            st.map(name, background=[("disabled", "#1b2540"), ("pressed", bg), ("active", hi)],
                   foreground=[("disabled", "#56647f")],
                   bordercolor=[("disabled", "#1b2540"), ("active", hi)],
                   lightcolor=[("disabled", "#1b2540"), ("active", hi)],
                   darkcolor=[("disabled", "#1b2540"), ("active", hi)])

        button("Accent.TButton", P["primary"], P["primary_hi"], pad=(16, 10))
        button("Violet.TButton", P["violet"], P["violet_hi"])
        button("Teal.TButton", "#0f9488", P["teal_hi"])
        button("Danger.TButton", P["rose"], P["rose_hi"])
        button("Ghost.TButton", P["card2"], P["border_hi"], fg=P["text"], bold=False, pad=(10, 6))
        button("Small.TButton", P["card2"], P["border_hi"], fg=P["text"], bold=False, pad=(8, 4))

        self._make_check_images()
        try:
            st.element_create("Studio.indicator", "image", self._chk_imgs["off"],
                              ("selected", self._chk_imgs["on"]), sticky="")
            st.layout("Studio.TCheckbutton", [("Checkbutton.padding", {"sticky": "nswe", "children": [
                ("Studio.indicator", {"side": "left", "sticky": ""}),
                ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
                    ("Checkbutton.label", {"sticky": "nswe"})]})]})])
        except tk.TclError:
            pass
        st.configure("Studio.TCheckbutton", background=P["card"], foreground=P["text"], font=(UI_FONT, 10),
                     padding=(0, 3), indicatormargin=(0, 0, 8, 0))
        st.map("Studio.TCheckbutton", background=[("active", P["card"])], foreground=[("disabled", P["muted"])])
        st.configure("Studio.TRadiobutton", background=P["card"], foreground=P["text"], font=(UI_FONT, 10),
                     indicatorbackground=P["input"], indicatorforeground=P["primary"])
        st.map("Studio.TRadiobutton", background=[("active", P["card"])],
               indicatorbackground=[("selected", P["primary"])])

        st.configure("TCombobox", fieldbackground=P["input"], background=P["card2"], foreground=P["text"],
                     arrowcolor=P["primary_hi"], bordercolor=P["border"], lightcolor=P["input"],
                     darkcolor=P["input"], padding=(6, 4), insertcolor=P["text"])
        st.map("TCombobox", fieldbackground=[("readonly", P["input"]), ("disabled", P["panel"])],
               foreground=[("readonly", P["text"]), ("disabled", P["muted"])],
               selectbackground=[("readonly", P["input"])], selectforeground=[("readonly", P["text"])],
               bordercolor=[("focus", P["primary"])])

        st.configure("Studio.Horizontal.TProgressbar", troughcolor=P["input"], background=P["primary"],
                     bordercolor=P["input"], lightcolor=P["primary_hi"], darkcolor=P["primary"],
                     thickness=self._px(8))
        st.configure("Studio.TNotebook", background=P["bg"], borderwidth=0, tabmargins=(0, 4, 0, 0))
        st.configure("Studio.TNotebook.Tab", background=P["panel"], foreground=P["text2"],
                     padding=(self._px(18), self._px(9)), font=(UI_FONT_SB, 10), borderwidth=0,
                     lightcolor=P["panel"], bordercolor=P["bg"])
        st.map("Studio.TNotebook.Tab", background=[("selected", P["card"]), ("active", P["card2"])],
               foreground=[("selected", "#ffffff"), ("active", P["text"])],
               lightcolor=[("selected", P["primary"])])
        st.configure("Vertical.TScrollbar", background=P["card2"], troughcolor=P["panel"], bordercolor=P["panel"],
                     arrowcolor=P["text2"], lightcolor=P["card2"], darkcolor=P["card2"])
        st.configure("TPanedwindow", background=P["bg"])
        st.configure("TSeparator", background=P["border"])

    # ------------------------------------------------------------------ menu & header
    def _build_menu(self):
        m = tk.Menu(self.root)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Open Structure...", accelerator="Ctrl+O", command=self.open_structure)
        f.add_command(label="Save Relaxed Structure...", accelerator="Ctrl+S", command=self.save_structure)
        f.add_separator()
        f.add_command(label="Export Report (JSON / TXT / Markdown)...", command=self.export_report)
        f.add_command(label="Export CASTEP .cell + .param...", command=self.export_castep_files)
        f.add_command(label="Export Workflow Flowchart...", command=self.export_flowchart)
        f.add_separator()
        f.add_command(label="Exit", command=self.on_close)
        m.add_cascade(label="File", menu=f)
        r = tk.Menu(m, tearoff=0)
        r.add_command(label="Run Screening", accelerator="F5", command=self.start_screening)
        r.add_command(label="Auto-Stabilize", accelerator="F6", command=self.start_stabilization)
        r.add_command(label="Stop", accelerator="Esc", command=self.stop_job)
        m.add_cascade(label="Run", menu=r)
        t = tk.Menu(m, tearoff=0)
        t.add_command(label="Settings & API Key...", accelerator="Ctrl+,", command=self.open_settings)
        t.add_command(label="Open Data / Logs Folder", command=lambda: self._open_path(app_data_dir()))
        m.add_cascade(label="Tools", menu=t)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="Quick Guide", accelerator="F1", command=self.show_guide)
        h.add_command(label=f"About {APP_TITLE}", command=self.show_about)
        m.add_cascade(label="Help", menu=h)
        self.root.config(menu=m)

    def _build_header(self):
        hdr = tk.Frame(self.root, bg=P["panel"], highlightbackground=P["border"], highlightthickness=0)
        hdr.pack(fill="x", side="top")
        inner = tk.Frame(hdr, bg=P["panel"], padx=self._px(18), pady=self._px(10))
        inner.pack(fill="x")
        logo = tk.Canvas(inner, width=self._px(44), height=self._px(44), bg=P["panel"], highlightthickness=0)
        logo.pack(side="left")
        draw_logo(logo, self._px(22), self._px(22), self._px(20))
        titles = tk.Frame(inner, bg=P["panel"])
        titles.pack(side="left", padx=(self._px(12), 0))
        row = tk.Frame(titles, bg=P["panel"])
        row.pack(anchor="w")
        tk.Label(row, text=APP_TITLE, bg=P["panel"], fg=P["text"], font=(UI_FONT_SB, 16)).pack(side="left")
        tk.Label(row, text=f" v{APP_VERSION} ", bg=P["violet"], fg="#ffffff", font=(UI_FONT_SB, 8)).pack(
            side="left", padx=(10, 0), pady=(4, 0))
        tk.Label(titles, text=APP_TAGLINE + "  •  MACE / CHGNet • phonopy • ASE • Materials Project",
                 bg=P["panel"], fg=P["muted"], font=(UI_FONT, 9)).pack(anchor="w")

        badges = tk.Frame(inner, bg=P["panel"])
        badges.pack(side="right")
        self.badge_device = self._badge(badges, "Detecting device...", "info")
        self.badge_model = self._badge(badges, "Model", "info")
        self.badge_key = self._badge(badges, "MP key", "na", command=self.open_settings)
        tk.Frame(self.root, bg=P["border"], height=1).pack(fill="x", side="top")

    def _badge(self, parent, text, state, command=None):
        fg, bg = STATE_COLORS[state]
        lbl = tk.Label(parent, text=text, bg=bg, fg=fg, font=(UI_FONT_SB, 9), padx=12, pady=5,
                       cursor="hand2" if command else "")
        lbl.pack(side="left", padx=(8, 0))
        if command:
            lbl.bind("<Button-1>", lambda _e: command())
        return lbl

    def _set_badge(self, lbl, text, state):
        fg, bg = STATE_COLORS[state]
        lbl.configure(text=text, fg=fg, bg=bg)

    def _refresh_badges(self):
        if self.device_ready:
            self._set_badge(self.badge_device, "●  " + ("CUDA GPU" if self.device == "cuda" else "CPU"),
                            "pass" if self.device == "cuda" else "info")
        key, source = self.settings.get_api_key()
        if key:
            self._set_badge(self.badge_key, "✓  MP key " + ("saved" if source == "saved" else "(env)"), "pass")
        else:
            self._set_badge(self.badge_key, "⚠  Add MP API key", "warn")
        self._set_badge(self.badge_model, self._model_key(), "info")

    # ------------------------------------------------------------------ body
    def _build_body(self):
        body = tk.Frame(self.root, bg=P["bg"])
        body.pack(fill="both", expand=True, padx=self._px(12), pady=self._px(10))
        self._build_sidebar(body)
        right = tk.Frame(body, bg=P["bg"])
        right.pack(side="left", fill="both", expand=True, padx=(self._px(12), 0))
        self.nb = ttk.Notebook(right, style="Studio.TNotebook")
        self.nb.pack(fill="both", expand=True)
        self.tab_dash = tk.Frame(self.nb, bg=P["bg"])
        self.tab_plots = tk.Frame(self.nb, bg=P["card"])
        self.tab_view = tk.Frame(self.nb, bg=P["card"])
        self.tab_castep = tk.Frame(self.nb, bg=P["card"])
        self.tab_log = tk.Frame(self.nb, bg=P["card"])
        self.nb.add(self.tab_dash, text="  Dashboard  ")
        self.nb.add(self.tab_view, text="  3D Structure  ")
        self.nb.add(self.tab_plots, text="  Plots  ")
        self.nb.add(self.tab_castep, text="  CASTEP Advisor  ")
        self.nb.add(self.tab_log, text="  Activity Log  ")
        self._build_dashboard(self.tab_dash)
        self._build_viewer(self.tab_view)
        self._build_plots(self.tab_plots)
        self._build_castep(self.tab_castep)
        self._build_log(self.tab_log)

    def _card(self, parent, title, accent=None, subtitle=None):
        outer = tk.Frame(parent, bg=P["card"], highlightbackground=P["border"], highlightthickness=1)
        head = tk.Frame(outer, bg=P["card"])
        head.pack(fill="x", padx=self._px(14), pady=(self._px(12), 0))
        tk.Frame(head, bg=accent or P["primary"], width=self._px(4), height=self._px(16)).pack(side="left")
        tk.Label(head, text=title.upper(), bg=P["card"], fg=P["text"], font=(UI_FONT_SB, 10)).pack(
            side="left", padx=(self._px(8), 0))
        if subtitle:
            tk.Label(head, text=subtitle, bg=P["card"], fg=P["muted"], font=(UI_FONT, 9)).pack(side="right")
        body = tk.Frame(outer, bg=P["card"])
        body.pack(fill="both", expand=True, padx=self._px(14), pady=(self._px(8), self._px(14)))
        return outer, body

    def _entry(self, parent, var, width=8, show=None):
        e = tk.Entry(parent, textvariable=var, width=width, bg=P["input"], fg=P["text"], insertbackground=P["text"],
                     relief="flat", highlightthickness=1, highlightbackground=P["border"],
                     highlightcolor=P["primary"], font=(MONO_FONT, 10), justify="center", show=show or "")
        return e

    def _build_sidebar(self, parent):
        wrap = tk.Frame(parent, bg=P["bg"], width=self._px(372))
        wrap.pack(side="left", fill="y")
        wrap.pack_propagate(False)
        canvas = tk.Canvas(wrap, bg=P["bg"], highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=P["bg"])
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)

        def on_inner(_e):
            canvas.configure(scrollregion=canvas.bbox("all"))
            need = inner.winfo_reqheight() > canvas.winfo_height()
            if need and not sb.winfo_ismapped():
                sb.pack(side="right", fill="y")
            elif not need and sb.winfo_ismapped():
                sb.pack_forget()

        inner.bind("<Configure>", on_inner)
        canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(win, width=e.width), on_inner(None)))

        def wheel(e):
            if inner.winfo_reqheight() > canvas.winfo_height():
                canvas.yview_scroll(int(-e.delta / 120), "units")

        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", wheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))
        gap = self._px(10)

        # -- Structure card
        c, b = self._card(inner, "1  Structure", P["teal"])
        c.pack(fill="x", pady=(0, gap))
        ttk.Button(b, text="\U0001F4C2  Open Structure  (CIF / POSCAR)", style="Teal.TButton",
                   command=self.open_structure).pack(fill="x")
        self.lbl_file = tk.Label(b, text="No file loaded", bg=P["card"], fg=P["muted"], font=(UI_FONT, 9),
                                 anchor="w", wraplength=self._px(320), justify="left")
        self.lbl_file.pack(fill="x", pady=(8, 4))
        grid = tk.Frame(b, bg=P["card"])
        grid.pack(fill="x")
        self.info_vals = {}
        for r, key in enumerate(["Formula", "Atoms", "Space group", "Lattice", "Volume", "H capacity"]):
            tk.Label(grid, text=key, bg=P["card"], fg=P["muted"], font=(UI_FONT, 9), anchor="w").grid(
                row=r, column=0, sticky="w", pady=1)
            val = tk.Label(grid, text="-", bg=P["card"], fg=P["text"], font=(UI_FONT_SB, 9), anchor="w",
                           justify="left", wraplength=self._px(230))
            val.grid(row=r, column=1, sticky="w", padx=(10, 0), pady=1)
            self.info_vals[key] = val
        grid.columnconfigure(1, weight=1)

        # -- Model card
        c, b = self._card(inner, "2  ML Potential", P["violet"])
        c.pack(fill="x", pady=(0, gap))
        self.cb_model = ttk.Combobox(b, textvariable=self.var_model, state="readonly",
                                     values=list(self.model_labels.keys()), font=(UI_FONT, 10))
        self.cb_model.pack(fill="x")
        self.cb_model.bind("<<ComboboxSelected>>", lambda _e: self._on_model_change())
        self.lbl_model_desc = tk.Label(b, text="", bg=P["card"], fg=P["text2"], font=(UI_FONT, 9), anchor="w",
                                       justify="left", wraplength=self._px(330))
        self.lbl_model_desc.pack(fill="x", pady=(8, 0))
        self.lbl_reco = tk.Label(b, text="", bg=P["card"], fg=P["info"], font=(UI_FONT_SB, 9), anchor="w",
                                 justify="left", wraplength=self._px(330))
        self.lbl_reco.pack(fill="x", pady=(6, 0))
        self._on_model_change(save=False)

        # -- Workflow card
        c, b = self._card(inner, "3  Screening Workflow", P["primary"])
        c.pack(fill="x", pady=(0, gap))
        checks = [
            (self.var_keep_sym, "Preserve symmetry during relaxation",
             "Uses ASE FixSymmetry so the input space group is kept; phonons then reveal whether that "
             "symmetry is truly stable. Auto-Stabilize always relaxes without this constraint."),
            (self.var_aimd, "ML-MD thermal stability screen",
             "Langevin NVT molecular dynamics with the ML potential on a supercell of at least 8 A."),
            (self.var_elastic, "Elastic tensor & Born criteria",
             "Full 6x6 elastic tensor from +-0.5% strains; Born stability = positive-definite C_ij."),
            (self.var_hull, "E_hull vs Materials Project",
             "Energy above the MP GGA/GGA+U convex hull (needs your MP API key, saved once in Settings)."),
        ]
        self.workflow_widgets = []
        for var, text, tip in checks:
            cb = ttk.Checkbutton(b, text=text, variable=var, style="Studio.TCheckbutton")
            cb.pack(fill="x", anchor="w")
            Tooltip(cb, tip)
            self.workflow_widgets.append(cb)
        params = tk.Frame(b, bg=P["card"])
        params.pack(fill="x", pady=(10, 0))
        for col, (lbl, var, unit, tip) in enumerate([
            ("MD temp", self.var_temp, "K", "ML-MD temperature (1-3000 K)."),
            ("MD steps", self.var_steps, "", "Number of MD steps (100-20000). Time step: 0.5 fs with H, else 1 fs."),
            ("Force tol", self.var_fmax, "eV/A", "Relaxation force convergence (0.001-0.2 eV/A). 0.01 is "
                                                 "publication-grade for ML pre-screening."),
        ]):
            cell = tk.Frame(params, bg=P["card"])
            cell.grid(row=0, column=col, sticky="we", padx=(0 if col == 0 else 8, 0))
            tk.Label(cell, text=lbl + (f" ({unit})" if unit else ""), bg=P["card"], fg=P["muted"],
                     font=(UI_FONT, 8)).pack(anchor="w")
            ent = self._entry(cell, var, width=7)
            ent.pack(fill="x", ipady=3)
            Tooltip(ent, tip)
            self.workflow_widgets.append(ent)
            params.columnconfigure(col, weight=1)

        # -- Actions card
        c, b = self._card(inner, "4  Run", P["rose"])
        c.pack(fill="x", pady=(0, gap))
        self.btn_run = ttk.Button(b, text="▶  Run Screening   (F5)", style="Accent.TButton",
                                  command=self.start_screening)
        self.btn_run.pack(fill="x")
        row = tk.Frame(b, bg=P["card"])
        row.pack(fill="x", pady=(8, 0))
        self.btn_stab = ttk.Button(row, text="✦  Auto-Stabilize", style="Violet.TButton",
                                   command=self.start_stabilization)
        self.btn_stab.pack(side="left", fill="x", expand=True)
        self.btn_stop = ttk.Button(row, text="■  Stop", style="Danger.TButton", command=self.stop_job)
        self.btn_stop.pack(side="left", padx=(8, 0))
        row2 = tk.Frame(b, bg=P["card"])
        row2.pack(fill="x", pady=(8, 0))
        self.btn_save = ttk.Button(row2, text="Save CIF", style="Ghost.TButton", command=self.save_structure)
        self.btn_save.pack(side="left", fill="x", expand=True)
        self.btn_report = ttk.Button(row2, text="Export Report", style="Ghost.TButton", command=self.export_report)
        self.btn_report.pack(side="left", fill="x", expand=True, padx=(8, 0))
        Tooltip(self.btn_stab, "Follows imaginary phonon modes (both directions, commensurate supercells) and "
                               "MD anneal-quench; the result is only accepted if it is more stable.")

    # ------------------------------------------------------------------ dashboard
    def _build_dashboard(self, parent):
        pad = self._px(14)
        self.banner = tk.Frame(parent, bg=P["card"], highlightbackground=P["border"], highlightthickness=1)
        self.banner.pack(fill="x", pady=(pad, 0))
        self.banner_stripe = tk.Frame(self.banner, bg=P["muted"], width=self._px(6))
        self.banner_stripe.pack(side="left", fill="y")
        bi = tk.Frame(self.banner, bg=P["card"], padx=self._px(18), pady=self._px(14))
        bi.pack(side="left", fill="both", expand=True)
        self.banner_icon = tk.Label(bi, text="○", bg=P["card"], fg=P["muted"], font=(UI_FONT_SB, 26))
        self.banner_icon.pack(side="left", padx=(0, self._px(14)))
        txt = tk.Frame(bi, bg=P["card"])
        txt.pack(side="left", fill="x", expand=True)
        self.banner_title = tk.Label(txt, text="", bg=P["card"], fg=P["text"], font=(UI_FONT_SB, 15), anchor="w")
        self.banner_title.pack(fill="x")
        self.banner_sub = tk.Label(txt, text="", bg=P["card"], fg=P["text2"], font=(UI_FONT, 10), anchor="w",
                                   justify="left", wraplength=self._px(780))
        self.banner_sub.pack(fill="x")
        self.banner_meta = tk.Label(bi, text="", bg=P["card"], fg=P["muted"], font=(UI_FONT, 9), justify="right")
        self.banner_meta.pack(side="right")

        tiles = tk.Frame(parent, bg=P["bg"])
        tiles.pack(fill="x", pady=(self._px(12), 0))
        self.tiles = {}
        for col, (key, title, icon) in enumerate([("dyn", "Dynamic • Phonons", "∿"),
                                                  ("thermal", "Thermal • ML-MD", "♨"),
                                                  ("mech", "Mechanical • Elastic", "⬡"),
                                                  ("thermo", "Thermodynamic • E_hull", "△")]):
            t = MetricTile(tiles, title, icon)
            t.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else self._px(10), 0))
            tiles.columnconfigure(col, weight=1, uniform="tiles")
            self.tiles[key] = t

        c, b = self._card(parent, "Detailed Report", P["primary"])
        c.pack(fill="both", expand=True, pady=(self._px(12), 0))
        bar = tk.Frame(b, bg=P["card"])
        bar.pack(fill="x", pady=(0, 6))
        self.btn_copy = ttk.Button(bar, text="Copy Report", style="Small.TButton", command=self.copy_report)
        self.btn_copy.pack(side="left")
        self.btn_methods = ttk.Button(bar, text="Copy Methods Paragraph", style="Small.TButton",
                                      command=self.copy_methods)
        self.btn_methods.pack(side="left", padx=(6, 0))
        self.btn_export2 = ttk.Button(bar, text="Export...", style="Small.TButton", command=self.export_report)
        self.btn_export2.pack(side="left", padx=(6, 0))
        frame = tk.Frame(b, bg=P["input"], highlightbackground=P["border"], highlightthickness=1)
        frame.pack(fill="both", expand=True)
        self.txt_report = tk.Text(frame, bg=P["input"], fg=P["text"], font=(MONO_FONT, 10), relief="flat",
                                  wrap="word", padx=12, pady=10, insertbackground=P["text"], height=10,
                                  state="disabled", spacing1=1, spacing3=1)
        ysb = ttk.Scrollbar(frame, orient="vertical", command=self.txt_report.yview)
        self.txt_report.configure(yscrollcommand=ysb.set)
        ysb.pack(side="right", fill="y")
        self.txt_report.pack(side="left", fill="both", expand=True)
        for tag, color in [("pass", P["pass"]), ("warn", P["warn"]), ("fail", P["fail"]), ("info", P["info"]),
                           ("normal", P["text"]), ("dim", P["muted"])]:
            self.txt_report.tag_configure(tag, foreground=color)
        self.txt_report.tag_configure("head", foreground=P["primary_hi"], font=(UI_FONT_SB, 10), spacing1=6)

    def _set_banner(self, state, title, sub, meta=""):
        fg, bg = STATE_COLORS.get(state, STATE_COLORS["na"])
        icon = {"pass": "✔", "warn": "⚠", "fail": "✖", "run": "⟳", "info": "ℹ",
                "na": "○"}.get(state, "○")
        self.banner_stripe.configure(bg=fg)
        self.banner_icon.configure(text=icon, fg=fg)
        self.banner_title.configure(text=title, fg=fg if state in ("pass", "warn", "fail") else P["text"])
        self.banner_sub.configure(text=sub)
        self.banner_meta.configure(text=meta)

    def _reset_dashboard(self):
        if self.atoms is None:
            self._set_banner("na", "No structure loaded",
                             "Open a CIF or POSCAR file, choose an ML potential and press Run Screening (F5).")
        else:
            self._set_banner("info", f"{self.overview['formula']} loaded - ready to screen",
                             "Press Run Screening (F5). Typical time: 1-10 min on CPU for <50 atoms.")
        for t in self.tiles.values():
            t.set("na", "-", "Awaiting run")
        self._write_report([("Results will appear here after a screening run.", "dim")])

    def _write_report(self, lines):
        t = self.txt_report
        t.configure(state="normal")
        t.delete("1.0", "end")
        for text, tag in lines:
            t.insert("end", text + "\n", tag)
        t.configure(state="disabled")

    def _update_dashboard(self, res):
        level, head, advice = res.verdict()
        meta = (f"{res.model_label}\n{res.params.device.upper()}  •  {res.elapsed / 60:.1f} min\n"
                f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(res.finished))}")
        self._set_banner(level, f"{res.formula}:  {head}", advice + f"   [{res.method}]", meta)
        p = res.phonon
        self.tiles["dyn"].set("pass" if p.stable else "fail", f"{p.min_freq:+.3f} THz",
                              f"min frequency (q-mesh {'x'.join(map(str, p.mesh))}, "
                              f"{'x'.join(map(str, p.supercell))} cell)")
        if res.aimd is None:
            self.tiles["thermal"].set("na", "off", "ML-MD disabled")
        else:
            m = res.aimd
            st = "pass" if m.stable else ("warn" if m.score >= 45 else "fail")
            extra = " | H mobile" if m.h_mobile else ""
            self.tiles["thermal"].set(st, f"{m.score:.0f} %", f"{m.temperature:.0f} K, {m.sim_ps:.2f} ps, "
                                                             f"max drift {m.max_host_disp:.2f} A{extra}")
        if res.elastic is None:
            self.tiles["mech"].set("na", "off", "Elastic tensor disabled")
        else:
            e = res.elastic
            self.tiles["mech"].set("pass" if e.born_stable else "fail", f"B {e.K_H:.0f} GPa",
                                   f"G {e.G_H:.0f} GPa • B/G {e.pugh:.2f} "
                                   f"({'ductile' if e.pugh > 1.75 else 'brittle'}) • min eig "
                                   f"{np.min(e.eigenvalues):.0f}")
        if res.hull is None:
            self.tiles["thermo"].set("na", "off", "E_hull disabled")
        elif res.hull.error:
            self.tiles["thermo"].set("na", "n/a", res.hull.error[:90])
        else:
            h = res.hull
            st = "pass" if h.e_above_hull <= 0.05 else ("warn" if h.e_above_hull <= 0.10 else "fail")
            self.tiles["thermo"].set(st, f"{1000 * h.e_above_hull:+.0f} meV", f"{h.status}"
                                     + (" • approx." if h.warning else ""))
        self._write_report(res.report_lines())

    # ------------------------------------------------------------------ viewer
    def _build_viewer(self, parent):
        bar = tk.Frame(parent, bg=P["card"], padx=self._px(12), pady=self._px(10))
        bar.pack(fill="x")
        for text, val in (("Relaxed", "relaxed"), ("Input", "input")):
            ttk.Radiobutton(bar, text=text, value=val, variable=self.var_view, style="Studio.TRadiobutton",
                            command=self.render_structure).pack(side="left", padx=(0, 10))
        tk.Frame(bar, bg=P["border"], width=1, height=self._px(22)).pack(side="left", padx=8)
        for text, var in (("Unit cell", self.var_cell), ("Bonds", self.var_bonds), ("Labels", self.var_labels)):
            ttk.Checkbutton(bar, text=text, variable=var, style="Studio.TCheckbutton",
                            command=self.render_structure).pack(side="left", padx=(0, 12))
        tk.Label(bar, text="Repeat", bg=P["card"], fg=P["muted"], font=(UI_FONT, 9)).pack(side="left", padx=(6, 4))
        cb = ttk.Combobox(bar, textvariable=self.var_repeat, values=["1x1x1", "2x1x1", "2x2x1", "2x2x2", "3x3x3"],
                          state="readonly", width=6)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self.render_structure())
        views = tk.Frame(bar, bg=P["card"])
        views.pack(side="right")
        for label, elev, azim in [("3D", 24, 36), ("a", 0, 0), ("b", 0, 90), ("c", 90, -90)]:
            ttk.Button(views, text=label, style="Small.TButton",
                       command=lambda e=elev, a=azim: self.set_camera(e, a)).pack(side="left", padx=2)

        holder = tk.Frame(parent, bg=P["input"], highlightbackground=P["border"], highlightthickness=1)
        holder.pack(fill="both", expand=True, padx=self._px(12))
        self.view_fig = Figure(figsize=(6, 6), dpi=100, facecolor=P["input"])
        self.view_ax = self.view_fig.add_subplot(111, projection="3d")
        self.view_fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.view_triad = self.view_fig.add_axes([0.01, 0.01, 0.17, 0.17], projection="3d")
        self.view_triad.set_navigate(False)
        self.view_canvas = FigureCanvasTkAgg(self.view_fig, master=holder)
        self.view_canvas.get_tk_widget().configure(bg=P["input"], highlightthickness=0)
        self.view_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.view_canvas.mpl_connect("scroll_event", self._on_view_scroll)
        self.view_canvas.mpl_connect("motion_notify_event", self._on_view_motion)

        foot = tk.Frame(parent, bg=P["card"], padx=self._px(12), pady=self._px(10))
        foot.pack(fill="x")
        self.lbl_view_info = tk.Label(foot, text="Left-drag: rotate  •  Scroll: zoom", bg=P["card"],
                                      fg=P["muted"], font=(UI_FONT, 9), anchor="w", justify="left")
        self.lbl_view_info.pack(side="left", fill="x", expand=True)
        self._fmt_dpi_selector(foot, self.var_snap_fmt, self.var_snap_dpi).pack(side="left", padx=(8, 8))
        self.btn_snap = ttk.Button(foot, text="Export Image", style="Teal.TButton", command=self.export_snapshot)
        self.btn_snap.pack(side="left")

    def _view_atoms(self):
        if self.var_view.get() == "relaxed" and self.result is not None:
            atoms = self.result.relax.atoms
        else:
            atoms = self.atoms
        if atoms is None:
            return None
        atoms = atoms.copy()
        atoms.wrap()
        try:
            rep = tuple(int(x) for x in self.var_repeat.get().split("x"))
        except ValueError:
            rep = (1, 1, 1)
        if rep != (1, 1, 1) and len(atoms) * rep[0] * rep[1] * rep[2] <= 800:
            atoms = atoms.repeat(rep)
        return atoms

    def render_structure(self):
        atoms = self._view_atoms()
        try:
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            draw_structure(self.view_ax, atoms, self.core, light=False, show_cell=self.var_cell.get(),
                           show_bonds=self.var_bonds.get(), show_labels=self.var_labels.get(),
                           triad_ax=self.view_triad)
            self.view_canvas.draw_idle()
        finally:
            self.root.configure(cursor="")
        if atoms is not None:
            a, b, c, al, be, ga = atoms.cell.cellpar()
            which = "Relaxed" if (self.var_view.get() == "relaxed" and self.result is not None) else "Input"
            self.lbl_view_info.configure(
                text=f"{which}: {atoms.get_chemical_formula()} ({len(atoms)} atoms)   a={a:.3f} b={b:.3f} c={c:.3f} A   "
                     f"α={al:.1f} β={be:.1f} γ={ga:.1f}°      Left-drag: rotate • Scroll: zoom")

    def _on_view_scroll(self, event):
        scale = 0.88 if event.button == "up" else 1.14
        ax = self.view_ax
        for get, set_ in ((ax.get_xlim3d, ax.set_xlim3d), (ax.get_ylim3d, ax.set_ylim3d),
                          (ax.get_zlim3d, ax.set_zlim3d)):
            lo, hi = get()
            c, h = 0.5 * (lo + hi), 0.5 * (hi - lo) * scale
            set_(c - h, c + h)
        self.view_canvas.draw_idle()

    def _on_view_motion(self, event):
        if event.inaxes == self.view_ax and event.button is not None:
            self.view_triad.view_init(elev=self.view_ax.elev, azim=self.view_ax.azim)

    def set_camera(self, elev, azim):
        self.view_ax.view_init(elev=elev, azim=azim)
        self.view_triad.view_init(elev=elev, azim=azim)
        self.view_canvas.draw_idle()

    # ------------------------------------------------------------------ plots
    def _fmt_dpi_selector(self, parent, fmt_var, dpi_var):
        box = tk.Frame(parent, bg=parent.cget("bg"))
        tk.Label(box, text="Format", bg=box.cget("bg"), fg=P["muted"], font=(UI_FONT, 9)).pack(side="left", padx=(0, 4))
        ttk.Combobox(box, textvariable=fmt_var, values=IMAGE_FORMATS, width=6, state="readonly").pack(side="left")
        tk.Label(box, text="DPI", bg=box.cget("bg"), fg=P["muted"], font=(UI_FONT, 9)).pack(side="left", padx=(10, 4))
        ttk.Combobox(box, textvariable=dpi_var, values=DPI_OPTIONS, width=6, state="readonly").pack(side="left")
        return box

    def _build_plots(self, parent):
        bar = tk.Frame(parent, bg=P["card"], padx=self._px(12), pady=self._px(10))
        bar.pack(fill="x")
        tk.Label(bar, text="Phonon density of states & ML-MD stability trace", bg=P["card"], fg=P["text"],
                 font=(UI_FONT_SB, 10)).pack(side="left")
        self.btn_plots = ttk.Button(bar, text="Export Plots", style="Accent.TButton", command=self.export_plots)
        self.btn_plots.pack(side="right")
        self._fmt_dpi_selector(bar, self.var_plot_fmt, self.var_plot_dpi).pack(side="right", padx=(0, 10))
        holder = tk.Frame(parent, bg="#ffffff", highlightbackground=P["border"], highlightthickness=1)
        holder.pack(fill="both", expand=True, padx=self._px(12), pady=(0, self._px(12)))
        self.plot_fig = Figure(figsize=(10, 4.2), dpi=100, facecolor="white")
        self.plot_canvas = FigureCanvasTkAgg(self.plot_fig, master=holder)
        tb_frame = tk.Frame(holder, bg="#f1f5f9")
        tb_frame.pack(side="bottom", fill="x")
        try:
            tb = NavigationToolbar2Tk(self.plot_canvas, tb_frame, pack_toolbar=False)
            tb.update()
            tb.pack(side="left")
        except TypeError:
            NavigationToolbar2Tk(self.plot_canvas, tb_frame)
        self.plot_canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw_plots(self, res):
        fig = self.plot_fig
        fig.clear()
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        for ax in (ax1, ax2):
            ax.set_facecolor("#fbfcfe")
            ax.grid(True, linestyle=":", linewidth=0.8, color="#cbd5e1", alpha=0.9)
            for sp in ax.spines.values():
                sp.set_color("#94a3b8")
            ax.tick_params(labelsize=9, colors="#334155")
        if res is None:
            for ax, title in ((ax1, "Phonon density of states"), (ax2, "ML-MD thermal stability")):
                ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a")
                ax.text(0.5, 0.5, "Awaiting screening run", ha="center", va="center", transform=ax.transAxes,
                        color="#94a3b8", fontsize=10)
            fig.tight_layout()
            self.plot_canvas.draw_idle()
            return

        p = res.phonon
        f = np.asarray(p.frequency_points, dtype=float)
        d = np.asarray(p.total_dos, dtype=float)
        ax1.plot(f, d, color="#4f46e5", linewidth=1.9, label="Total DOS")
        ax1.fill_between(f, d, where=f >= 0, color="#6366f1", alpha=0.25, interpolate=True)
        if np.any(f < 0):
            ax1.fill_between(f, d, where=f < 0, color="#e11d48", alpha=0.45, interpolate=True,
                             label="Imaginary (plotted < 0)")
        ax1.axvline(0, color="#dc2626", linestyle="--", linewidth=1.2)
        ax1.set_xlabel("Frequency (THz)", fontsize=10, fontweight="bold", color="#1e293b")
        ax1.set_ylabel("DOS (states/THz)", fontsize=10, fontweight="bold", color="#1e293b")
        ax1.set_title(f"Phonon DOS  -  min {p.min_freq:+.3f} THz  ({'stable' if p.stable else 'unstable'})",
                      fontsize=11, fontweight="bold", color="#0f172a")
        ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
        ax1.set_ylim(bottom=0)

        if res.aimd is None:
            ax2.text(0.5, 0.5, "ML-MD screen disabled", ha="center", va="center", transform=ax2.transAxes,
                     color="#94a3b8", fontsize=10)
            ax2.set_title("ML-MD thermal stability", fontsize=11, fontweight="bold", color="#0f172a")
        else:
            m = res.aimd
            t = m.trace["time_ps"]
            ax2.axhspan(0, 0.8, color="#10b981", alpha=0.08)
            ax2.axhline(1.5, color="#f59e0b", linestyle="--", linewidth=1.1, label="1.5 A limit")
            lines = ax2.plot(t, m.trace["host_disp"], color="#059669", linewidth=1.9, label="Framework max drift")
            if m.max_h_disp is not None:
                lines += ax2.plot(t, m.trace["h_disp"], color="#0284c7", linewidth=1.3, linestyle="-",
                                  alpha=0.85, label="H max drift")
            ax2.set_xlabel("Time (ps)", fontsize=10, fontweight="bold", color="#1e293b")
            ax2.set_ylabel("Max displacement (A)", fontsize=10, fontweight="bold", color="#047857")
            ax2b = ax2.twinx()
            e = m.trace["e_pot"]
            lines += ax2b.plot(t, 1000.0 * (e - e[0]), color="#9333ea", linestyle="-.", linewidth=1.3,
                               label="E_pot (meV/atom)")
            ax2b.set_ylabel("ΔE_pot (meV/atom)", fontsize=10, fontweight="bold", color="#7e22ce")
            ax2b.tick_params(labelsize=9, colors="#7e22ce")
            ax2.legend(lines + [ax2.get_lines()[0]], [ln.get_label() for ln in lines] + ["1.5 A limit"],
                       loc="upper left", fontsize=8.5, framealpha=0.95)
            ax2.set_title(f"ML-MD {m.temperature:.0f} K  -  score {m.score:.0f}%", fontsize=11,
                          fontweight="bold", color="#0f172a")
            ax2.set_ylim(bottom=0)
        fig.tight_layout()
        self.plot_canvas.draw_idle()

    # ------------------------------------------------------------------ CASTEP & log tabs
    def _build_castep(self, parent):
        bar = tk.Frame(parent, bg=P["card"], padx=self._px(12), pady=self._px(10))
        bar.pack(fill="x")
        tk.Label(bar, text="Recommended Materials Studio / CASTEP settings for DFT verification", bg=P["card"],
                 fg=P["text"], font=(UI_FONT_SB, 10)).pack(side="left")
        self.btn_castep_files = ttk.Button(bar, text="Export .cell + .param", style="Accent.TButton",
                                           command=self.export_castep_files)
        self.btn_castep_files.pack(side="right")
        self.btn_castep_copy = ttk.Button(bar, text="Copy Settings", style="Ghost.TButton",
                                          command=self.copy_castep)
        self.btn_castep_copy.pack(side="right", padx=(0, 8))
        frame = tk.Frame(parent, bg=P["input"], highlightbackground=P["border"], highlightthickness=1)
        frame.pack(fill="both", expand=True, padx=self._px(12), pady=(0, self._px(12)))
        self.txt_castep = tk.Text(frame, bg=P["input"], fg=P["text"], font=(MONO_FONT, 10), relief="flat",
                                  wrap="word", padx=14, pady=12, state="disabled")
        ysb = ttk.Scrollbar(frame, orient="vertical", command=self.txt_castep.yview)
        self.txt_castep.configure(yscrollcommand=ysb.set)
        ysb.pack(side="right", fill="y")
        self.txt_castep.pack(side="left", fill="both", expand=True)
        self.txt_castep.tag_configure("key", foreground=P["primary_hi"], font=(UI_FONT_SB, 10))
        self.txt_castep.tag_configure("val", foreground=P["text"], lmargin1=24, lmargin2=24, spacing3=8)
        self.txt_castep.tag_configure("head", foreground=P["teal_hi"], font=(UI_FONT_SB, 11), spacing1=10, spacing3=4)
        self.txt_castep.tag_configure("code", foreground="#c7d2fe", font=(MONO_FONT, 9))
        self.txt_castep.tag_configure("dim", foreground=P["muted"])
        self._set_castep(None)

    def _set_castep(self, res):
        t = self.txt_castep
        t.configure(state="normal")
        t.delete("1.0", "end")
        if res is None:
            t.insert("end", "Run a screening to get structure-specific CASTEP recommendations and ready-to-run "
                            ".cell / .param files.", "dim")
        else:
            t.insert("end", f"{res.formula} - {res.castep.summary}\n", "head")
            for key, val in res.castep.table:
                t.insert("end", key + "\n", "key")
                t.insert("end", val + "\n", "val")
            t.insert("end", "Preview: seedname.param\n", "head")
            t.insert("end", res.castep.param_text + "\n", "code")
            t.insert("end", "Preview: seedname.cell\n", "head")
            t.insert("end", res.castep.cell_text + "\n", "code")
        t.configure(state="disabled")

    def _build_log(self, parent):
        bar = tk.Frame(parent, bg=P["card"], padx=self._px(12), pady=self._px(10))
        bar.pack(fill="x")
        tk.Label(bar, text="Activity log", bg=P["card"], fg=P["text"], font=(UI_FONT_SB, 10)).pack(side="left")
        ttk.Button(bar, text="Open Logs Folder", style="Ghost.TButton",
                   command=lambda: self._open_path(logs_dir())).pack(side="right")
        ttk.Button(bar, text="Save Log...", style="Ghost.TButton", command=self.save_log).pack(side="right", padx=(0, 8))
        ttk.Button(bar, text="Clear", style="Ghost.TButton", command=self.clear_log).pack(side="right", padx=(0, 8))
        frame = tk.Frame(parent, bg=P["input"], highlightbackground=P["border"], highlightthickness=1)
        frame.pack(fill="both", expand=True, padx=self._px(12), pady=(0, self._px(12)))
        self.txt_log = tk.Text(frame, bg=P["input"], fg=P["text"], font=(MONO_FONT, 9), relief="flat",
                               wrap="word", padx=12, pady=10, state="disabled")
        ysb = ttk.Scrollbar(frame, orient="vertical", command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=ysb.set)
        ysb.pack(side="right", fill="y")
        self.txt_log.pack(side="left", fill="both", expand=True)
        for tag, col in [("info", P["text2"]), ("pass", P["pass"]), ("warn", P["warn"]), ("fail", P["fail"]),
                         ("error", P["fail"]), ("ts", P["muted"])]:
            self.txt_log.tag_configure(tag, foreground=col)

    def log(self, level, msg):
        level = level if level in ("info", "pass", "warn", "fail", "error") else "info"
        ts = time.strftime("%H:%M:%S")
        t = self.txt_log
        t.configure(state="normal")
        t.insert("end", f"[{ts}] ", "ts")
        t.insert("end", f"{msg}\n", level)
        lines = int(t.index("end-1c").split(".")[0])
        if lines > 5000:
            t.delete("1.0", f"{lines - 4000}.0")
        t.see("end")
        t.configure(state="disabled")
        (LOG.warning if level in ("warn", "fail", "error") else LOG.info)(msg)

    def clear_log(self):
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

    def save_log(self):
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")],
                                            initialfile="screening_log.txt", initialdir=self._last_dir())
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.txt_log.get("1.0", "end"))
            self._remember_dir(path)

    # ------------------------------------------------------------------ status bar
    def _build_statusbar(self):
        bar = tk.Frame(self.root, bg=P["panel"], highlightbackground=P["border"], highlightthickness=0)
        bar.pack(fill="x", side="bottom")
        tk.Frame(self.root, bg=P["border"], height=1).pack(fill="x", side="bottom")
        inner = tk.Frame(bar, bg=P["panel"], padx=self._px(14), pady=self._px(7))
        inner.pack(fill="x")
        tk.Label(inner, textvariable=self.var_status, bg=P["panel"], fg=P["text2"], font=(UI_FONT, 9),
                 anchor="w").pack(side="left", fill="x", expand=True)
        tk.Label(inner, textvariable=self.var_elapsed, bg=P["panel"], fg=P["muted"], font=(MONO_FONT, 9)).pack(
            side="right", padx=(10, 0))
        tk.Label(inner, textvariable=self.var_pct, bg=P["panel"], fg=P["primary_hi"], font=(UI_FONT_SB, 9),
                 width=5).pack(side="right")
        self.progress = ttk.Progressbar(inner, style="Studio.Horizontal.TProgressbar", mode="determinate",
                                        maximum=100.0, length=self._px(260))
        self.progress.pack(side="right", padx=(10, 6))

    def _set_status(self, text):
        self.var_status.set(text)

    # ------------------------------------------------------------------ keyboard
    def _bind_keys(self):
        r = self.root
        r.bind_all("<Control-o>", lambda _e: self.open_structure())
        r.bind_all("<Control-s>", lambda _e: self.save_structure())
        r.bind_all("<F5>", lambda _e: self.start_screening())
        r.bind_all("<F6>", lambda _e: self.start_stabilization())
        r.bind_all("<Escape>", lambda _e: self.stop_job())
        r.bind_all("<Control-comma>", lambda _e: self.open_settings())
        r.bind_all("<F1>", lambda _e: self.show_guide())

    # ------------------------------------------------------------------ helpers
    def _model_key(self):
        return self.model_labels.get(self.var_model.get(), self.core.DEFAULT_MODEL)

    def _on_model_change(self, save=True):
        spec = self.core.MODEL_CATALOG[self._model_key()]
        self.lbl_model_desc.configure(text=spec.description)
        if save:
            self.settings.set("model", spec.key)
            self._refresh_badges()

    def _last_dir(self):
        d = self.settings.get("last_dir") or ""
        return d if d and os.path.isdir(d) else os.path.expanduser("~")

    def _remember_dir(self, path):
        self.settings.set("last_dir", os.path.dirname(os.path.abspath(path)))

    def _open_path(self, path):
        try:
            if os.name == "nt":
                os.startfile(path)  # noqa: S606 - user-initiated, local folder
            else:
                webbrowser.open("file://" + path)
        except Exception as exc:
            messagebox.showerror("Open folder", str(exc))

    def _formula_slug(self):
        if self.result is not None:
            return self.result.relax.atoms.get_chemical_formula(mode="metal")
        if self.atoms is not None:
            return self.atoms.get_chemical_formula(mode="metal")
        return "structure"

    def _detect_device_worker(self):
        dev = self.core.detect_compute_device()
        self._post_call(self._device_ready, dev)

    def _device_ready(self, dev):
        self.device = dev
        self.device_ready = True
        self._refresh_badges()
        self.log("info", f"Compute device: {'CUDA GPU' if dev == 'cuda' else 'CPU'}")

    def _tk_exception(self, exc, val, tb):
        text = "".join(traceback.format_exception(exc, val, tb))
        LOG.error(text)
        self.log("error", f"Unexpected error: {val}")
        messagebox.showerror("Unexpected error", f"{val}\n\nDetails were written to the log file:\n"
                                                 f"{os.path.join(logs_dir(), 'app.log')}")

    # ------------------------------------------------------------------ thread messaging
    def _post_call(self, fn, *args):
        self.msgq.put(("call", fn, args))

    def _thread_log(self, level, msg):
        self.msgq.put(("log", level, msg))

    def _thread_progress(self, frac, text):
        now = time.time()
        if frac is not None and frac < 0.999 and now - self._last_progress_post < 0.08:
            return
        self._last_progress_post = now
        self.msgq.put(("progress", frac, text))

    def _poll_queue(self):
        try:
            for _ in range(300):
                item = self.msgq.get_nowait()
                try:
                    if item[0] == "progress":
                        self._on_progress(item[1], item[2])
                    elif item[0] == "log":
                        self.log(item[1], item[2])
                    elif item[0] == "call":
                        item[1](*item[2])
                except Exception:
                    LOG.error(traceback.format_exc())
        except queue.Empty:
            pass
        if self.busy and self.job_start:
            el = int(time.time() - self.job_start)
            self.var_elapsed.set(f"{el // 60:02d}:{el % 60:02d}")
        self.root.after(60, self._poll_queue)

    def _on_progress(self, frac, text):
        if frac is not None:
            self.progress.configure(value=100.0 * frac)
            self.var_pct.set(f"{100 * frac:.0f}%")
        self._set_status(text)

    # ------------------------------------------------------------------ structure
    def open_structure(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(title="Open crystal structure", filetypes=self.core.STRUCTURE_FILETYPES,
                                          initialdir=self._last_dir())
        if not path:
            return
        self._remember_dir(path)
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            atoms, reader = self.core.read_structure(path)
            overview = self.core.structure_overview(atoms)
        except Exception as exc:
            self.root.configure(cursor="")
            self.log("error", f"Could not open {os.path.basename(path)}: {exc}")
            messagebox.showerror("Could not open structure", str(exc))
            return
        finally:
            self.root.configure(cursor="")
        self.atoms, self.source_path, self.overview, self.result = atoms, path, overview, None
        ov = overview
        self.lbl_file.configure(text=f"\U0001F4C4 {os.path.basename(path)}   (read with {reader})", fg=P["text2"])
        a, b, c, al, be, ga = ov["lattice"]
        self.info_vals["Formula"].configure(text=f"{ov['formula']}  ({ov['reduced_formula']})")
        self.info_vals["Atoms"].configure(text=f"{ov['n_atoms']}  •  {', '.join(ov['elements'])}")
        self.info_vals["Space group"].configure(text=f"{ov['spacegroup']}  •  {ov['crystal_system']}")
        self.info_vals["Lattice"].configure(text=f"{a:.3f}, {b:.3f}, {c:.3f} A\n{al:.1f}, {be:.1f}, {ga:.1f}°")
        self.info_vals["Volume"].configure(text=f"{ov['volume']:.2f} A³  •  {ov['density']:.3f} g/cm³")
        h = ov["hydrogen"]
        self.info_vals["H capacity"].configure(
            text=f"{h['gravimetric_wt_pct']:.2f} wt%  •  {h['volumetric_g_per_L']:.1f} g H₂/L" if h else "no H")
        rec = ov["recommended_model"]
        self.lbl_reco.configure(text=f"★ Suggested: {rec} - {ov['recommendation_reason']}")
        self.var_model.set(self.core.MODEL_CATALOG[rec].label)
        self._on_model_change()
        self.var_view.set("input")
        self._set_running_ui(False)
        self._reset_dashboard()
        self.draw_plots(None)
        self._set_castep(None)
        self.render_structure()
        self.nb.select(self.tab_view)
        self._set_status(f"Loaded {os.path.basename(path)} - {ov['formula']}, {ov['n_atoms']} atoms, "
                         f"{ov['spacegroup']}. Press F5 to screen.")
        self.log("info", f"Loaded {path} ({ov['formula']}, {ov['n_atoms']} atoms, {ov['spacegroup']})")
        if ov["n_atoms"] > 150:
            self.log("warn", "Large cell: phonons and elastic constants may take a long time on CPU.")

    def save_structure(self):
        if self.result is None or self.busy:
            return
        atoms = self.result.relax.atoms
        path = filedialog.asksaveasfilename(
            title="Save relaxed structure", defaultextension=".cif", initialdir=self._last_dir(),
            initialfile=f"{self._formula_slug()}_relaxed.cif",
            filetypes=[("CIF (symmetrized)", "*.cif"), ("VASP POSCAR", "*.vasp"), ("Extended XYZ", "*.extxyz")])
        if not path:
            return
        self._remember_dir(path)
        try:
            low = path.lower()
            if low.endswith(".vasp"):
                from ase.io import write as ase_write
                ase_write(path, atoms, format="vasp", direct=True, sort=True)
            elif low.endswith(".extxyz") or low.endswith(".xyz"):
                from ase.io import write as ase_write
                ase_write(path, atoms, format="extxyz")
            else:
                from pymatgen.io.ase import AseAtomsAdaptor
                from pymatgen.io.cif import CifWriter
                struct = AseAtomsAdaptor.get_structure(atoms)
                try:
                    CifWriter(struct, symprec=1e-3).write_file(path)
                except Exception:
                    CifWriter(struct).write_file(path)
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.log("pass", f"Relaxed structure saved: {path}")
        self._set_status(f"Saved {os.path.basename(path)}")

    # ------------------------------------------------------------------ jobs
    def _collect_params(self):
        try:
            temp = float(self.var_temp.get())
            if not 1.0 <= temp <= 3000.0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "MD temperature must be a number between 1 and 3000 K.")
            return None
        try:
            steps = int(float(self.var_steps.get()))
            if not 100 <= steps <= 20000:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "MD steps must be an integer between 100 and 20000.")
            return None
        try:
            fmax = float(self.var_fmax.get())
            if not 0.001 <= fmax <= 0.2:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "Force tolerance must be between 0.001 and 0.2 eV/A.")
            return None
        s = self.settings
        for key, val in (("keep_symmetry", self.var_keep_sym.get()), ("do_aimd", self.var_aimd.get()),
                         ("do_elastic", self.var_elastic.get()), ("do_hull", self.var_hull.get()),
                         ("aimd_temp_k", self.var_temp.get()), ("aimd_steps", self.var_steps.get()),
                         ("fmax", self.var_fmax.get()), ("model", self._model_key())):
            s.set(key, val, save=False)
        s.save()
        key, _ = s.get_api_key()
        try:
            max_steps = int(s.get("max_relax_steps"))
        except (TypeError, ValueError):
            max_steps = 600
        try:
            tol = float(s.get("phonon_tol_thz"))
        except (TypeError, ValueError):
            tol = -0.05
        return self.core.JobParams(
            model_key=self._model_key(), device=self.device, fmax=fmax, max_relax_steps=max_steps,
            keep_symmetry=self.var_keep_sym.get(), phonon_tol_thz=tol, do_aimd=self.var_aimd.get(),
            aimd_temp_k=temp, aimd_steps=steps, do_elastic=self.var_elastic.get(), do_hull=self.var_hull.get(),
            api_key=key)

    def start_screening(self):
        if self.busy or self.atoms is None:
            return
        params = self._collect_params()
        if params is None:
            return
        if params.do_hull and not params.api_key:
            self.log("warn", "No Materials Project API key saved - E_hull will be skipped (Tools > Settings).")
        self.log("info", f"Screening started: {self.overview['formula']} with {params.model_key} on "
                         f"{params.device.upper()} (fmax {params.fmax}, MD {params.aimd_temp_k:.0f} K x "
                         f"{params.aimd_steps} steps)")
        self._set_banner("run", f"Screening {self.overview['formula']}...",
                         "Relaxation → phonons → ML-MD → elastic → E_hull. "
                         "You can keep exploring the 3D view; press Stop (Esc) to cancel.")
        for t in self.tiles.values():
            t.set("run", "...", "queued")
        atoms = self.atoms.copy()
        path = self.source_path
        self._start_job("screen", lambda: self.core.run_screening(
            params, atoms, path, cancel=self.cancel_event, progress=self._thread_progress, log=self._thread_log))

    def start_stabilization(self):
        if self.busy or self.result is None:
            return
        if self.result.overall_stable:
            if not messagebox.askyesno("Already stable", "The current structure already passed all checks.\n"
                                                         "Run auto-stabilization anyway?"):
                return
        elif self.result.phonon.stable and (self.result.aimd is None or self.result.aimd.stable):
            # only elastic / E_hull failed - these are not fixed by moving atoms
            messagebox.showinfo(
                "Auto-Stabilize",
                "Phonons and ML-MD already pass. Auto-stabilization only repairs dynamic (phonon) and "
                "thermal (MD) instabilities.\n\nA high E_hull means the COMPOSITION prefers to decompose "
                "into the competing phases listed in the report; it cannot be fixed by relaxing atoms. "
                "Try a different composition / doping, or check the known MP polymorphs.")
            return
        params = self._collect_params()
        if params is None:
            return
        base_model = self.result.params.model_key
        if params.model_key != base_model:
            self.log("info", f"Auto-stabilization uses the model of the screening run ({base_model}) so that "
                             f"energies are comparable.")
            params.model_key = base_model
        n = len(self.result.relax.atoms)
        md = self.result.aimd
        if md is not None and not md.stable and md.final_atoms is not None:
            n = max(n, len(md.final_atoms))  # anneal & quench works on the MD supercell
        if not messagebox.askyesno(
                "Auto-Stabilize",
                "Auto-stabilization will:\n\n"
                "  1. Follow the softest imaginary phonon mode in both directions (commensurate supercell)\n"
                "  2. Re-relax without symmetry constraints and recompute phonons + ML-MD\n"
                "  3. Try an MD anneal & quench if thermal instability remains\n\n"
                "A candidate is accepted ONLY if it is more stable than the current structure.\n"
                f"Working cell: up to {n} atoms - this can take "
                f"{'several minutes' if n < 30 else ('many minutes' if n < 100 else 'about an hour on CPU')}.\n\n"
                "Proceed?"):
            return
        baseline = self.result
        self.log("info", f"Auto-stabilization started from {baseline.formula} (min freq {baseline.phonon.min_freq:.3f} THz)")
        self._set_banner("run", f"Auto-stabilizing {baseline.formula}...",
                         "Soft-mode following and re-verification in progress. Press Stop (Esc) to cancel.")
        self._start_job("stabilize", lambda: self.core.run_stabilization(
            params, baseline, cancel=self.cancel_event, progress=self._thread_progress, log=self._thread_log))

    def _start_job(self, kind, fn):
        self.cancel_event = threading.Event()
        self.busy = True
        self.job_kind = kind
        self.job_start = time.time()
        self._set_running_ui(True)
        self._on_progress(0.0, "Starting...")
        threading.Thread(target=self._job_runner, args=(kind, fn), daemon=True).start()

    def _job_runner(self, kind, fn):
        try:
            res = fn()
            self._post_call(self._job_done, kind, res)
        except self.core.JobCancelled:
            self._post_call(self._job_cancelled, kind)
        except Exception as exc:
            tb = traceback.format_exc()
            LOG.error(tb)
            self._post_call(self._job_failed, kind, exc, tb)

    def _job_finished_common(self):
        self.busy = False
        self.job_start = None
        self._set_running_ui(False)

    def _job_done(self, kind, res):
        self._job_finished_common()
        self.result = res
        self.progress.configure(value=100)
        self.var_pct.set("100%")
        level, head, _ = res.verdict()
        self._update_dashboard(res)
        self.draw_plots(res)
        self._set_castep(res)
        self.var_view.set("relaxed")
        self.render_structure()
        self._set_running_ui(False)
        self.nb.select(self.tab_dash)
        self._set_status(f"Completed in {res.elapsed / 60:.1f} min - {head}")
        self.log("pass" if level == "pass" else ("warn" if level == "warn" else "fail"),
                 f"{'Screening' if kind == 'screen' else 'Auto-stabilization'} finished: {head}")
        try:
            self.root.bell()
        except tk.TclError:
            pass
        if kind == "stabilize" and res.baseline is not None and res.relax is res.baseline.relax:
            details = "\n".join(f"  - {n}" for n in res.notes[-6:]) or "  - (no details)"
            messagebox.showinfo(
                "Auto-Stabilize: no better structure",
                "Auto-stabilization could not find a structure that is more stable than the input, "
                "so the input structure is kept.\n\nWhat was tried:\n" + details)

    def _job_cancelled(self, kind):
        self._job_finished_common()
        self.progress.configure(value=0)
        self.var_pct.set("")
        self._set_status("Stopped by user")
        self.log("warn", f"{'Screening' if kind == 'screen' else 'Auto-stabilization'} stopped by user.")
        if self.result is not None:
            self._update_dashboard(self.result)
        else:
            self._reset_dashboard()
            self._set_banner("warn", "Run stopped", "The calculation was cancelled. Press F5 to start again.")

    def _job_failed(self, kind, exc, tb):
        self._job_finished_common()
        self.progress.configure(value=0)
        self.var_pct.set("")
        self._set_status(f"Error: {exc}")
        self.log("error", f"{'Screening' if kind == 'screen' else 'Auto-stabilization'} failed: {exc}")
        self._set_banner("fail", "Calculation failed", f"{exc}\nFull traceback: Activity Log / logs folder.")
        if self.result is not None:
            self._write_report(self.result.report_lines())
        messagebox.showerror("Calculation failed", f"{exc}\n\nSee the Activity Log tab for details.")

    def stop_job(self):
        if not self.busy:
            return
        self.cancel_event.set()
        self.btn_stop.state(["disabled"])
        self._set_status("Stopping - finishing the current step...")
        self.log("warn", "Stop requested - finishing the current step...")

    def _set_running_ui(self, running):
        def st(widget, enabled):
            widget.state(["!disabled"] if enabled else ["disabled"])

        has_atoms = self.atoms is not None
        has_res = self.result is not None
        st(self.btn_run, not running and has_atoms)
        st(self.btn_stab, not running and has_res)
        st(self.btn_stop, running)
        st(self.btn_save, not running and has_res)
        for w in (self.btn_report, self.btn_copy, self.btn_methods, self.btn_export2, self.btn_plots,
                  self.btn_castep_files, self.btn_castep_copy):
            st(w, not running and has_res)
        st(self.btn_snap, has_atoms)
        self.cb_model.configure(state="disabled" if running else "readonly")
        for w in self.workflow_widgets:
            if isinstance(w, ttk.Checkbutton):
                st(w, not running)
            else:
                w.configure(state="disabled" if running else "normal")
        if not running:
            self.var_elapsed.set("")

    # ------------------------------------------------------------------ exports
    def _confirm_raster(self, w_in, h_in, dpi, fmt):
        if fmt in ("PDF", "SVG", "EPS"):
            return True
        mpix = w_in * h_in * dpi * dpi / 1e6
        if mpix > 120:
            return messagebox.askyesno(
                "Very large image", f"This export is about {mpix:.0f} megapixels and needs roughly "
                                    f"{mpix * 4 / 1000:.1f} GB of memory.\nLower DPI (600 is journal standard) "
                                    f"or continue anyway?")
        return True

    def _ask_image_path(self, fmt, name):
        ext = EXT_MAP.get(fmt, ".png")
        path = filedialog.asksaveasfilename(defaultextension=ext, initialdir=self._last_dir(),
                                            initialfile=name + ext, filetypes=[(f"{fmt} image", f"*{ext}"),
                                                                               ("All files", "*.*")])
        if path:
            self._remember_dir(path)
        return path

    def _persist_export_choices(self):
        s = self.settings
        for key, var in (("plot_format", self.var_plot_fmt), ("plot_dpi", self.var_plot_dpi),
                         ("snap_format", self.var_snap_fmt), ("snap_dpi", self.var_snap_dpi),
                         ("flow_format", self.var_flow_fmt), ("flow_dpi", self.var_flow_dpi)):
            s.set(key, var.get(), save=False)
        s.save()

    def export_plots(self):
        if self.result is None:
            return
        fmt, dpi = self.var_plot_fmt.get(), int(self.var_plot_dpi.get())
        w, h = self.plot_fig.get_size_inches()
        if not self._confirm_raster(w, h, dpi, fmt):
            return
        path = self._ask_image_path(fmt, f"{self._formula_slug()}_phonon_md")
        if not path:
            return
        self._persist_export_choices()
        try:
            out = save_figure(self.plot_fig, path, fmt, dpi)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self.log("pass", f"Plots exported ({fmt}, {dpi} DPI): {out}")
        self._set_status(f"Plots saved: {os.path.basename(out)}")

    def export_snapshot(self):
        atoms = self._view_atoms()
        if atoms is None:
            return
        fmt, dpi = self.var_snap_fmt.get(), int(self.var_snap_dpi.get())
        if not self._confirm_raster(6, 6, dpi, fmt):
            return
        path = self._ask_image_path(fmt, f"{self._formula_slug()}_crystal")
        if not path:
            return
        self._persist_export_choices()
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            fig = Figure(figsize=(6, 6), dpi=100, facecolor="white")
            ax = fig.add_subplot(111, projection="3d")
            fig.subplots_adjust(left=0, right=1, bottom=0, top=0.94)
            tri = fig.add_axes([0.02, 0.02, 0.18, 0.18], projection="3d")
            ax.view_init(elev=self.view_ax.elev, azim=self.view_ax.azim)
            draw_structure(ax, atoms, self.core, light=True, show_cell=self.var_cell.get(),
                           show_bonds=self.var_bonds.get(), show_labels=self.var_labels.get(), triad_ax=tri)
            ax.set_xlim(self.view_ax.get_xlim3d())
            ax.set_ylim(self.view_ax.get_ylim3d())
            ax.set_zlim(self.view_ax.get_zlim3d())
            fig.suptitle(atoms.get_chemical_formula(), fontsize=15, fontweight="bold", color="#0f172a")
            out = save_figure(fig, path, fmt, dpi)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        finally:
            self.root.configure(cursor="")
        self.log("pass", f"Crystal image exported ({fmt}, {dpi} DPI): {out}")
        self._set_status(f"Image saved: {os.path.basename(out)}")

    def export_flowchart(self):
        fmt, dpi = self.var_flow_fmt.get(), int(self.var_flow_dpi.get())
        if not self._confirm_raster(12, 5.4, dpi, fmt):
            return
        path = self._ask_image_path(fmt, "screening_workflow")
        if not path:
            return
        self._persist_export_choices()
        fig = Figure(figsize=(12, 5.4), dpi=100, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 54)
        ax.axis("off")
        ax.text(50, 50.5, "ML-Accelerated Pre-Screening & Auto-Stabilization Workflow", ha="center",
                va="center", fontsize=14, fontweight="bold", color="#0f172a")
        ax.text(50, 47.2, "Universal ML potentials (MACE / CHGNet) + phonopy + ASE + Materials Project, "
                          "prior to DFT (CASTEP) verification", ha="center", va="center", fontsize=9, color="#475569")
        colors = [("#eff6ff", "#2563eb"), ("#f0fdfa", "#0f766e"), ("#eef2ff", "#4f46e5"),
                  ("#ecfdf5", "#059669"), ("#fff7ed", "#c2410c"), ("#f0fdf4", "#15803d")]
        x0, w, gap, y, h = 1.6, 13.6, 2.7, 25.0, 14.0
        nodes = self.core.flowchart_nodes()
        for i, ((title, sub), (fc, ec)) in enumerate(zip(nodes, colors)):
            x = x0 + i * (w + gap)
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                        facecolor=fc, edgecolor=ec, linewidth=1.6))
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=9.5, fontweight="bold",
                    color="#0f172a")
            ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=7.6, color="#334155")
            if i < len(nodes) - 1:
                ax.add_patch(FancyArrowPatch((x + w + 0.5, y + h / 2), (x + w + gap - 0.5, y + h / 2),
                                             arrowstyle="-|>,head_length=5,head_width=3", color=ec, linewidth=1.6))
        lx, lw, ly, lh = 27.0, 40.0, 4.0, 12.0
        ax.add_patch(FancyBboxPatch((lx, ly), lw, lh, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    facecolor="#fffbeb", edgecolor="#b45309", linewidth=1.6))
        ax.text(lx + lw / 2, ly + lh * 0.70, "Auto-Stabilization (if unstable)", ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.text(lx + lw / 2, ly + lh * 0.30, "Soft-mode following at commensurate q (± directions), "
                                             "symmetry-free relax,\nMD anneal & quench; accept only if more stable",
                ha="center", va="center", fontsize=7.6, color="#334155")
        px = x0 + 2 * (w + gap) + w / 2
        ax.add_patch(FancyArrowPatch((px, y - 0.6), (lx + lw * 0.72, ly + lh + 0.6),
                                     arrowstyle="-|>,head_length=5,head_width=3", color="#b45309",
                                     linestyle="--", linewidth=1.4))
        ax.text(px + 1.2, 20.0, "imaginary modes /\nthermal drift", fontsize=7.5, color="#b45309", fontweight="bold")
        rx = x0 + (w + gap) + w / 2
        ax.add_patch(FancyArrowPatch((lx + 0.2, ly + lh / 2), (rx, y - 0.6), connectionstyle="arc3,rad=-0.3",
                                     arrowstyle="-|>,head_length=5,head_width=3", color="#4f46e5",
                                     linestyle="--", linewidth=1.4))
        ax.text(6.0, 12.0, "re-relax &\nre-verify", fontsize=7.5, color="#4f46e5", fontweight="bold")
        try:
            out = save_figure(fig, path, fmt, dpi)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self.log("pass", f"Workflow flowchart exported ({fmt}, {dpi} DPI): {out}")
        self._set_status(f"Flowchart saved: {os.path.basename(out)}")

    def export_report(self):
        if self.result is None or self.busy:
            return
        path = filedialog.asksaveasfilename(
            title="Export screening report", defaultextension=".json", initialdir=self._last_dir(),
            initialfile=f"{self._formula_slug()}_screening_report.json",
            filetypes=[("JSON (machine-readable)", "*.json"), ("Markdown", "*.md"), ("Plain text", "*.txt")])
        if not path:
            return
        self._remember_dir(path)
        res = self.result
        try:
            low = path.lower()
            with open(path, "w", encoding="utf-8") as fh:
                if low.endswith(".md"):
                    fh.write(res.report_markdown())
                elif low.endswith(".txt"):
                    fh.write(res.report_text() + "\n\nMETHODS\n" + res.methods_paragraph() + "\n")
                else:
                    data = res.summary_dict()
                    data["methods_paragraph"] = res.methods_paragraph()
                    json.dump(data, fh, indent=2, default=_json_default)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self.log("pass", f"Report exported: {path}")
        self._set_status(f"Report saved: {os.path.basename(path)}")

    def export_castep_files(self):
        if self.result is None or self.busy:
            return
        path = filedialog.asksaveasfilename(
            title="Export CASTEP input (choose seed name)", defaultextension=".cell", initialdir=self._last_dir(),
            initialfile=f"{self._formula_slug()}.cell", filetypes=[("CASTEP cell", "*.cell")])
        if not path:
            return
        self._remember_dir(path)
        seed = os.path.splitext(path)[0]
        try:
            with open(seed + ".cell", "w", encoding="utf-8") as fh:
                fh.write(self.result.castep.cell_text)
            with open(seed + ".param", "w", encoding="utf-8") as fh:
                fh.write(self.result.castep.param_text)
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self.log("pass", f"CASTEP input written: {seed}.cell and {seed}.param")
        messagebox.showinfo("CASTEP files", f"Written:\n{seed}.cell\n{seed}.param\n\n"
                                            "Import the .cell in Materials Studio or run CASTEP directly.")

    def _clip(self, text, what):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self._set_status(f"{what} copied to clipboard")
        self.log("info", f"{what} copied to clipboard")

    def copy_report(self):
        if self.result is not None:
            self._clip(self.result.report_text(), "Report")

    def copy_methods(self):
        if self.result is not None:
            self._clip(self.result.methods_paragraph(), "Methods paragraph")

    def copy_castep(self):
        if self.result is not None:
            self._clip("\n".join(f"{k}: {v}" for k, v in self.result.castep.table), "CASTEP settings")

    # ------------------------------------------------------------------ settings dialog
    def open_settings(self, first_run=False):
        if self._settings_win is not None and self._settings_win.winfo_exists():
            self._settings_win.lift()
            return
        win = tk.Toplevel(self.root)
        self._settings_win = win
        win.title("Settings & API Key")
        win.configure(bg=P["bg"])
        win.transient(self.root)
        win.resizable(False, False)
        outer = tk.Frame(win, bg=P["bg"], padx=self._px(24), pady=self._px(20))
        outer.pack(fill="both", expand=True)

        if first_run:
            tk.Label(outer, text="Welcome to Materials Screening Studio ✨", bg=P["bg"], fg=P["text"],
                     font=(UI_FONT_SB, 15)).pack(anchor="w")
            tk.Label(outer, text="Connect your Materials Project account once to enable E_hull analysis. "
                                 "You can also skip this and add it later from Tools > Settings.",
                     bg=P["bg"], fg=P["text2"], font=(UI_FONT, 10), wraplength=self._px(520),
                     justify="left").pack(anchor="w", pady=(4, 14))

        c, b = self._card(outer, "Materials Project API key", P["teal"])
        c.pack(fill="x")
        tk.Label(b, text="Enter your key once - it is saved securely on this PC and loaded automatically every "
                         "time the program starts. You never have to type it again.", bg=P["card"],
                 fg=P["text2"], font=(UI_FONT, 9), wraplength=self._px(500), justify="left").pack(anchor="w")
        link = tk.Label(b, text="Get a free key:  materialsproject.org → Dashboard → API key  ↗",
                        bg=P["card"], fg=P["info"], font=(UI_FONT, 9, "underline"), cursor="hand2")
        link.pack(anchor="w", pady=(6, 10))
        link.bind("<Button-1>", lambda _e: webbrowser.open(MP_KEY_URL))

        current, source = self.settings.get_api_key()
        key_var = tk.StringVar(value=current)
        row = tk.Frame(b, bg=P["card"])
        row.pack(fill="x")
        ent = self._entry(row, key_var, width=40, show="•")
        ent.configure(justify="left", font=(MONO_FONT, 11))
        ent.pack(side="left", fill="x", expand=True, ipady=5)
        show_state = {"on": False}

        def toggle():
            show_state["on"] = not show_state["on"]
            ent.configure(show="" if show_state["on"] else "•")
            btn_eye.configure(text="Hide" if show_state["on"] else "Show")

        btn_eye = ttk.Button(row, text="Show", style="Small.TButton", command=toggle)
        btn_eye.pack(side="left", padx=(8, 0))

        status = tk.Label(b, text="", bg=P["card"], fg=P["muted"], font=(UI_FONT, 9), anchor="w", justify="left",
                          wraplength=self._px(500))
        status.pack(fill="x", pady=(8, 0))

        def show_status(text, state="info"):
            if status.winfo_exists():
                status.configure(text=text, fg=STATE_COLORS[state][0])

        if source == "saved":
            show_status(f"✓ Saved key {mask_key(current)} - {self.settings.api_key_storage_label()}", "pass")
        elif source == "environment":
            show_status(f"Using key from environment variable ({mask_key(current)}). Save it to keep it here.", "info")
        else:
            show_status("No key saved yet.", "warn")

        btns = tk.Frame(b, bg=P["card"])
        btns.pack(fill="x", pady=(10, 0))

        def do_save():
            k = key_var.get().strip()
            if not k:
                show_status("Enter a key first.", "warn")
                return
            if not (len(k) >= 16 and k.isalnum()):
                if not messagebox.askyesno("Unusual key", "This does not look like a Materials Project key "
                                                          "(normally 32 letters/digits). Save anyway?", parent=win):
                    return
            self.settings.set_api_key(k)
            self._refresh_badges()
            show_status(f"✓ Saved {mask_key(k)} - {self.settings.api_key_storage_label()}. "
                        "It will load automatically from now on.", "pass")
            self.log("pass", "Materials Project API key saved securely.")

        def do_test():
            k = key_var.get().strip()
            if not k:
                show_status("Enter a key first.", "warn")
                return
            show_status("Testing connection to Materials Project...", "info")
            btn_test.state(["disabled"])

            def worker():
                ok, msg = self.core.test_mp_api_key(k)
                self._post_call(after_test, ok, msg)

            threading.Thread(target=worker, daemon=True).start()

        def after_test(ok, msg):
            if not win.winfo_exists():
                return
            btn_test.state(["!disabled"])
            show_status(("✓ " if ok else "✖ ") + msg, "pass" if ok else "fail")

        def do_remove():
            if messagebox.askyesno("Remove key", "Remove the saved API key from this PC?", parent=win):
                self.settings.clear_api_key()
                key_var.set("")
                self._refresh_badges()
                show_status("Key removed.", "warn")
                self.log("warn", "Materials Project API key removed.")

        ttk.Button(btns, text="Save Key", style="Teal.TButton", command=do_save).pack(side="left")
        btn_test = ttk.Button(btns, text="Test Connection", style="Ghost.TButton", command=do_test)
        btn_test.pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="Remove", style="Ghost.TButton", command=do_remove).pack(side="right")

        c2, b2 = self._card(outer, "Calculation defaults", P["violet"])
        c2.pack(fill="x", pady=(self._px(12), 0))
        steps_var = tk.StringVar(value=str(self.settings.get("max_relax_steps")))
        tol_var = tk.StringVar(value=str(self.settings.get("phonon_tol_thz")))
        grid = tk.Frame(b2, bg=P["card"])
        grid.pack(fill="x")
        for r, (lbl, var, hint) in enumerate([
            ("Max relaxation steps", steps_var, "BFGS step budget (100-5000)"),
            ("Phonon stability threshold (THz)", tol_var, "min frequency must exceed this (e.g. -0.05)"),
        ]):
            tk.Label(grid, text=lbl, bg=P["card"], fg=P["text"], font=(UI_FONT, 10)).grid(row=r, column=0, sticky="w", pady=4)
            e = self._entry(grid, var, width=9)
            e.grid(row=r, column=1, padx=10, pady=4, ipady=3)
            tk.Label(grid, text=hint, bg=P["card"], fg=P["muted"], font=(UI_FONT, 9)).grid(row=r, column=2, sticky="w")

        def save_defaults():
            try:
                ms = int(float(steps_var.get()))
                tol = float(tol_var.get())
                if not (100 <= ms <= 5000 and -1.0 <= tol <= 0.0):
                    raise ValueError
            except ValueError:
                messagebox.showerror("Invalid value", "Steps: 100-5000; threshold: between -1.0 and 0.0 THz.",
                                     parent=win)
                return False
            self.settings.set("max_relax_steps", ms, save=False)
            self.settings.set("phonon_tol_thz", tol)
            return True

        foot = tk.Frame(outer, bg=P["bg"])
        foot.pack(fill="x", pady=(self._px(16), 0))
        tk.Label(foot, text=f"Settings file: {self.settings.path}", bg=P["bg"], fg=P["muted"],
                 font=(UI_FONT, 8)).pack(side="left")

        def close():
            if not save_defaults():
                return
            if first_run:
                self.settings.set("first_run_prompt_done", True)
            self._settings_win = None
            win.destroy()

        ttk.Button(foot, text="Done" if not first_run else "Continue", style="Accent.TButton",
                   command=close).pack(side="right")
        win.protocol("WM_DELETE_WINDOW", close)
        win.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - win.winfo_height()) // 3)
        win.geometry(f"+{max(0, x)}+{max(0, y)}")
        try:
            win.wait_visibility()
            win.grab_set()
        except tk.TclError:
            pass
        ent.focus_set()

    # ------------------------------------------------------------------ help
    def show_guide(self):
        messagebox.showinfo("Quick Guide", (
            "1.  File > Open Structure (Ctrl+O) - CIF, POSCAR/CONTCAR or extended XYZ.\n"
            "2.  Pick an ML potential (MACE-MPA-0 is recommended).\n"
            "3.  Choose the checks and press Run Screening (F5).\n"
            "4.  Read the Dashboard verdict: phonons, ML-MD, elastic tensor, E_hull.\n"
            "5.  If unstable, press Auto-Stabilize (F6).\n"
            "6.  Export: relaxed CIF (Ctrl+S), CASTEP .cell/.param, plots, report & methods paragraph.\n\n"
            "Materials Project API key: Tools > Settings - enter it once, it is remembered.\n"
            "Stop any calculation with Esc."))

    def show_about(self):
        messagebox.showinfo(f"About {APP_TITLE}", (
            f"{APP_TITLE}  v{APP_VERSION}\n{APP_TAGLINE}\n\n"
            "Engines: MACE (MPA-0, MP-0b3, OMAT-0, MP-0), CHGNet, phonopy, ASE, pymatgen, Materials Project API.\n\n"
            "ML results are a pre-screen - always confirm final candidates with DFT.\n\n"
            f"Data & logs: {app_data_dir()}"))

    # ------------------------------------------------------------------ close
    def on_close(self):
        if self.busy:
            if not messagebox.askyesno("Calculation running", "A calculation is running. Stop it and exit?"):
                return
            self.cancel_event.set()
        try:
            self.settings.set("window_geometry", self.root.geometry(), save=False)
            self._persist_export_choices()
        except Exception:
            pass
        self.root.destroy()


def main():
    _enable_hidpi()
    root = tk.Tk()
    root.withdraw()
    splash = Splash(root)
    try:
        splash.set("Loading ASE, phonopy and pymatgen...")
        import studio_core
        splash.set("Building interface...")
        app = StudioApp(root, studio_core)
    except Exception as exc:
        LOG.error(traceback.format_exc())
        splash.close()
        messagebox.showerror(APP_TITLE, f"Startup failed:\n{exc}\n\nLog: {os.path.join(logs_dir(), 'app.log')}")
        root.destroy()
        return
    splash.close()
    root.deiconify()
    root.lift()
    root.focus_force()
    _ = app
    root.mainloop()


def _selftest():
    """Headless check of the frozen build: `MaterialsScreeningStudio.exe --selftest`.
    Loads every bundled model family, evaluates bulk Si and writes logs/selftest.txt."""
    lines = []
    ok = True
    try:
        import scipy.stats  # noqa: F401  (frozen-import regression check)
        import studio_core
        from ase.build import bulk
        lines.append("imports OK")
        for key in ("CHGNet", studio_core.DEFAULT_MODEL):
            try:
                calc, label = studio_core.load_calculator(key, "cpu")
                atoms = bulk("Si", "diamond", a=5.43)
                atoms.calc = calc
                lines.append(f"{key}: OK  ({label})  E = {atoms.get_potential_energy():.4f} eV")
            except Exception:
                ok = False
                lines.append(f"{key}: FAILED\n{traceback.format_exc()}")
        if ok:  # short end-to-end screening (relax, phonons, ML-MD, elastic, report)
            try:
                params = studio_core.JobParams(model_key=studio_core.DEFAULT_MODEL, device="cpu",
                                               fmax=0.02, aimd_steps=40, do_hull=False)
                res = studio_core.run_screening(params, bulk("Si", "diamond", a=5.43), "Si (selftest)",
                                                cancel=threading.Event(),
                                                progress=lambda f, t: None, log=lambda lv, m: None)
                res.report_markdown()
                res.summary_dict()
                lines.append(f"screening: OK  (min phonon freq {res.phonon.min_freq:.3f} THz)")
            except Exception:
                ok = False
                lines.append(f"screening: FAILED\n{traceback.format_exc()}")
    except Exception:
        ok = False
        lines.append(traceback.format_exc())
    lines.append("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    with open(os.path.join(logs_dir(), "selftest.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    main()
