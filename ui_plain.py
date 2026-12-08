"""Plain tkinter front-end (ttk, no styling package). Works on its own; charts need matplotlib."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from core import (Session, NotTrainedError, FEATURES, SETTING_FIELDS, EXAMPLE_BEDS,
                  next_bed_name, random_bed_rows)
from annealing import stops, fmt_m

try:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import plots
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


class ScrollFrame(ttk.Frame):
    """A frame with a vertical scrollbar (used for the beds table)."""

    def __init__(self, parent, height=150):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, height=height, highlightthickness=0)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>",
                        lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(win, width=e.width))
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        for w in (self.canvas, self.inner):
            w.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
            w.bind("<Button-4>", lambda _e: self.canvas.yview_scroll(-1, "units"))
            w.bind("<Button-5>", lambda _e: self.canvas.yview_scroll(1, "units"))


class PlainApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Greenhouse Watering Robot")
        self.geometry("1000x880")
        self.session = Session()

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True)
        self.pt = ttk.Frame(tabs, padding=12)
        tabs.add(self.pt, text="Perceptron")
        self.rt = ttk.Frame(tabs, padding=12)
        tabs.add(self.rt, text="Route Planner")
        self.build_perceptron_tab()
        self.build_route_tab()

    # ================= Part 1 =================
    def build_perceptron_tab(self):
        f = self.pt
        top = ttk.Frame(f)
        top.pack(anchor="w")
        ttk.Button(top, text="Train and Test", command=self.train_and_test).pack(side="left")
        self.random_start = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Random start", variable=self.random_start).pack(side="left", padx=10)
        self.result = ttk.Label(f, text="Test accuracy: (not trained yet)", font=("", 12, "bold"))
        self.result.pack(anchor="w", pady=8)
        self.build_eval_frame(f)

        box = ttk.LabelFrame(f, text="Predict one bed", padding=10)
        box.pack(fill="x", pady=10)
        self.entries = {}
        for r, (key, label, unit, lo, hi, _) in enumerate(FEATURES):
            ttk.Label(box, text=f"{label} ({unit}, {lo}-{hi})").grid(row=r, column=0, sticky="w", pady=3)
            e = ttk.Entry(box, width=10)
            e.grid(row=r, column=1, padx=8)
            self.entries[key] = e
        ttk.Button(box, text="Predict", command=self.predict).grid(row=3, column=0, pady=8, sticky="w")
        self.pred = ttk.Label(box, text="", font=("", 16, "bold"))
        self.pred.grid(row=3, column=1, columnspan=2)

    def build_eval_frame(self, parent):
        ev = ttk.LabelFrame(parent, text="Evaluation on the test file (Water = positive class)",
                            padding=8)
        ev.pack(fill="x")
        left = ttk.Frame(ev)
        left.pack(side="left", padx=(0, 20), anchor="n")
        grid = ttk.Frame(left)
        grid.pack()
        ttk.Label(grid, text="Predicted Water").grid(row=0, column=1)
        ttk.Label(grid, text="Predicted Skip").grid(row=0, column=2)
        ttk.Label(grid, text="Actual Water").grid(row=1, column=0, sticky="e", padx=4)
        ttk.Label(grid, text="Actual Skip").grid(row=2, column=0, sticky="e", padx=4)
        self.cm = {}
        for key, (r_, c, cap, good) in {"tp": (1, 1, "TP", True), "fn": (1, 2, "FN", False),
                                         "fp": (2, 1, "FP", False), "tn": (2, 2, "TN", True)}.items():
            lbl = tk.Label(grid, text=f"{cap}\n—", width=12, height=3, font=("", 12, "bold"),
                           bg="#dcebd6" if good else "#f3ddd5", relief="groove")
            lbl.grid(row=r_, column=c, padx=3, pady=3)
            self.cm[key] = (lbl, cap)
        self.metrics_lbl = ttk.Label(left, justify="left", text=(
            "Accuracy —    Precision —    Recall —    F1 —\nTest MSE —    Train MSE —\n"
            "MSE = average of (true - predicted)^2 = 4 x error rate"))
        self.metrics_lbl.pack(anchor="w", pady=(8, 0))
        self.curve = None
        if HAVE_MPL:
            bg = ttk.Style().lookup("TFrame", "background") or "#f0f0f0"
            fig = plots.new_figure({"bg": bg, "grid": "#cfd3cb"}, (4.4, 2.5))
            cv = FigureCanvasTkAgg(fig, master=ev)
            cv.get_tk_widget().pack(side="right", fill="both", expand=True)
            self.curve = (fig, cv, {"bg": bg, "grid": "#cfd3cb"})

    def show_eval(self, r):
        c = r.test_confusion
        for key, (lbl, cap) in self.cm.items():
            lbl.config(text=f"{cap}\n{getattr(c, key)}")
        self.metrics_lbl.config(text=(
            f"Accuracy {c.accuracy*100:.1f}%    Precision {c.precision*100:.1f}%    "
            f"Recall {c.recall*100:.1f}%    F1 {c.f1*100:.1f}%\n"
            f"Test MSE {r.test_mse:.3f}    Train MSE {r.train_mse:.3f}    "
            f"Epochs {r.epochs} (kept epoch {r.best_epoch})\n"
            "MSE = average of (true - predicted)^2 = 4 x error rate"))
        if self.curve:
            fig, cv, pal = self.curve
            plots.draw_learning_curve(fig, r.history, r.best_epoch, pal)
            cv.draw()

    def train_and_test(self):
        test_path = None
        if not self.session.has_default_test_file():
            test_path = filedialog.askopenfilename(title="Select greenhouse_test.csv",
                                                   filetypes=[("CSV", "*.csv")])
            if not test_path:
                return
        try:
            r = self.session.train_and_test(test_path, self.random_start.get())
        except Exception as ex:
            messagebox.showerror("Data error", str(ex))
            return
        self.result.config(text=f"Test accuracy: {r.test_acc*100:.1f}%   (train: {r.train_acc*100:.1f}%)   "
                                 + ("zero start" if r.init_seed is None else f"random start #{r.init_seed}"))
        self.show_eval(r)

    def predict(self):
        try:
            m, t, h = (float(self.entries[k].get()) for k, *_ in FEATURES)
            self.pred.config(text=self.session.predict(m, t, h))
        except NotTrainedError as ex:
            messagebox.showinfo("Not trained", str(ex))
        except ValueError as ex:
            messagebox.showerror("Invalid input", str(ex) if "must be" in str(ex)
                                 else "Enter three numbers.")

    # ================= Part 2 =================
    def build_route_tab(self):
        f = self.rt

        # --- search settings ---
        sbox = ttk.LabelFrame(f, text="Search settings", padding=8)
        sbox.pack(fill="x")
        self.set_entries = {}
        for i, (key, label, hint, default) in enumerate(SETTING_FIELDS):
            ttk.Label(sbox, text=f"{label} ({hint})").grid(row=0, column=i, sticky="w", padx=6)
            e = ttk.Entry(sbox, width=14)
            e.insert(0, default)
            e.grid(row=1, column=i, sticky="w", padx=6, pady=(2, 4))
            e.bind("<Return>", lambda _e: self.run_route())
            self.set_entries[key] = e
        ttk.Button(sbox, text="Run Simulated Annealing", command=self.run_route
                   ).grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        self.route_msg = ttk.Label(sbox, text="", foreground="#B3472E")
        self.route_msg.grid(row=2, column=2, columnspan=2, sticky="w", padx=6, pady=(4, 0))

        # --- beds ---
        bbox = ttk.LabelFrame(f, text="Beds (readings are classified by the trained perceptron)",
                              padding=8)
        bbox.pack(fill="x", pady=8)
        tools = ttk.Frame(bbox)
        tools.pack(fill="x")
        ttk.Button(tools, text="Add bed", command=self.add_bed_row).pack(side="left")
        ttk.Button(tools, text="Random beds", command=self.random_beds).pack(side="left", padx=6)
        ttk.Button(tools, text="Reset example", command=lambda: self.set_beds(EXAMPLE_BEDS)
                   ).pack(side="left")
        self.scroll = ScrollFrame(bbox, height=150)
        self.scroll.pack(fill="x", pady=(6, 0))
        self.table = self.scroll.inner
        heads = ["Bed", "x (m)", "y (m)", "Moisture (%)", "Temp (°C)", "Hours since watering",
                 "Prediction"]
        for c, h in enumerate(heads):
            ttk.Label(self.table, text=h).grid(row=0, column=c, sticky="w", padx=4)
        self.bed_rows = []
        self.set_beds(EXAMPLE_BEDS)

        # --- results ---
        rbox = ttk.LabelFrame(f, text="Results", padding=8)
        rbox.pack(fill="both", expand=True)
        self.summary = ttk.Label(rbox, text="Run the simulated annealing to see the route.",
                                 font=("", 11, "bold"))
        self.summary.pack(anchor="w")
        self.stops_lbl = ttk.Label(rbox, text="")
        self.stops_lbl.pack(anchor="w", pady=(2, 6))
        charts = ttk.Frame(rbox)
        charts.pack(fill="both", expand=True)
        charts.columnconfigure((0, 1), weight=1, uniform="c")
        charts.rowconfigure(0, weight=1)
        self.canvases = []
        bg = ttk.Style().lookup("TFrame", "background") or "#f0f0f0"
        for i in range(2):
            if HAVE_MPL:
                fig = plots.new_figure({"bg": bg, "grid": "#cfd3cb"}, (4.6, 3.9))
                cv = FigureCanvasTkAgg(fig, master=charts)
                cv.get_tk_widget().grid(row=0, column=i, sticky="nsew", padx=4)
                self.canvases.append((fig, cv))
            else:
                ttk.Label(charts, text="Charts need matplotlib:  pip install matplotlib"
                          ).grid(row=0, column=i)
        self.plot_bg = bg

    # ---- beds table ----
    def add_bed_row(self, values=None):
        if not isinstance(values, (tuple, list)):
            values = (next_bed_name([r["entries"][0].get() for r in self.bed_rows]),
                      "5", "5", "32", "28", "48")
        row = {"entries": []}
        for c, v in enumerate(values):
            e = ttk.Entry(self.table, width=6 if c < 3 else 10, justify="left" if c == 0 else "center")
            e.insert(0, v)
            e.bind("<KeyRelease>", lambda _ev, r=row: r["chip"].config(text="—"))
            row["entries"].append(e)
        row["chip"] = ttk.Label(self.table, text="—", width=8)
        row["btn"] = ttk.Button(self.table, text="Remove", width=8,
                                command=lambda r=row: self.remove_bed_row(r))
        self.bed_rows.append(row)
        self.layout_bed_rows()

    def remove_bed_row(self, row):
        for w in (*row["entries"], row["chip"], row["btn"]):
            w.destroy()
        self.bed_rows.remove(row)
        self.layout_bed_rows()

    def layout_bed_rows(self):
        for i, row in enumerate(self.bed_rows, start=1):
            for c, e in enumerate(row["entries"]):
                e.grid(row=i, column=c, padx=4, pady=2, sticky="w")
            row["chip"].grid(row=i, column=6, padx=4, sticky="w")
            row["btn"].grid(row=i, column=7, padx=4)

    def set_beds(self, rows):
        for row in list(self.bed_rows):
            self.remove_bed_row(row)
        for r in rows:
            self.add_bed_row(r)

    def random_beds(self):
        try:
            seed = int(float(self.set_entries["seed"].get()))
        except ValueError:
            seed = 42
        self.set_beds(random_bed_rows(10, max(seed, 0)))

    def get_bed_rows(self):
        return [tuple(e.get() for e in r["entries"]) for r in self.bed_rows]

    # ---- run ----
    def run_route(self):
        self.route_msg.config(text="")
        try:
            plan = self.session.plan(self.get_bed_rows(),
                                     {k: e.get() for k, e in self.set_entries.items()})
        except (NotTrainedError, ValueError) as ex:
            self.route_msg.config(text=str(ex))
            return
        self.show_plan(plan)

    def show_plan(self, plan):
        a = plan.anneal
        for row in self.bed_rows:
            row["chip"].config(text=plan.labels.get(row["entries"][0].get().strip(), "—"))
        self.summary.config(
            text=f"Starting distance: {fmt_m(a.start_distance)} m     Best distance: "
                 f"{fmt_m(a.best_distance)} m     Saved: {fmt_m(a.savings_m)} m "
                 f"({fmt_m(a.savings_pct)}%)")
        skipped = ", ".join(b.name for b in plan.skip) or "none"
        self.stops_lbl.config(text="Stops: " + "  →  ".join(stops(a.best_order))
                              + f"      (skipped: {skipped})")
        if HAVE_MPL:
            pal = {"bg": self.plot_bg, "grid": "#cfd3cb"}
            (fig1, cv1), (fig2, cv2) = self.canvases
            plots.draw_route(fig1, plan, pal)
            plots.draw_convergence(fig2, a, pal)
            cv1.draw()
            cv2.draw()
