"""Styled front-end (customtkinter). Optional: delete ui_styled.py, theme.py and icons.py
to go back to the plain UI. All logic comes from core.Session; all colours from theme.py."""
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk

import theme
from icons import icon, photo
from core import (Session, NotTrainedError, FEATURES, PRESETS, train_size, SETTING_FIELDS,
                  EXAMPLE_BEDS, next_bed_name, random_bed_rows)
from annealing import stops, fmt_m

try:                                   # charts need matplotlib (pip install matplotlib)
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import plots
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

UNITS = {"moisture": "%", "temp": "°C", "hours": "hrs"}
RANGE_SUFFIX = {"moisture": "%", "temp": "°C", "hours": "h"}
NAMES = {"moisture": "Soil Moisture", "temp": "Air Temperature", "hours": "Since Watering"}
ICONS = {"moisture": ("drop", theme.ICON_DROP), "temp": ("thermo", theme.ICON_TEMP),
         "hours": ("clock", theme.ICON_CLOCK)}
CHIP_STYLES = [theme.CHIP_HOT, theme.CHIP_FRESH, theme.CHIP_MILD]


def rounded_rect(cv, x0, y0, x1, y1, r, **kw):
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
           x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return cv.create_polygon(pts, smooth=True, **kw)


class StyledApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("light")
        self.title("Greenhouse Watering Robot")
        self.geometry("1000x960")
        self.minsize(900, 700)
        self.configure(fg_color=theme.BG)
        self.session = Session()
        F = theme.FONT
        self.fonts = {
            "title": ctk.CTkFont(F, 22, "bold"),
            "h2": ctk.CTkFont(F, 20, "bold"),
            "card": ctk.CTkFont(F, 16, "bold"),
            "label": ctk.CTkFont(F, 12),
            "bold12": ctk.CTkFont(F, 12, "bold"),
            "small": ctk.CTkFont(F, 11),
            "pill": ctk.CTkFont(F, 10, "bold"),
            "caps": ctk.CTkFont(F, 10, "bold"),
            "mono": ctk.CTkFont(theme.FONT_MONO, 11, "bold"),
            "pct": ctk.CTkFont(F, 15, "bold"),
            "num": ctk.CTkFont(F, 26, "bold"),
            "entry": ctk.CTkFont(F, 20, "bold"),
            "btn": ctk.CTkFont(F, 14, "bold"),
            "tab": ctk.CTkFont(F, 12, "bold"),
        }
        self.icon_refs = []

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.build_header()

        self.panel = ctk.CTkFrame(self, fg_color=theme.PANEL, corner_radius=30)
        self.panel.grid(row=1, column=0, sticky="nsew", padx=24, pady=(0, 24))
        self.panel.grid_columnconfigure(0, weight=1)
        self.panel.grid_rowconfigure(0, weight=1)

        self.page_perceptron = ctk.CTkScrollableFrame(
            self.panel, fg_color="transparent", corner_radius=0,
            scrollbar_button_color="#DDD6C2", scrollbar_button_hover_color="#C9C1AB")
        self.page_route = ctk.CTkScrollableFrame(
            self.panel, fg_color="transparent", corner_radius=0,
            scrollbar_button_color="#DDD6C2", scrollbar_button_hover_color="#C9C1AB")
        self.build_perceptron_page()
        self.build_route_page()
        self.show_page("Perceptron")
        self.draw_result()

    # ================= header =================
    def build_header(self):
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=28, pady=(20, 16))
        head.grid_columnconfigure(1, weight=1)

        badge = ctk.CTkFrame(head, width=54, height=54, corner_radius=16, fg_color=theme.BADGE,
                             border_width=1, border_color=theme.BADGE_EDGE)
        badge.grid(row=0, column=0, padx=(0, 14))
        badge.grid_propagate(False)
        ctk.CTkLabel(badge, text="", image=icon("sprout", 26, theme.SPROUT)
                     ).place(relx=.5, rely=.5, anchor="center")

        txt = ctk.CTkFrame(head, fg_color="transparent")
        txt.grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(txt, text="Greenhouse Watering Robot", font=self.fonts["title"],
                     text_color="white").pack(anchor="w")
        self.model_pill = ctk.CTkLabel(txt, text="●  Model Untrained", font=self.fonts["pill"],
                                       fg_color=theme.WARN_BG, text_color=theme.WARN_TEXT,
                                       corner_radius=9, height=18)
        self.model_pill.pack(anchor="w", pady=(2, 2))
        ctk.CTkLabel(txt, text="Smart watering, one bed at a time", font=self.fonts["label"],
                     text_color=theme.SUBTITLE).pack(anchor="w")

        tabs = ctk.CTkFrame(head, fg_color=theme.TABS_BG, corner_radius=18,
                            border_width=1, border_color=theme.TABS_EDGE)
        tabs.grid(row=0, column=2, sticky="e")
        self.tab_btns = {}
        for name, kind in (("Perceptron", "sun"), ("Route Planner", "map")):
            on, off = icon(kind, 16, "white"), icon(kind, 16, theme.TAB_TEXT)
            b = ctk.CTkButton(tabs, text=name, image=off, compound="left", height=34,
                              corner_radius=13, font=self.fonts["tab"], fg_color="transparent",
                              hover_color=theme.GREEN_HOVER, text_color=theme.TAB_TEXT,
                              command=lambda n=name: self.show_page(n))
            b.pack(side="left", padx=(6, 0 if name == "Perceptron" else 6), pady=6)
            self.tab_btns[name] = (b, on, off)
        ctk.CTkLabel(tabs, text=" 2 ", font=self.fonts["pill"], text_color=theme.TAB_TEXT,
                     fg_color=theme.BG_DEEP, corner_radius=6, height=18
                     ).pack(side="left", padx=(0, 10))

    def show_page(self, name):
        for n, (b, on, off) in self.tab_btns.items():
            sel = n == name
            b.configure(fg_color=theme.GREEN if sel else "transparent",
                        text_color="white" if sel else theme.TAB_TEXT, image=on if sel else off)
        (self.page_route if name == "Perceptron" else self.page_perceptron).grid_forget()
        page = self.page_perceptron if name == "Perceptron" else self.page_route
        page.grid(row=0, column=0, sticky="nsew", padx=10, pady=14)

    # ================= Perceptron page =================
    def card(self, parent, **kw):
        return ctk.CTkFrame(parent, fg_color=theme.CARD, corner_radius=24, border_width=1,
                            border_color=theme.LINE, **kw)

    def build_perceptron_page(self):
        pg = self.page_perceptron
        self.build_train_card(pg)
        self.build_eval_card(pg)
        self.build_predict_card(pg)

    # ---------- card 1: train ----------
    def build_train_card(self, pg):
        card = self.card(pg)
        card.pack(fill="x", padx=8, pady=(0, 16))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=24, pady=22)

        top = ctk.CTkFrame(inner, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkButton(top, text="Train & Test", image=icon("play", 18, "white"), compound="left",
                      width=150, height=54, corner_radius=17, font=self.fonts["btn"],
                      fg_color=theme.GREEN, hover_color=theme.GREEN_HOVER, text_color="white",
                      command=self.train_and_test).pack(side="left")
        info = ctk.CTkFrame(top, fg_color="transparent")
        info.pack(side="left", padx=18)
        row = ctk.CTkFrame(info, fg_color="transparent")
        row.pack(anchor="w")
        ctk.CTkLabel(row, text="Perceptron Classifier", font=self.fonts["card"],
                     text_color=theme.INK).pack(side="left")
        self.state_pill = ctk.CTkLabel(row, text="Untrained", font=self.fonts["pill"],
                                       fg_color=theme.GRAY_BG, text_color=theme.GRAY_TEXT,
                                       corner_radius=8, height=18)
        self.state_pill.pack(side="left", padx=(8, 0))
        ctk.CTkLabel(info, text=f"Train on {train_size()} labeled greenhouse sensor samples, "
                                "then test on the held-out file",
                     font=self.fonts["label"], text_color=theme.MUTED).pack(anchor="w", pady=(2, 0))
        self.random_start = ctk.CTkSwitch(info, text="Random start", font=self.fonts["label"],
                                          text_color=theme.MUTED, progress_color=theme.GREEN,
                                          switch_width=34, switch_height=17)
        self.random_start.pack(anchor="w", pady=(6, 0))

        meter = ctk.CTkFrame(inner, fg_color="transparent")
        meter.pack(fill="x", pady=(20, 0))
        meter.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(meter, text="TEST ACCURACY", font=self.fonts["caps"], text_color=theme.MUTED
                     ).grid(row=0, column=0, sticky="w")
        self.acc_label = ctk.CTkLabel(meter, text="—", font=self.fonts["pct"], text_color=theme.MUTED)
        self.acc_label.grid(row=0, column=1, sticky="e")
        self.bar = ctk.CTkProgressBar(meter, height=14, corner_radius=7, fg_color=theme.LINE,
                                      progress_color=theme.GREEN)
        self.bar.set(0)
        self.bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 5))
        self.hint = ctk.CTkLabel(meter, text='Click "Train & Test" to optimize weights',
                                 font=self.fonts["small"], text_color=theme.MUTED)
        self.hint.grid(row=2, column=0, sticky="w")
        self.epochs = ctk.CTkLabel(meter, text="0 epochs", font=self.fonts["mono"],
                                   text_color=theme.MUTED)
        self.epochs.grid(row=2, column=1, sticky="e")
        self.weights_lbl = ctk.CTkLabel(meter, text="weights —", font=self.fonts["mono"],
                                        text_color=theme.MUTED)
        self.weights_lbl.grid(row=3, column=0, columnspan=2, sticky="e", pady=(2, 0))

    # ---------- card: evaluation (confusion matrix, MSE, learning curve) ----------
    def build_eval_card(self, pg):
        card = self.card(pg)
        card.pack(fill="x", padx=8, pady=(0, 16))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=24, pady=22)
        self.title_block(inner, "Model Evaluation",
                         "Measured on the test file, which the model never saw while training."
                         ).pack(anchor="w")
        row = ctk.CTkFrame(inner, fg_color="transparent")
        row.pack(fill="x", pady=(16, 0))
        row.grid_columnconfigure((0, 1), weight=1, uniform="ev")

        # confusion matrix (Water is the positive class)
        left = ctk.CTkFrame(row, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_columnconfigure((1, 2), weight=1, uniform="cm")
        ctk.CTkLabel(left, text="CONFUSION MATRIX", font=self.fonts["caps"], text_color=theme.MUTED
                     ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        for c, h in ((1, "Predicted Water"), (2, "Predicted Skip")):
            ctk.CTkLabel(left, text=h, font=self.fonts["small"], text_color=theme.MUTED
                         ).grid(row=1, column=c)
        for r_, h in ((2, "Actual\nWater"), (3, "Actual\nSkip")):
            ctk.CTkLabel(left, text=h, font=self.fonts["small"], text_color=theme.MUTED,
                         justify="right").grid(row=r_, column=0, padx=(0, 8))
        self.cm = {}
        for key, (r_, c, cap, good) in {
                "tp": (2, 1, "True positive", True), "fn": (2, 2, "False negative", False),
                "fp": (3, 1, "False positive", False), "tn": (3, 2, "True negative", True)}.items():
            bg, fg = (theme.OK_BG, theme.OK_TEXT) if good else (theme.ERROR_BG, theme.ERROR)
            tile = ctk.CTkFrame(left, fg_color=bg, corner_radius=16, height=92)
            tile.grid(row=r_, column=c, sticky="nsew", padx=4, pady=4)
            tile.pack_propagate(False)
            v = ctk.CTkLabel(tile, text="—", font=self.fonts["num"], text_color=fg)
            v.pack(pady=(14, 0))
            ctk.CTkLabel(tile, text=cap, font=self.fonts["small"], text_color=fg).pack()
            self.cm[key] = v

        # numbers derived from it
        right = ctk.CTkFrame(row, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        right.grid_columnconfigure((0, 1), weight=1, uniform="st")
        ctk.CTkLabel(right, text="SCORES", font=self.fonts["caps"], text_color=theme.MUTED
                     ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.ev_vals = {}
        items = [("accuracy", "Accuracy"), ("mse", "Test MSE"), ("precision", "Precision"),
                 ("recall", "Recall"), ("f1", "F1 score"), ("train_mse", "Train MSE")]
        for i, (key, title) in enumerate(items):
            t = ctk.CTkFrame(right, fg_color=theme.SUB, corner_radius=16, border_width=1,
                             border_color=theme.LINE)
            t.grid(row=1 + i // 2, column=i % 2, sticky="nsew", padx=4, pady=4)
            ctk.CTkLabel(t, text=title.upper(), font=self.fonts["caps"], text_color=theme.MUTED
                         ).pack(anchor="w", padx=14, pady=(10, 0))
            v = ctk.CTkLabel(t, text="—", font=self.fonts["h2"], text_color=theme.INK)
            v.pack(anchor="w", padx=14, pady=(0, 10))
            self.ev_vals[key] = v
        ctk.CTkLabel(inner, text="MSE = average of (true − predicted)².  With labels of +1 and −1 every "
                                 "mistake costs 4, so MSE = 4 × error rate.", font=self.fonts["small"],
                     text_color=theme.MUTED).pack(anchor="w", pady=(10, 0))

        holder = ctk.CTkFrame(inner, fg_color=theme.CARD, corner_radius=18, border_width=1,
                              border_color=theme.LINE)
        holder.pack(fill="x", pady=(14, 0))
        self.curve = None
        if HAVE_MPL:
            fig = plots.new_figure(self.plot_palette, (8.6, 3.2))
            cv = FigureCanvasTkAgg(fig, master=holder)
            cv.get_tk_widget().configure(bg=theme.CARD, highlightthickness=0, height=300)
            cv.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
            self.curve = (fig, cv)
        else:
            ctk.CTkLabel(holder, text="The learning curve needs matplotlib:  pip install matplotlib",
                         font=self.fonts["label"], text_color=theme.MUTED, height=80).pack()

    def show_eval(self, r):
        c = r.test_confusion
        for key in ("tp", "fn", "fp", "tn"):
            self.cm[key].configure(text=str(getattr(c, key)))
        vals = {"accuracy": f"{c.accuracy*100:.1f}%", "mse": f"{r.test_mse:.3f}",
                "precision": f"{c.precision*100:.1f}%", "recall": f"{c.recall*100:.1f}%",
                "f1": f"{c.f1*100:.1f}%", "train_mse": f"{r.train_mse:.3f}"}
        for key, text in vals.items():
            self.ev_vals[key].configure(text=text)
        if self.curve:
            fig, cv = self.curve
            plots.draw_learning_curve(fig, r.history, r.best_epoch, self.plot_palette)
            cv.draw()

    # ---------- card 2: predict ----------
    def build_predict_card(self, pg):
        card = self.card(pg)
        card.pack(fill="x", padx=8, pady=(0, 8))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=24, pady=22)

        hdr = ctk.CTkFrame(inner, fg_color="transparent")
        hdr.pack(fill="x")
        hdr.grid_columnconfigure(0, weight=1)
        left = ctk.CTkFrame(hdr, fg_color="transparent")
        left.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(left, text="Predict One Bed", font=self.fonts["h2"],
                     text_color=theme.INK).pack(anchor="w")
        ctk.CTkLabel(left, text="Adjust the three sensor readings or select a\ngreenhouse preset to test",
                     font=self.fonts["label"], text_color=theme.MUTED, justify="left"
                     ).pack(anchor="w", pady=(2, 0))
        right = ctk.CTkFrame(hdr, fg_color="transparent")
        right.grid(row=0, column=1, sticky="ne")
        ctk.CTkLabel(right, text="Presets:", font=self.fonts["small"],
                     text_color=theme.MUTED).pack(side="left", padx=(0, 8))
        for (name, vals), (bg, edge, fg) in zip(PRESETS.items(), CHIP_STYLES):
            ctk.CTkButton(right, text=name, width=10, height=26, corner_radius=13,
                          font=self.fonts["pill"], fg_color=bg, border_width=1, border_color=edge,
                          text_color=fg, hover_color=edge, command=lambda v=vals: self.apply_preset(v)
                          ).pack(side="left", padx=(0, 6))

        ctk.CTkFrame(inner, height=1, fg_color=theme.LINE).pack(fill="x", pady=18)

        # three sensor sub-cards
        row = ctk.CTkFrame(inner, fg_color="transparent")
        row.pack(fill="x")
        self.entries, self.sliders, self.boxes = {}, {}, {}
        for i, (key, _label, _unit, lo, hi, default) in enumerate(FEATURES):
            row.grid_columnconfigure(i, weight=1, uniform="sensor")
            sub = ctk.CTkFrame(row, fg_color=theme.SUB, corner_radius=18, border_width=1,
                               border_color=theme.LINE)
            sub.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 7, 0 if i == 2 else 7))
            hd = ctk.CTkFrame(sub, fg_color="transparent")
            hd.pack(fill="x", padx=16, pady=(14, 0))
            kind, col = ICONS[key]
            ctk.CTkLabel(hd, text=" " + NAMES[key], image=icon(kind, 16, col), compound="left",
                         font=self.fonts["bold12"], text_color=theme.INK).pack(side="left")
            ctk.CTkLabel(hd, text=f"{lo}–{hi}{RANGE_SUFFIX[key]}", font=self.fonts["mono"],
                         text_color=theme.MUTED).pack(side="right")

            box = ctk.CTkFrame(sub, fg_color="white", corner_radius=14, border_width=1,
                               border_color=theme.LINE, height=50)
            box.pack(fill="x", padx=16, pady=(10, 4))
            box.pack_propagate(False)
            ctk.CTkLabel(box, text=UNITS[key], font=self.fonts["label"], text_color=theme.MUTED
                         ).pack(side="right", padx=(0, 14))
            e = ctk.CTkEntry(box, border_width=0, fg_color="white", text_color=theme.INK,
                             font=self.fonts["entry"], width=60)
            e.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=2)
            e.insert(0, f"{default:g}")
            e.bind("<KeyRelease>", lambda _ev, k=key: self.on_type(k))
            e.bind("<Return>", lambda _ev: self.predict())

            s = ctk.CTkSlider(sub, from_=lo, to=hi, number_of_steps=int(hi - lo),
                              progress_color=theme.GREEN, button_color=theme.GREEN,
                              button_hover_color=theme.GREEN_HOVER, fg_color=theme.LINE,
                              command=lambda v, k=key: self.on_slide(k, v))
            s.set(default)
            s.pack(fill="x", padx=14, pady=(6, 16))
            self.entries[key], self.sliders[key], self.boxes[key] = e, s, box

        ctk.CTkButton(inner, text="Run Bed Prediction", image=icon("drop", 18, "white"),
                      compound="left", width=260, height=48, corner_radius=24,
                      font=self.fonts["btn"], fg_color=theme.BLUE, hover_color=theme.BLUE_HOVER,
                      text_color="white", command=self.predict).pack(pady=(20, 0))

        # result area (dashed placeholder -> coloured result)
        self.rstate = {"kind": None, "text": "", "sub": ""}
        self.result_cv = tk.Canvas(inner, height=132, bg=theme.CARD, highlightthickness=0)
        self.result_cv.pack(fill="x", pady=(20, 0))
        self.result_cv.bind("<Configure>", lambda _e: self.draw_result())
        self.idle_icon = photo("drop", 26, "#B9B29B")

    # ---------- input sync ----------
    def on_slide(self, key, value):
        e = self.entries[key]
        e.delete(0, "end")
        e.insert(0, f"{value:.0f}")
        self.boxes[key].configure(border_color=theme.LINE)

    def on_type(self, key):
        lo, hi = next((f[3], f[4]) for f in FEATURES if f[0] == key)
        try:
            v = float(self.entries[key].get().strip())
            ok = lo <= v <= hi
        except ValueError:
            ok = False
        self.boxes[key].configure(border_color=theme.LINE if ok else theme.ERROR)
        if ok:
            self.sliders[key].set(v)

    def apply_preset(self, vals):
        for (key, *_), v in zip(FEATURES, vals):
            self.sliders[key].set(v)
            self.entries[key].delete(0, "end")
            self.entries[key].insert(0, f"{v:g}")
            self.boxes[key].configure(border_color=theme.LINE)

    # ================= Route Planner page (Part 2) =================
    @property
    def plot_palette(self):
        return dict(bg=theme.CARD, text=theme.INK, muted=theme.MUTED, grid=theme.LINE,
                    edge=theme.LINE, route=theme.BLUE, water=theme.GREEN, skip="#7A8268",
                    dock=theme.INK, current="#E0903A", best=theme.GREEN)

    def build_route_page(self):
        pg = self.page_route
        self.build_settings_card(pg)
        self.build_beds_card(pg)
        self.build_results_card(pg)

    def title_block(self, parent, title, subtitle):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        ctk.CTkLabel(box, text=title, font=self.fonts["h2"], text_color=theme.INK).pack(anchor="w")
        ctk.CTkLabel(box, text=subtitle, font=self.fonts["label"], text_color=theme.MUTED,
                     justify="left").pack(anchor="w", pady=(2, 0))
        return box

    def small_chip(self, parent, text, command):
        bg, edge, fg = theme.CHIP_MILD
        return ctk.CTkButton(parent, text=text, width=10, height=28, corner_radius=14,
                             font=self.fonts["pill"], fg_color=bg, border_width=1, border_color=edge,
                             text_color=fg, hover_color=edge, command=command)

    # ---------- card 1: search settings ----------
    def build_settings_card(self, pg):
        card = self.card(pg)
        card.pack(fill="x", padx=8, pady=(0, 16))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=24, pady=22)
        self.title_block(inner, "Search Settings",
                         "Simulated annealing looks for a short route from the dock through every bed\n"
                         "predicted to need water, and back to the dock.").pack(anchor="w")

        row = ctk.CTkFrame(inner, fg_color="transparent")
        row.pack(fill="x", pady=(16, 0))
        self.set_entries, self.set_boxes = {}, {}
        n = len(SETTING_FIELDS)
        for i, (key, label, hint, default) in enumerate(SETTING_FIELDS):
            row.grid_columnconfigure(i, weight=1, uniform="setting")
            sub = ctk.CTkFrame(row, fg_color=theme.SUB, corner_radius=18, border_width=1,
                               border_color=theme.LINE)
            sub.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == n - 1 else 6))
            ctk.CTkLabel(sub, text=label, font=self.fonts["bold12"], text_color=theme.INK
                         ).pack(anchor="w", padx=16, pady=(14, 0))
            ctk.CTkLabel(sub, text=hint, font=self.fonts["mono"], text_color=theme.MUTED
                         ).pack(anchor="w", padx=16)
            box = ctk.CTkFrame(sub, fg_color="white", corner_radius=14, border_width=1,
                               border_color=theme.LINE, height=48)
            box.pack(fill="x", padx=16, pady=(8, 16))
            box.pack_propagate(False)
            e = ctk.CTkEntry(box, border_width=0, fg_color="white", text_color=theme.INK,
                             font=self.fonts["entry"], width=60)
            e.pack(fill="both", expand=True, padx=(10, 10), pady=2)
            e.insert(0, default)
            e.bind("<Return>", lambda _ev: self.run_route())
            e.bind("<KeyRelease>", lambda _ev, b=box: b.configure(border_color=theme.LINE))
            self.set_entries[key], self.set_boxes[key] = e, box

        act = ctk.CTkFrame(inner, fg_color="transparent")
        act.pack(fill="x", pady=(18, 0))
        ctk.CTkButton(act, text="Run Simulated Annealing", image=icon("play", 18, "white"),
                      compound="left", width=260, height=48, corner_radius=24, font=self.fonts["btn"],
                      fg_color=theme.GREEN, hover_color=theme.GREEN_HOVER, text_color="white",
                      command=self.run_route).pack(side="left")
        self.route_msg = ctk.CTkLabel(act, text="", font=self.fonts["label"], text_color=theme.ERROR,
                                      wraplength=520, justify="left")
        self.route_msg.pack(side="left", padx=18)

    # ---------- card 2: beds table ----------
    def build_beds_card(self, pg):
        card = self.card(pg)
        card.pack(fill="x", padx=8, pady=(0, 16))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=24, pady=22)
        hdr = ctk.CTkFrame(inner, fg_color="transparent")
        hdr.pack(fill="x")
        hdr.grid_columnconfigure(0, weight=1)
        self.title_block(hdr, "Beds", "The trained perceptron classifies each bed from its three readings.\n"
                         "Beds predicted Water are visited; Skip beds are left out."
                         ).grid(row=0, column=0, sticky="w")
        tools = ctk.CTkFrame(hdr, fg_color="transparent")
        tools.grid(row=0, column=1, sticky="ne")
        self.small_chip(tools, "+ Add bed", self.add_bed_row).pack(side="left", padx=(0, 6))
        self.small_chip(tools, "Random beds", self.random_beds).pack(side="left", padx=(0, 6))
        self.small_chip(tools, "Reset example", lambda: self.set_beds(EXAMPLE_BEDS)).pack(side="left")

        self.table = ctk.CTkFrame(inner, fg_color="transparent")
        self.table.pack(fill="x", pady=(16, 0))
        heads = ["Bed", "x (m)", "y (m)", "Moisture (%)", "Temperature (°C)", "Hours since watering",
                 "Prediction"]
        for c, h in enumerate(heads):
            self.table.grid_columnconfigure(c, weight=1, uniform="bedcol")
            ctk.CTkLabel(self.table, text=h, font=self.fonts["small"], text_color=theme.MUTED
                         ).grid(row=0, column=c, sticky="w", padx=6, pady=(0, 2))
        self.table.grid_columnconfigure(7, weight=0)
        self.bed_rows = []
        self.set_beds(EXAMPLE_BEDS)

    def add_bed_row(self, values=None):
        if not isinstance(values, (tuple, list)):
            values = (next_bed_name([r["entries"][0].get() for r in self.bed_rows]),
                      "5", "5", "32", "28", "48")
        row = {"entries": []}
        for c, v in enumerate(values):
            e = ctk.CTkEntry(self.table, height=36, corner_radius=10, border_width=1,
                             border_color=theme.LINE, fg_color="white", text_color=theme.INK,
                             font=self.fonts["bold12"], width=40, justify="left" if c == 0 else "center")
            e.insert(0, v)
            e.bind("<KeyRelease>", lambda _ev, r=row: self.reset_chip(r))
            row["entries"].append(e)
        row["chip"] = ctk.CTkLabel(self.table, text="—", font=self.fonts["pill"], height=24,
                                   fg_color=theme.GRAY_BG, text_color=theme.GRAY_TEXT, corner_radius=9)
        row["btn"] = ctk.CTkButton(self.table, text="", image=icon("x", 14, theme.MUTED), width=32,
                                   height=32, corner_radius=16, fg_color="transparent",
                                   hover_color=theme.ERROR_BG, command=lambda r=row: self.remove_bed_row(r))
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
                e.grid(row=i, column=c, sticky="ew", padx=6, pady=3)
            row["chip"].grid(row=i, column=6, sticky="w", padx=6)
            row["btn"].grid(row=i, column=7, padx=(2, 0))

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

    def reset_chip(self, row):
        row["chip"].configure(text="—", fg_color=theme.GRAY_BG, text_color=theme.GRAY_TEXT)

    # ---------- card 3: results ----------
    def build_results_card(self, pg):
        card = self.card(pg)
        card.pack(fill="x", padx=8, pady=(0, 8))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=24, pady=22)
        self.title_block(inner, "Route Results", "Best route found, how much shorter it is, and how the search converged."
                         ).pack(anchor="w")
        self.results_hint = ctk.CTkLabel(inner, text="Run the simulated annealing to see the route.",
                                         font=self.fonts["label"], text_color=theme.MUTED)
        self.results_hint.pack(anchor="w", pady=(18, 4))

        self.results = ctk.CTkFrame(inner, fg_color="transparent")     # packed after the first run
        tiles = ctk.CTkFrame(self.results, fg_color="transparent")
        tiles.pack(fill="x")
        self.stat_vals = []
        for i, title in enumerate(["STARTING DISTANCE", "BEST DISTANCE", "SAVED (M)", "SAVED (%)"]):
            tiles.grid_columnconfigure(i, weight=1, uniform="stat")
            t = ctk.CTkFrame(tiles, fg_color=theme.SUB, corner_radius=18, border_width=1,
                             border_color=theme.LINE)
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))
            ctk.CTkLabel(t, text=title, font=self.fonts["caps"], text_color=theme.MUTED
                         ).pack(anchor="w", padx=16, pady=(14, 0))
            v = ctk.CTkLabel(t, text="—", font=self.fonts["h2"],
                             text_color=theme.GREEN if i >= 2 else theme.INK)
            v.pack(anchor="w", padx=16, pady=(0, 14))
            self.stat_vals.append(v)

        ctk.CTkLabel(self.results, text="STOPS IN ORDER", font=self.fonts["caps"],
                     text_color=theme.MUTED).pack(anchor="w", pady=(18, 2))
        self.stops_lbl = ctk.CTkLabel(self.results, text="", font=self.fonts["card"],
                                      text_color=theme.INK, wraplength=820, justify="left")
        self.stops_lbl.pack(anchor="w")
        self.skip_lbl = ctk.CTkLabel(self.results, text="", font=self.fonts["small"],
                                     text_color=theme.MUTED)
        self.skip_lbl.pack(anchor="w", pady=(2, 0))

        charts = ctk.CTkFrame(self.results, fg_color="transparent")
        charts.pack(fill="x", pady=(16, 0))
        charts.grid_columnconfigure((0, 1), weight=1, uniform="chart")
        self.canvases = []
        for i in range(2):
            holder = ctk.CTkFrame(charts, fg_color=theme.CARD, corner_radius=18, border_width=1,
                                  border_color=theme.LINE)
            holder.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == 1 else 6))
            if HAVE_MPL:
                fig = plots.new_figure(self.plot_palette, (4.4, 4.4))
                cv = FigureCanvasTkAgg(fig, master=holder)
                cv.get_tk_widget().configure(bg=theme.CARD, highlightthickness=0, height=420)
                cv.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
                self.canvases.append((fig, cv))
            else:
                ctk.CTkLabel(holder, text="Charts need matplotlib:\npip install matplotlib",
                             font=self.fonts["label"], text_color=theme.MUTED, height=200).pack(pady=40)

    def run_route(self):
        self.route_msg.configure(text="")
        try:
            plan = self.session.plan(self.get_bed_rows(),
                                     {k: e.get() for k, e in self.set_entries.items()})
        except (NotTrainedError, ValueError) as ex:
            self.route_msg.configure(text=str(ex))
            return
        self.show_plan(plan)

    def show_plan(self, plan):
        a = plan.anneal
        for row in self.bed_rows:
            label = plan.labels.get(row["entries"][0].get().strip())
            if label == "Water":
                row["chip"].configure(text="Water", fg_color=theme.WATER_BG, text_color=theme.WATER)
            elif label == "Skip":
                row["chip"].configure(text="Skip", fg_color=theme.GRAY_BG, text_color=theme.GRAY_TEXT)
        vals = [f"{fmt_m(a.start_distance)} m", f"{fmt_m(a.best_distance)} m",
                f"{fmt_m(a.savings_m)} m", f"{fmt_m(a.savings_pct)}%"]
        for lbl, v in zip(self.stat_vals, vals):
            lbl.configure(text=v)
        self.stops_lbl.configure(text="  →  ".join(stops(a.best_order)))
        skipped = ", ".join(b.name for b in plan.skip) or "none"
        self.skip_lbl.configure(text=f"{len(plan.water)} bed(s) watered   ·   skipped: {skipped}")
        if HAVE_MPL:
            (fig1, cv1), (fig2, cv2) = self.canvases
            plots.draw_route(fig1, plan, self.plot_palette)
            plots.draw_convergence(fig2, a, self.plot_palette)
            cv1.draw()
            cv2.draw()
        self.results_hint.pack_forget()
        if not self.results.winfo_ismapped():
            self.results.pack(fill="x", pady=(12, 0))

    # ================= actions =================
    def train_and_test(self):
        test_path = None
        if not self.session.has_default_test_file():
            test_path = filedialog.askopenfilename(title="Select greenhouse_test.csv",
                                                   filetypes=[("CSV", "*.csv")])
            if not test_path:
                return
        try:
            r = self.session.train_and_test(test_path, bool(self.random_start.get()))
        except Exception as ex:
            messagebox.showerror("Data error", str(ex))
            return
        self.model_pill.configure(text="●  Model Trained", fg_color=theme.OK_BG,
                                  text_color=theme.OK_TEXT)
        self.state_pill.configure(text="Trained", fg_color=theme.OK_BG, text_color=theme.OK_TEXT)
        self.hint.configure(text=f"Weights optimized  ·  train accuracy {r.train_acc*100:.1f}%")
        start = "zero start" if r.init_seed is None else f"random start #{r.init_seed}"
        self.epochs.configure(text=f"{r.epochs} epochs  ·  kept epoch {r.best_epoch}  ·  {start}")
        w = r.weights
        self.weights_lbl.configure(
            text=f"weights  moisture {w[0]:+.2f} · temp {w[1]:+.2f} · hours {w[2]:+.2f} · bias {r.bias:+.2f}")
        self.acc_label.configure(text_color=theme.INK)
        self.animate_bar(r.test_acc)
        self.show_eval(r)

    def animate_bar(self, target, step=0, steps=24):
        t = step / steps
        v = target * (1 - (1 - t) ** 3)      # ease-out
        self.bar.set(v)
        self.acc_label.configure(text=f"{v*100:.1f}%")
        if step < steps:
            self.after(18, lambda: self.animate_bar(target, step + 1, steps))

    def set_result(self, kind, text, sub):
        self.rstate = {"kind": kind, "text": text, "sub": sub}
        self.draw_result()

    def predict(self):
        try:
            vals = [float(self.entries[k].get().strip()) for k, *_ in FEATURES]
        except ValueError:
            self.set_result("error", "Enter 3 numbers", "Fill all three boxes with numbers.")
            return
        try:
            out = self.session.predict(*vals)
        except NotTrainedError as ex:
            self.set_result("error", "Train first", str(ex))
            return
        except ValueError as ex:
            self.set_result("error", "Out of range", str(ex))
            return
        if out == "Water":
            self.set_result("water", "WATER", "This bed needs watering.")
        else:
            self.set_result("skip", "SKIP", "No watering needed right now.")

    # ================= drawing =================
    def draw_result(self):
        cv = self.result_cv
        cv.delete("all")
        w, h = max(cv.winfo_width(), 200), max(cv.winfo_height(), 100)
        kind = self.rstate["kind"]
        palette = {"water": (theme.WATER_BG, theme.WATER, theme.WATER),
                   "skip": (theme.SKIP_BG, theme.SKIP, theme.SKIP),
                   "error": (theme.ERROR_BG, theme.ERROR, theme.ERROR)}
        if kind is None:
            rounded_rect(cv, 2, 2, w - 2, h - 2, 22, fill=theme.SUB, outline=theme.IDLE_EDGE,
                         width=2, dash=(7, 5))
            cv.create_image(w / 2, h / 2 - 26, image=self.idle_icon)
            cv.create_text(w / 2, h / 2 + 8, text="Awaiting prediction",
                           font=(theme.FONT, 13, "bold"), fill=theme.MUTED)
            cv.create_text(w / 2, h / 2 + 30, text="Enter readings and run the bed prediction",
                           font=(theme.FONT, 10), fill=theme.MUTED)
        else:
            bg, edge, fg = palette[kind]
            rounded_rect(cv, 2, 2, w - 2, h - 2, 22, fill=bg, outline=edge, width=2)
            big = kind != "error"
            cv.create_text(w / 2, h / 2 - 14, text=self.rstate["text"],
                           font=(theme.FONT, 36 if big else 24, "bold"), fill=fg)
            cv.create_text(w / 2, h / 2 + 30, text=self.rstate["sub"],
                           font=(theme.FONT, 12), fill=theme.MUTED)
