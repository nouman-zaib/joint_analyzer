import tkinter as tk
from tkinter import ttk, font
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import threading
import datetime
import warnings
warnings.filterwarnings("ignore")


BG_DARK     = "#1a1a2e"
BG_CARD     = "#16213e"
BG_INPUT    = "#0f3460"
ACCENT      = "#00d4aa"
ACCENT2     = "#4fc3f7"
RED_ACC     = "#e74c3c"
GREEN_ACC   = "#2ecc71"
TEXT_PRI    = "#ffffff"
TEXT_SEC    = "#a0aec0"
TEXT_MUT    = "#718096"
BORDER      = "#2d3748"
SLIDER_TRK  = "#2d3748"
NORMAL_BG   = "#1a3a2a"
NORMAL_FG   = "#2ecc71"
ABNORMAL_BG = "#3a1a1a"
ABNORMAL_FG = "#e74c3c"


DATA = {
    'knee_angle':      [160,155,170,162,158,165,157,168,161,163,
                        159,166,164,156,167,153,169,158,160,154,
                        120,115,110,125,118,112,122,108,116,126,
                        113,119,107,124,117,109,121,114,127,111,
                        150,148,145,152,147,130,133,128,135,132],
    'hip_angle':       [130,125,135,132,128,133,127,134,131,129,
                        130,133,131,126,134,124,135,129,130,125,
                        100, 92, 90,104, 97, 91,101, 88, 95,105,
                         92, 98, 87,103, 96, 89,100, 93,106, 90,
                        120,118,116,122,117,108,110,106,112,109],
    'range_of_motion': [62,58,65,60,63,64,61,66,59,62,
                        63,64,61,60,65,57,66,62,63,58,
                        32,28,25,35,30,27,33,24,29,36,
                        27,31,23,34,30,25,32,28,37,26,
                        48,46,44,50,45,38,40,36,42,39],
    'step_frequency':  [118,115,120,117,116,119,114,121,118,116,
                        117,120,115,113,119,112,122,116,118,114,
                         88, 85, 82, 91, 87, 83, 89, 80, 86, 92,
                         84, 88, 79, 90, 87, 81, 89, 85, 93, 82,
                        108,106,104,110,105, 95, 97, 93, 99, 96],
    'gait_symmetry':   [95,93,96,94,92,95,91,97,93,94,
                        92,96,93,90,95,89,97,92,94,90,
                        72,70,68,74,71,69,73,66,70,75,
                        69,72,65,74,71,67,73,70,76,68,
                        84,83,81,85,82,77,78,76,79,77],
    'label':           [0,0,0,0,0,0,0,0,0,0,
                        0,0,0,0,0,0,0,0,0,0,
                        1,1,1,1,1,1,1,1,1,1,
                        1,1,1,1,1,1,1,1,1,1,
                        0,0,0,0,0,1,1,1,1,1]
}

FEATURES    = ['knee_angle','hip_angle','range_of_motion','step_frequency','gait_symmetry']
FEAT_LABELS = ['Knee angle','Hip angle','Range of motion','Step freq.','Gait symmetry']


def train_model():
    df = pd.DataFrame(DATA)
    X  = df[FEATURES]
    y  = df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    return clf, round(acc * 100, 1)


class JointHealthApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Joint Health Analyzer")
        self.root.geometry("1150x800")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(True, True)

        self.model, self.accuracy = train_model()
        self.pred_count = 0
        self.history    = []
        self.feat_imp   = self.model.feature_importances_

        self.f_small = font.Font(family="Segoe UI", size=8)
        self.f_med   = font.Font(family="Segoe UI", size=10, weight="bold")
        self.f_mono  = font.Font(family="Courier New", size=8)

        self._build_header()
        self._build_metrics()
        self._build_body()

   
    def _build_header(self):
        hdr = tk.Frame(self.root, bg=BG_DARK, pady=8)
        hdr.pack(fill="x", padx=16, pady=(10, 0))
        tk.Label(hdr, text="🦴  Joint Health Analyzer",
                 bg=BG_DARK, fg=ACCENT,
                 font=("Segoe UI", 14, "bold")).pack(side="left")
        tk.Label(hdr, text="Analyzer Tool",
                 bg=BG_DARK, fg=TEXT_SEC,
                 font=("Segoe UI", 9)).pack(side="left", padx=14)

   
    def _build_metrics(self):
        bar = tk.Frame(self.root, bg=BG_CARD, pady=10)
        bar.pack(fill="x", padx=16, pady=(4, 0))

        entries = [
            ("DATASET SIZE", "50",              "training samples"),
            ("ACCURACY",     f"{self.accuracy}%","on test split"),
            ("PREDICTIONS",  "0",               "this session"),
            ("MODEL",        "RF",              "Random Forest"),
        ]
        self.lbl_preds = None
        for i, (title, val, sub) in enumerate(entries):
            col = tk.Frame(bar, bg=BG_CARD, padx=24)
            col.pack(side="left")
            tk.Label(col, text=title, bg=BG_CARD, fg=TEXT_MUT,
                     font=("Segoe UI", 7, "bold")).pack(anchor="w")
            lv = tk.Label(col, text=val, bg=BG_CARD, fg=TEXT_PRI,
                          font=("Segoe UI", 16, "bold"))
            lv.pack(anchor="w")
            tk.Label(col, text=sub, bg=BG_CARD, fg=TEXT_SEC,
                     font=("Segoe UI", 8)).pack(anchor="w")
            if i == 2:
                self.lbl_preds = lv
            if i < 3:
                tk.Frame(bar, bg=BORDER, width=1).pack(
                    side="left", fill="y", pady=6)


    def _build_body(self):
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(fill="both", expand=True, padx=16, pady=10)

        
        self.left = tk.Frame(body, bg=BG_DARK, width=390)
        self.left.pack(side="left", fill="y", padx=(0, 8))
        self.left.pack_propagate(False)          

       
        self.right = tk.Frame(body, bg=BG_DARK)
        self.right.pack(side="left", fill="both", expand=True)

        self._build_inputs()
        self._build_dataset_table()
        self._build_ai_analysis()
        self._build_feat_importance()
        self._build_history()

   
    def _build_inputs(self):
        card = self._card(self.left, "⬡  INPUT PARAMETERS")
        card.pack(fill="x", pady=(0, 8))

        params = [
            ("Knee angle (°)",            "knee", 80,  180, 155),
            ("Hip angle (°)",             "hip",  60,  160, 125),
            ("Range of motion (°)",       "rom",  10,   90,  48),
            ("Step frequency (steps/min)","step", 60,  160, 110),
            ("Gait symmetry (%)",         "sym",  50,  100,  88),
        ]
        self.slider_vars   = {}
        self.slider_labels = {}

        for name, key, lo, hi, default in params:
            row = tk.Frame(card, bg=BG_CARD)
            row.pack(fill="x", padx=10, pady=3)

            tk.Label(row, text=name, bg=BG_CARD, fg=TEXT_SEC,
                     font=("Segoe UI", 8), width=24, anchor="w").pack(side="left")

            val_lbl = tk.Label(row, text=str(default), bg=BG_CARD,
                               fg=TEXT_PRI, font=("Segoe UI", 8, "bold"), width=4)
            val_lbl.pack(side="right")

            var = tk.IntVar(value=default)
            self.slider_vars[key]   = var
            self.slider_labels[key] = val_lbl

            sl = tk.Scale(row, from_=lo, to=hi, orient="horizontal",
                          variable=var, showvalue=False,
                          bg=BG_CARD, fg=ACCENT2, troughcolor=SLIDER_TRK,
                          activebackground=ACCENT, highlightthickness=0,
                          bd=0, sliderlength=14, length=170)
            sl.pack(side="left", padx=4)

            def make_cb(v=var, l=val_lbl):
                return lambda *_: l.config(text=str(v.get()))
            cb = make_cb()
            sl.bind("<Motion>",          cb)
            sl.bind("<ButtonRelease-1>", cb)

        
        self.analyze_btn = tk.Button(
            card, text="▷  Analyze joint",
            command=self._run_prediction,
            bg=BG_INPUT, fg=ACCENT, font=("Segoe UI", 10, "bold"),
            relief="flat", bd=0, pady=8, cursor="hand2",
            activebackground=ACCENT, activeforeground=BG_DARK)
        self.analyze_btn.pack(fill="x", padx=10, pady=(10, 4))

       
        self.result_frame = tk.Frame(card, bg=NORMAL_BG)
        self.result_icon  = tk.Label(self.result_frame, text="", bg=NORMAL_BG,
                                     fg=NORMAL_FG, font=("Segoe UI", 10, "bold"))
        self.result_title = tk.Label(self.result_frame, text="", bg=NORMAL_BG,
                                     fg=NORMAL_FG, font=("Segoe UI", 9, "bold"))
        self.result_sub   = tk.Label(self.result_frame, text="", bg=NORMAL_BG,
                                     fg=NORMAL_FG, font=("Segoe UI", 8),
                                     wraplength=340, justify="left")
        self.conf_canvas  = tk.Canvas(self.result_frame, height=6,
                                      bg=BORDER, highlightthickness=0)
        self.result_conf  = tk.Label(self.result_frame, text="", bg=NORMAL_BG,
                                     fg=NORMAL_FG, font=("Segoe UI", 8))
        for w in (self.result_icon, self.result_title,
                  self.result_sub, self.conf_canvas, self.result_conf):
            w.pack(anchor="w", padx=12,
                   pady=(6, 0) if w is self.result_icon else
                        (0, 6) if w is self.result_conf  else 2)

   
    def _build_dataset_table(self):
        card = self._card(self.left, "☰  TRAINING DATASET (SAMPLE)")
        card.pack(fill="both", expand=True)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("D.Treeview",
                        background=BG_CARD, foreground=TEXT_SEC,
                        fieldbackground=BG_CARD, rowheight=19,
                        font=("Courier New", 8))
        style.configure("D.Treeview.Heading",
                        background=BG_INPUT, foreground=ACCENT2,
                        font=("Segoe UI", 8, "bold"), relief="flat")
        style.map("D.Treeview", background=[("selected", BG_INPUT)])

        cols   = ("KNEE°", "HIP°", "ROM°", "STEP/M", "SYM%", "LABEL")
        widths = [52, 46, 46, 56, 46, 66]
        tv = ttk.Treeview(card, columns=cols, show="headings",
                          style="D.Treeview", height=14)
        for c, w in zip(cols, widths):
            tv.heading(c, text=c)
            tv.column(c, width=w, anchor="center", stretch=False)
        tv.tag_configure("normal",   foreground=GREEN_ACC)
        tv.tag_configure("abnormal", foreground=RED_ACC)

        df = pd.DataFrame(DATA)
        for _, row in df.iterrows():
            lbl = "Normal" if row['label'] == 0 else "Abnormal"
            tag = "normal" if row['label'] == 0 else "abnormal"
            tv.insert("", "end",
                      values=(int(row.knee_angle), int(row.hip_angle),
                              int(row.range_of_motion), int(row.step_frequency),
                              int(row.gait_symmetry), lbl),
                      tags=(tag,))

        sb = ttk.Scrollbar(card, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        tv.pack(side="left", fill="both", expand=True, padx=(4,0), pady=4)
        sb.pack(side="left", fill="y", pady=4)

   
    def _build_ai_analysis(self):
        card = self._card(self.right, "◈  AI CLINICAL ANALYSIS")
        card.pack(fill="x", pady=(0, 8))

        self.analysis_text = tk.Text(
            card, height=4, bg=BG_CARD, fg=TEXT_SEC,
            font=("Segoe UI", 8), relief="flat", wrap="word",
            state="disabled", pady=6, padx=10,
            insertbackground=TEXT_PRI, selectbackground=BG_INPUT)
        self.analysis_text.pack(fill="x", padx=6, pady=6)
        self._set_analysis(
            "Enter parameters and click 'Analyze joint' to get a detailed clinical analysis.")

    
    def _build_feat_importance(self):
        card = self._card(self.right, "▦  FEATURE IMPORTANCE")
        card.pack(fill="x", pady=(0, 8))

        self.feat_frame = tk.Frame(card, bg=BG_CARD)
        self.feat_frame.pack(fill="x", padx=10, pady=8)
        self._draw_feat_bars()

    def _draw_feat_bars(self):
        for w in self.feat_frame.winfo_children():
            w.destroy()
        total = self.feat_imp.sum()
        for name, imp in zip(FEAT_LABELS, self.feat_imp):
            pct   = int(imp / total * 100)
            row   = tk.Frame(self.feat_frame, bg=BG_CARD)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=name, bg=BG_CARD, fg=TEXT_SEC,
                     font=("Segoe UI", 8), width=17, anchor="w").pack(side="left")
            track = tk.Canvas(row, height=8, width=200,
                              bg=SLIDER_TRK, highlightthickness=0)
            track.pack(side="left", padx=6)
            track.create_rectangle(0, 0, int(200 * imp / total), 8,
                                   fill=ACCENT2, outline="")
            tk.Label(row, text=f"{pct}%", bg=BG_CARD, fg=ACCENT2,
                     font=("Segoe UI", 8, "bold"), width=4).pack(side="left")

   
    def _build_history(self):
        card = self._card(self.right, "◷  PREDICTION HISTORY")
        card.pack(fill="both", expand=True)

        self.hist_frame = tk.Frame(card, bg=BG_CARD)
        self.hist_frame.pack(fill="both", expand=True, padx=6, pady=6)
        tk.Label(self.hist_frame, text="No predictions yet",
                 bg=BG_CARD, fg=TEXT_MUT,
                 font=("Segoe UI", 8)).pack(pady=12)

    def _refresh_history(self):
        for w in self.hist_frame.winfo_children():
            w.destroy()
        if not self.history:
            tk.Label(self.hist_frame, text="No predictions yet",
                     bg=BG_CARD, fg=TEXT_MUT,
                     font=("Segoe UI", 8)).pack(pady=12)
            return
       
        hdr = tk.Frame(self.hist_frame, bg=BG_CARD)
        hdr.pack(fill="x", pady=(0, 4))
        for txt, w in [("TIME",7),("PARAMETERS",22),("RESULT",10),("CONF",5)]:
            tk.Label(hdr, text=txt, bg=BG_CARD, fg=TEXT_MUT,
                     font=("Segoe UI", 7, "bold"),
                     width=w, anchor="w").pack(side="left")
        tk.Frame(self.hist_frame, bg=BORDER, height=1).pack(fill="x")

        for h in reversed(self.history[-10:]):
            row = tk.Frame(self.hist_frame, bg=BG_CARD)
            row.pack(fill="x", pady=2)
            clr = GREEN_ACC if h['result'] == 0 else RED_ACC
            lbl = "Normal"  if h['result'] == 0 else "Abnormal"
            tk.Label(row, text=h['time'], bg=BG_CARD, fg=TEXT_MUT,
                     font=("Courier New", 8), width=7, anchor="w").pack(side="left")
            tk.Label(row,
                     text=f"K:{h['knee']}° H:{h['hip']}° R:{h['rom']}° S:{h['step']} G:{h['sym']}%",
                     bg=BG_CARD, fg=TEXT_SEC,
                     font=("Courier New", 8), width=30, anchor="w").pack(side="left")
            tk.Label(row, text=lbl, bg=BG_CARD, fg=clr,
                     font=("Segoe UI", 8, "bold"), width=9, anchor="w").pack(side="left")
            tk.Label(row, text=f"{h['conf']}%", bg=BG_CARD, fg=TEXT_MUT,
                     font=("Segoe UI", 8), width=5, anchor="w").pack(side="left")

 
    def _run_prediction(self):
        self.analyze_btn.config(state="disabled", text="⏳  Analyzing...")
        threading.Thread(target=self._do_predict, daemon=True).start()

    def _do_predict(self):
        vals   = {k: v.get() for k, v in self.slider_vars.items()}
        sample = pd.DataFrame([[vals['knee'], vals['hip'], vals['rom'],
                                vals['step'], vals['sym']]], columns=FEATURES)
        pred   = self.model.predict(sample)[0]
        prob   = self.model.predict_proba(sample)[0]
        conf   = round(prob[pred] * 100, 1)
        self.root.after(0, lambda: self._show_result(pred, conf, vals))

    def _show_result(self, pred, conf, v):
        ok  = (pred == 0)
        bg  = NORMAL_BG   if ok else ABNORMAL_BG
        fg  = NORMAL_FG   if ok else ABNORMAL_FG
        knee, hip, rom, step, sym = v['knee'],v['hip'],v['rom'],v['step'],v['sym']

        def s(val, good, warn):
            return "✓" if val >= good else ("↑" if val > warn else "↓")

        analysis = (
            f"Joint: {'Normal' if ok else 'Abnormal'}  |  "
            f"Knee: {knee}° {s(knee,145,130)}  |  "
            f"Hip: {hip}° {s(hip,115,100)}  |  "
            f"ROM: {rom}° {s(rom,44,35)}  |  "
            f"Gait sym: {sym}% {s(sym,85,75)}\n\n"
            + ("All primary biomechanical parameters fall within clinically accepted ranges. "
               f"Step frequency {step} spm {s(step,105,90)}. Model confidence: {conf}%."
               if ok else
               f"Reduced joint angles and limited ROM suggest possible joint pathology. "
               f"Step freq {step} spm {s(step,105,90)}. Clinical review recommended. Confidence: {conf}%.")
        )
        self._set_analysis(analysis)

       
        self.result_frame.config(bg=bg)
        for w in (self.result_icon, self.result_title,
                  self.result_sub, self.result_conf):
            w.config(bg=bg, fg=fg)

        self.result_icon.config( text="✓  " if ok else "⚠  ")
        self.result_title.config(text="Joint classified as Normal"
                                      if ok else "Joint classified as Abnormal")
        self.result_sub.config(  text=("Biomechanical parameters are within healthy range."
                                       if ok else
                                       "Parameters indicate possible joint dysfunction. "
                                       "Clinical review recommended."))
        self.result_conf.config( text=f"Model confidence: {conf}%")
        self.conf_canvas.config(bg=BORDER)
        self.conf_canvas.delete("all")
        w = self.conf_canvas.winfo_width() or 340
        self.conf_canvas.create_rectangle(
            0, 0, int(w * conf / 100), 6, fill=fg, outline="")

        self.result_frame.pack(fill="x", padx=10, pady=(0, 8))

        
        self.pred_count += 1
        if self.lbl_preds:
            self.lbl_preds.config(text=str(self.pred_count))

        now = datetime.datetime.now().strftime("%I:%M %p")
        self.history.append(dict(time=now, knee=knee, hip=hip,
                                 rom=rom, step=step, sym=sym,
                                 result=pred, conf=conf))
        self._refresh_history()
        self.analyze_btn.config(state="normal", text="▷  Analyze joint")

  
    def _set_analysis(self, text):
        self.analysis_text.config(state="normal")
        self.analysis_text.delete("1.0", "end")
        self.analysis_text.insert("end", text)
        self.analysis_text.config(state="disabled")

    def _card(self, parent, title):
        """Returns the inner content frame of a styled card."""
        outer = tk.Frame(parent, bg=BORDER)         
        outer.pack_propagate(True)

        inner = tk.Frame(outer, bg=BG_CARD)
        inner.pack(fill="both", expand=True, padx=1, pady=1)

       
        hdr = tk.Frame(inner, bg=BG_CARD, pady=6)
        hdr.pack(fill="x", padx=10)
        tk.Label(hdr, text=title, bg=BG_CARD, fg=ACCENT2,
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        tk.Frame(inner, bg=BORDER, height=1).pack(fill="x", padx=6)

       
        outer.pack(fill="x")          
        return inner


if __name__ == "__main__":
    root = tk.Tk()
    root.configure(bg=BG_DARK)
    try:
        root.tk.call("tk", "scaling", 1.2)
    except Exception:
        pass
    app = JointHealthApp(root)
    root.mainloop()
