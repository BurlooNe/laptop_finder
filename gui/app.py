"""
gui/app.py
===========
Masaüstü arayüz — terminal işlemlerinin tamamı buradan yapılır.

Sekmeler:
  1. Veri Toplama   — crawler, ürün sayısı, kategori URL, fiyat düzeltme
  2. Ürünler        — kazınan ürünler tablosu, filtreleme
  3. Normalizasyon  — metin temizleme ayarları, canlı önizleme
  4. Modeller       — 7 model (6 HF + kendi modelim), index durumu, eğitim
  5. Arama          — URL, çoklu metrik, hibrit mod, sonuçlar
  6. Ayarlar        — RAM limiti, parça ağırlıkları, klasörler

Çalıştırma:
    python run_gui.py
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import traceback
import webbrowser
from pathlib import Path

import tkinter as tk
from tkinter import ttk, messagebox

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import MODELS, CRAWL, SEARCH, PATHS, RAM_LIMIT_BYTES
from normalizer.components import COMPONENTS
from embedder.factory import all_model_keys, model_info, CUSTOM_KEY
from similarity.metrics import SIMILARITY_METRICS


# ─── Tema ─────────────────────────────────────────────────────────────────────

BG, CARD, CARD2, BORDER = "#0d0f16", "#171a24", "#1e2230", "#2a2f42"
ACCENT, TEXT, MUTED = "#7c6cff", "#e4e8f0", "#6b7590"
GREEN, YELLOW, RED = "#4ade80", "#facc15", "#f87171"
WARN_BG = "#2d2410"

FONT    = ("Segoe UI", 10)
FONT_B  = ("Segoe UI", 10, "bold")
FONT_H  = ("Segoe UI", 15, "bold")
FONT_S  = ("Segoe UI", 9)
FONT_XS = ("Segoe UI", 8)
FONT_M  = ("Consolas", 9)


class App(tk.Tk):
    """Ana uygulama penceresi."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Laptop Finder — Vektör Benzerlik Motoru")
        self.geometry("1480x960")
        self.configure(bg=BG)
        self.minsize(1150, 720)

        self._logq: queue.Queue[tuple[str, str]] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._engine = None
        self._report = None
        self._report_path: Path | None = None
        self._products: list[dict] = []
        self._rows: list[tuple] = []
        self._index_marks: dict[str, tuple] = {}

        self._style()
        self._build()
        self._poll()
        self._status()

    # ── Stil ──────────────────────────────────────────────────────────────────

    def _style(self) -> None:
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass

        s.configure(".", background=BG, foreground=TEXT, fieldbackground=CARD2)
        s.configure("TNotebook", background=BG, borderwidth=0, tabmargins=[0, 6, 0, 0])
        s.configure("TNotebook.Tab", background=CARD, foreground=MUTED,
                    padding=[18, 10], font=FONT, borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", CARD2)],
              foreground=[("selected", ACCENT)])

        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG, foreground=TEXT, font=FONT)
        s.configure("Card.TLabel", background=CARD, foreground=TEXT, font=FONT)
        s.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=FONT_S)
        s.configure("Head.TLabel", background=CARD, foreground=ACCENT, font=FONT_H)

        s.configure("TButton", background=ACCENT, foreground="white",
                    font=FONT_B, borderwidth=0, focuscolor=ACCENT, padding=[16, 9])
        s.map("TButton", background=[("active", "#9488ff"), ("disabled", BORDER)],
              foreground=[("disabled", MUTED)])
        s.configure("Sec.TButton", background=CARD2, foreground=TEXT, padding=[12, 8])
        s.map("Sec.TButton", background=[("active", BORDER)])

        s.configure("TEntry", fieldbackground=CARD2, foreground=TEXT,
                    insertcolor=TEXT, borderwidth=1, padding=7)
        s.configure("TSpinbox", fieldbackground=CARD2, foreground=TEXT,
                    arrowcolor=TEXT, borderwidth=1)
        s.configure("TCheckbutton", background=CARD, foreground=TEXT, font=FONT)
        s.map("TCheckbutton", background=[("active", CARD)])

        s.configure("Treeview", background=CARD2, foreground=TEXT,
                    fieldbackground=CARD2, borderwidth=0, rowheight=26, font=FONT_S)
        s.configure("Treeview.Heading", background=CARD, foreground=MUTED,
                    font=FONT_XS, borderwidth=0, padding=[6, 7])
        s.map("Treeview", background=[("selected", ACCENT)])
        s.configure("TProgressbar", background=ACCENT, troughcolor=CARD2,
                    borderwidth=0, thickness=8)

    # ── İskelet ───────────────────────────────────────────────────────────────

    def _build(self) -> None:
        top = tk.Frame(self, bg=CARD, height=60)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="Laptop Finder", bg=CARD, fg=ACCENT,
                 font=("Segoe UI", 17, "bold")).pack(side="left", padx=22)
        tk.Label(top, text="Vektör Benzerlik Motoru", bg=CARD, fg=MUTED,
                 font=FONT_S).pack(side="left")
        self.lbl_status = tk.Label(top, text="", bg=CARD, fg=MUTED, font=FONT_S)
        self.lbl_status.pack(side="right", padx=22)

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=14, pady=(12, 6))

        self.t_crawl  = ttk.Frame(self.nb)
        self.t_data   = ttk.Frame(self.nb)
        self.t_norm   = ttk.Frame(self.nb)
        self.t_model  = ttk.Frame(self.nb)
        self.t_search = ttk.Frame(self.nb)
        self.t_conf   = ttk.Frame(self.nb)

        for tab, name in [
            (self.t_crawl, "Veri Toplama"), (self.t_data, "Ürünler"),
            (self.t_norm, "Normalizasyon"), (self.t_model, "Modeller"),
            (self.t_search, "Arama"), (self.t_conf, "Ayarlar"),
        ]:
            self.nb.add(tab, text=f"  {name}  ")

        self._tab_crawl()
        self._tab_data()
        self._tab_norm()
        self._tab_model()
        self._tab_search()
        self._tab_conf()

        bot = tk.Frame(self, bg=BG)
        bot.pack(fill="x", padx=14, pady=(0, 12))
        hdr = tk.Frame(bot, bg=BG)
        hdr.pack(fill="x")
        tk.Label(hdr, text="KONSOL", bg=BG, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        tk.Button(hdr, text="Temizle", bg=CARD2, fg=MUTED, font=FONT_S, bd=0,
                  padx=10, cursor="hand2",
                  command=lambda: self.console.delete("1.0", "end")).pack(side="right")

        self.console = tk.Text(bot, height=8, bg="#0a0c12", fg=TEXT, font=FONT_M,
                               bd=0, wrap="word", insertbackground=TEXT,
                               padx=12, pady=8)
        self.console.pack(fill="x", pady=(4, 0))
        for tag, col in [("ok", GREEN), ("err", RED), ("warn", YELLOW),
                         ("info", MUTED), ("hi", ACCENT)]:
            self.console.tag_config(tag, foreground=col)

        self.prog = ttk.Progressbar(bot, mode="indeterminate")
        self._log("Hazır. Veri Toplama sekmesinden başlayın.", "info")

    def _card(self, parent) -> tk.Frame:
        outer = tk.Frame(parent, bg=BG)
        outer.pack(fill="both", expand=True, padx=4, pady=4)
        inner = tk.Frame(outer, bg=CARD, padx=24, pady=20)
        inner.pack(fill="both", expand=True)
        return inner

    # ── Sekme 1: Veri Toplama ─────────────────────────────────────────────────

    def _tab_crawl(self) -> None:
        f = self._card(self.t_crawl)
        ttk.Label(f, text="Ürün Verisi Topla", style="Head.TLabel").pack(anchor="w")
        ttk.Label(f, text="Hepsiburada kategorisinden Playwright ile ürün bilgisi kazır.",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 18))

        ttk.Label(f, text="Kategori URL", style="Card.TLabel").pack(anchor="w")
        self.v_url = tk.StringVar(value=CRAWL["category_url"])
        ttk.Entry(f, textvariable=self.v_url).pack(anchor="w", fill="x", pady=(4, 16))

        row = tk.Frame(f, bg=CARD)
        row.pack(anchor="w", fill="x", pady=(0, 18))

        c = tk.Frame(row, bg=CARD); c.pack(side="left", padx=(0, 36))
        ttk.Label(c, text="Ürün Sayısı", style="Card.TLabel").pack(anchor="w")
        self.v_limit = tk.IntVar(value=300)
        ttk.Spinbox(c, from_=1, to=100000, textvariable=self.v_limit,
                    width=12).pack(anchor="w", pady=(4, 0))

        c = tk.Frame(row, bg=CARD); c.pack(side="left", padx=(0, 36))
        ttk.Label(c, text="Tarayıcı", style="Card.TLabel").pack(anchor="w")
        self.v_headless = tk.BooleanVar(value=False)
        ttk.Checkbutton(c, text="Gizli mod", variable=self.v_headless
                        ).pack(anchor="w", pady=(6, 0))

        c = tk.Frame(row, bg=CARD); c.pack(side="left")
        ttk.Label(c, text="Mevcut Veri", style="Card.TLabel").pack(anchor="w")
        self.v_append = tk.BooleanVar(value=True)
        ttk.Checkbutton(c, text="Üzerine ekle", variable=self.v_append
                        ).pack(anchor="w", pady=(6, 0))

        b = tk.Frame(f, bg=CARD); b.pack(anchor="w")
        self.btn_crawl = ttk.Button(b, text="Toplamayı Başlat", command=self._go_crawl)
        self.btn_crawl.pack(side="left")
        ttk.Button(b, text="Fiyatları Düzelt", style="Sec.TButton",
                   command=lambda: self._bg(self._do_fix_prices)).pack(side="left", padx=10)
        ttk.Button(b, text="Veri Klasörü", style="Sec.TButton",
                   command=lambda: self._open(PATHS["raw_data"].parent)).pack(side="left")

        tk.Label(f, text="Not: Veri değiştikten sonra Modeller sekmesinden "
                         "'Index Oluştur' demeyi unutmayın — arama index'ten yapılır.",
                 bg=CARD, fg=MUTED, font=FONT_S, anchor="w", justify="left"
                 ).pack(anchor="w", pady=(18, 0))

    # ── Sekme 2: Ürünler ──────────────────────────────────────────────────────

    def _tab_data(self) -> None:
        f = self._card(self.t_data)
        h = tk.Frame(f, bg=CARD); h.pack(fill="x")
        ttk.Label(h, text="Kazınan Ürünler", style="Head.TLabel").pack(side="left")
        ttk.Button(h, text="Yenile", style="Sec.TButton",
                   command=self._load_products).pack(side="right")

        fr = tk.Frame(f, bg=CARD); fr.pack(fill="x", pady=(14, 10))
        ttk.Label(fr, text="Filtre:", style="Card.TLabel").pack(side="left", padx=(0, 8))
        self.v_filter = tk.StringVar()
        self.v_filter.trace_add("write", lambda *a: self._filter_data())
        ttk.Entry(fr, textvariable=self.v_filter, width=42).pack(side="left")
        self.lbl_count = tk.Label(fr, text="", bg=CARD, fg=MUTED, font=FONT_S)
        self.lbl_count.pack(side="left", padx=16)

        cols = ("no", "t", "f", "gpu", "ram", "sto", "cpu", "n")
        heads = ("#", "Ürün", "Fiyat", "Ekran Kartı", "RAM",
                 "Depolama", "İşlemci", "Özl.")
        widths = (45, 400, 105, 135, 85, 115, 180, 55)

        w = tk.Frame(f, bg=CARD); w.pack(fill="both", expand=True)
        self.tv_data = ttk.Treeview(w, columns=cols, show="headings", height=18)
        for c, h_, wd in zip(cols, heads, widths):
            self.tv_data.heading(c, text=h_)
            self.tv_data.column(c, width=wd, anchor="w" if c == "t" else "center")
        sb = ttk.Scrollbar(w, orient="vertical", command=self.tv_data.yview)
        self.tv_data.configure(yscrollcommand=sb.set)
        self.tv_data.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tv_data.bind("<Double-1>", self._open_prod)

    # ── Sekme 3: Normalizasyon ────────────────────────────────────────────────

    def _tab_norm(self) -> None:
        f = self._card(self.t_norm)
        ttk.Label(f, text="Metin Normalizasyonu", style="Head.TLabel").pack(anchor="w")
        ttk.Label(f, text="Embedding öncesi uygulanan metin temizleme adımları.",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 16))

        opts = tk.Frame(f, bg=CARD); opts.pack(anchor="w", fill="x", pady=(0, 16))
        self.v_norm: dict[str, tk.BooleanVar] = {}
        norm_opts = [
            ("unicode_nfkc",        "Unicode NFKC", True),
            ("lowercase",           "Küçük harf", True),
            ("turkish_aware",       "Türkçe duyarlı (I/İ)", True),
            ("ascii_fold",          "ASCII katla (ı→i, ş→s)", False),
            ("normalize_numbers",   "Sayı formatı (1.234,5→1234.5)", True),
            ("normalize_units",     "Birim (16gb→16 gb)", True),
            ("strip_punctuation",   "Noktalama temizle", True),
            ("remove_null_values",  "Boş değerleri at (Yok, -)", True),
            ("remove_marketing",    "Pazarlama kelimeleri (hediyeli)", True),
            ("remove_product_codes","Ürün kodları (83JE00JLTR)", False),
        ]
        for i, (key, label, default) in enumerate(norm_opts):
            v = tk.BooleanVar(value=default)
            self.v_norm[key] = v
            r, c = divmod(i, 2)
            ttk.Checkbutton(opts, text=label, variable=v,
                            command=self._preview_norm
                            ).grid(row=r, column=c, sticky="w", padx=(0, 46), pady=4)

        ttk.Label(f, text="Canlı Önizleme", style="Card.TLabel").pack(anchor="w", pady=(6, 4))
        self.v_norm_in = tk.StringVar(
            value="Lenovo LOQ 83JE00JLTR RTX4060 16GB DDR5 15,6 inç 144Hz HEDİYELİ")
        e = ttk.Entry(f, textvariable=self.v_norm_in)
        e.pack(anchor="w", fill="x", pady=(0, 8))
        e.bind("<KeyRelease>", lambda ev: self._preview_norm())

        self.txt_norm_out = tk.Text(f, height=4, bg=CARD2, fg=GREEN, font=FONT_M,
                                    bd=0, wrap="word", padx=12, pady=10)
        self.txt_norm_out.pack(anchor="w", fill="x", pady=(0, 16))

        b = tk.Frame(f, bg=CARD); b.pack(anchor="w")
        ttk.Button(b, text="Gerçek Veride Test Et", style="Sec.TButton",
                   command=lambda: self._bg(self._do_test_norm)).pack(side="left")
        ttk.Button(b, text="Varsayılana Dön", style="Sec.TButton",
                   command=self._reset_norm).pack(side="left", padx=10)

        self.after(400, self._preview_norm)

    # ── Sekme 4: Modeller ─────────────────────────────────────────────────────

    def _tab_model(self) -> None:
        f = self._card(self.t_model)
        h = tk.Frame(f, bg=CARD); h.pack(fill="x")
        ttk.Label(h, text="Embedding Modelleri", style="Head.TLabel").pack(side="left")
        ttk.Button(h, text="Durumu Yenile", style="Sec.TButton",
                   command=self._refresh_index_marks).pack(side="right")
        ttk.Label(f, text="Her model, her donanım parçası için ayrı vektör uzayı kurar.   "
                          "●yeşil = güncel   ●sarı = bayat   ○ = index yok",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 12))

        # Bayat index uyarı bandı
        self.lbl_stale = tk.Label(
            f, text="", bg=WARN_BG, fg=YELLOW, font=FONT_S,
            anchor="w", padx=12, pady=8)

        mf = tk.Frame(f, bg=CARD); mf.pack(anchor="w", fill="x", pady=(0, 14))
        self.v_models: dict[str, tk.BooleanVar] = {}

        for i, key in enumerate(all_model_keys()):
            info = model_info(key)
            v = tk.BooleanVar(value=True)
            self.v_models[key] = v
            cell = tk.Frame(mf, bg=CARD)
            cell.grid(row=i, column=0, sticky="w", pady=3)

            ttk.Checkbutton(cell, variable=v).pack(side="left")
            tk.Label(cell, text=key, bg=CARD,
                     fg=ACCENT if info.get("is_custom") else TEXT,
                     font=FONT_B, width=22, anchor="w").pack(side="left")
            tk.Label(cell, text=f"{info.get('dim','?')}d", bg=CARD, fg=MUTED,
                     font=FONT_S, width=6).pack(side="left")
            self._mark_index(cell, key)
            tk.Label(cell, text=info.get("note", "")[:44], bg=CARD, fg=MUTED,
                     font=FONT_XS).pack(side="left", padx=(10, 0))

        sel = tk.Frame(f, bg=CARD); sel.pack(anchor="w", pady=(0, 16))
        ttk.Button(sel, text="Tümü", style="Sec.TButton",
                   command=lambda: [v.set(True) for v in self.v_models.values()]
                   ).pack(side="left")
        ttk.Button(sel, text="Temizle", style="Sec.TButton",
                   command=lambda: [v.set(False) for v in self.v_models.values()]
                   ).pack(side="left", padx=8)
        ttk.Button(sel, text="Sadece Kendi Modelim", style="Sec.TButton",
                   command=self._only_custom).pack(side="left")

        ttk.Label(f, text="Kendi Modelim (Skip-gram Word2Vec)",
                  style="Card.TLabel").pack(anchor="w", pady=(6, 4))
        cw = tk.Frame(f, bg=CARD); cw.pack(anchor="w", fill="x", pady=(0, 16))

        for label, name, frm, to, step, default in [
            ("Boyut", "w2v_dim", 32, 512, 32, 128),
            ("Pencere", "w2v_window", 2, 15, 1, 5),
            ("Epoch", "w2v_epochs", 1, 50, 1, 5),
            ("Negatif", "w2v_neg", 2, 20, 1, 5),
        ]:
            cell = tk.Frame(cw, bg=CARD); cell.pack(side="left", padx=(0, 22))
            tk.Label(cell, text=label, bg=CARD, fg=MUTED, font=FONT_XS).pack(anchor="w")
            v = tk.IntVar(value=default)
            setattr(self, f"v_{name}", v)
            ttk.Spinbox(cell, from_=frm, to=to, increment=step,
                        textvariable=v, width=7).pack(anchor="w", pady=(3, 0))

        ttk.Button(cw, text="Kendi Modelimi Eğit", style="Sec.TButton",
                   command=self._go_train).pack(side="left", padx=(14, 0), pady=(14, 0))

        ttk.Label(f, text="Hesaplanacak Parçalar", style="Card.TLabel").pack(anchor="w")
        cf = tk.Frame(f, bg=CARD); cf.pack(anchor="w", fill="x", pady=(8, 18))
        for c in COMPONENTS:
            chip = tk.Frame(cf, bg=CARD2, padx=10, pady=4)
            chip.pack(side="left", padx=(0, 6))
            tk.Label(chip, text=c.label, bg=CARD2, fg=TEXT, font=FONT_XS).pack(side="left")
            tk.Label(chip, text=f" ×{c.weight}", bg=CARD2, fg=ACCENT,
                     font=("Segoe UI", 8, "bold")).pack(side="left")

        b = tk.Frame(f, bg=CARD); b.pack(anchor="w")
        self.btn_index = ttk.Button(b, text="Index Oluştur", command=self._go_index)
        self.btn_index.pack(side="left")
        ttk.Button(b, text="Index Klasörü", style="Sec.TButton",
                   command=lambda: self._open(PATHS["index_dir"])).pack(side="left", padx=10)

    def _mark_index(self, parent, key: str) -> None:
        """Index durumu göstergesi — canlı güncellenir."""
        lbl = tk.Label(parent, text="○", bg=CARD, fg=BORDER, font=("Segoe UI", 12))
        lbl.pack(side="left", padx=(6, 0))
        info = tk.Label(parent, text="", bg=CARD, fg=MUTED, font=FONT_XS,
                        width=21, anchor="w")
        info.pack(side="left", padx=(6, 0))
        self._index_marks[key] = (lbl, info)

    def _refresh_index_marks(self) -> None:
        """
        Index göstergelerini günceller.

        ● yeşil : index güncel (ham veriyle uyumlu ürün sayısı)
        ● sarı  : index var ama bayat (ham veri değişmiş)
        ○ gri   : index yok
        """
        raw_n = 0
        try:
            if PATHS["raw_data"].exists():
                raw_n = len(json.loads(PATHS["raw_data"].read_text("utf-8")))
        except Exception:
            pass

        stale_any = False
        for key, (lbl, info) in self._index_marks.items():
            meta = PATHS["index_dir"] / key / "_meta.json"
            if not meta.exists():
                lbl.configure(text="○", fg=BORDER)
                info.configure(text="index yok", fg=MUTED)
                continue

            try:
                d = json.loads(meta.read_text("utf-8"))
                idx_n = len(d.get("ids", []))
                comp_n = len(d.get("components", []))
            except Exception:
                lbl.configure(text="●", fg=YELLOW)
                info.configure(text="okunamadı", fg=YELLOW)
                continue

            # Vektör boyutu, modelin ürettiği boyutla uyuşuyor mu?
            dim_mismatch = False
            try:
                import numpy as _np
                comps = d.get("components", [])
                if comps:
                    vpath = PATHS["index_dir"] / key / comps[0] / "vectors.npy"
                    if vpath.exists():
                        idx_dim = _np.load(str(vpath), mmap_mode="r").shape[1]
                        expected = model_info(key).get("dim")
                        if key == CUSTOM_KEY:
                            cfg_path = (PATHS.get("models_dir", Path("models"))
                                        / "custom_w2v" / "config.json")
                            if cfg_path.exists():
                                expected = json.loads(
                                    cfg_path.read_text("utf-8")).get("dim")
                        if expected and idx_dim != expected:
                            dim_mismatch = True
            except Exception:
                pass

            if dim_mismatch:
                stale_any = True
                lbl.configure(text="●", fg=RED)
                info.configure(text=f"{idx_n} ürün · BOYUT HATASI", fg=RED)
                continue

            # Ham veriden %10'dan fazla saparsa bayat say
            stale = raw_n > 0 and abs(idx_n - raw_n) > max(2, raw_n * 0.1)
            if stale:
                stale_any = True
                lbl.configure(text="●", fg=YELLOW)
                info.configure(text=f"{idx_n} ürün · BAYAT", fg=YELLOW)
            else:
                lbl.configure(text="●", fg=GREEN)
                info.configure(text=f"{idx_n} ürün · {comp_n} parça", fg=MUTED)

        if hasattr(self, "lbl_stale"):
            if stale_any:
                self.lbl_stale.configure(
                    text=f"⚠  Ham veride {raw_n} ürün var, index farklı sayıda — "
                         f"'Index Oluştur' ile güncelleyin.")
                self.lbl_stale.pack(anchor="w", fill="x", pady=(0, 10))
            else:
                self.lbl_stale.pack_forget()

    def _only_custom(self) -> None:
        for k, v in self.v_models.items():
            v.set(k == CUSTOM_KEY)

    # ── Sekme 5: Arama ────────────────────────────────────────────────────────

    def _tab_search(self) -> None:
        f = self._card(self.t_search)
        ttk.Label(f, text="Benzer Ürün Ara", style="Head.TLabel").pack(anchor="w")
        ttk.Label(f, text="Ürün linki verin — index'te olsun olmasın çalışır.",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 12))

        self.v_surl = tk.StringVar()
        e = ttk.Entry(f, textvariable=self.v_surl)
        e.pack(anchor="w", fill="x", pady=(0, 12))
        e.bind("<Return>", lambda ev: self._go_search())

        # ── Metrik seçimi ────────────────────────────────────────────────
        ttk.Label(f, text="Benzerlik Metrikleri", style="Card.TLabel").pack(anchor="w")
        ttk.Label(f, text="Seçili metriklerin ortalaması alınır — hepsi seçili gelir.",
                  style="Muted.TLabel").pack(anchor="w", pady=(1, 6))

        mg = tk.Frame(f, bg=CARD); mg.pack(anchor="w", fill="x", pady=(0, 6))
        self.v_metrics: dict[str, tk.BooleanVar] = {}
        for i, (k, v) in enumerate(SIMILARITY_METRICS.items()):
            var = tk.BooleanVar(value=True)
            self.v_metrics[k] = var
            r, col = divmod(i, 3)
            cell = tk.Frame(mg, bg=CARD)
            cell.grid(row=r, column=col, sticky="w", padx=(0, 26), pady=3)
            ttk.Checkbutton(cell, text=v["label"], variable=var).pack(side="left")
            tk.Label(cell, text=v["formula"][:28], bg=CARD, fg=MUTED,
                     font=("Consolas", 7)).pack(side="left", padx=(6, 0))

        mb = tk.Frame(f, bg=CARD); mb.pack(anchor="w", pady=(2, 14))
        tk.Button(mb, text="Tümü", bg=CARD2, fg=TEXT, font=FONT_XS, bd=0,
                  padx=12, pady=3, cursor="hand2",
                  command=lambda: [v.set(True) for v in self.v_metrics.values()]
                  ).pack(side="left")
        tk.Button(mb, text="Sadece Cosine", bg=CARD2, fg=TEXT, font=FONT_XS, bd=0,
                  padx=12, pady=3, cursor="hand2",
                  command=self._only_cosine).pack(side="left", padx=6)

        # ── Diğer ayarlar ────────────────────────────────────────────────
        row = tk.Frame(f, bg=CARD); row.pack(anchor="w", fill="x", pady=(0, 12))

        c = tk.Frame(row, bg=CARD); c.pack(side="left", padx=(0, 34))
        ttk.Label(c, text="Sonuç Sayısı", style="Card.TLabel").pack(anchor="w")
        self.v_topk = tk.IntVar(value=20)
        ttk.Spinbox(c, from_=1, to=500, textvariable=self.v_topk,
                    width=8).pack(anchor="w", pady=(4, 0))

        c = tk.Frame(row, bg=CARD); c.pack(side="left", padx=(0, 34))
        ttk.Label(c, text="Hibrit Mod", style="Card.TLabel").pack(anchor="w")
        self.v_hybrid = tk.BooleanVar(value=False)
        ttk.Checkbutton(c, text="+ Jaccard + N-gram + Numeric",
                        variable=self.v_hybrid).pack(anchor="w", pady=(6, 0))

        c = tk.Frame(row, bg=CARD); c.pack(side="left")
        ttk.Label(c, text="Rapor", style="Card.TLabel").pack(anchor="w")
        self.v_open = tk.BooleanVar(value=True)
        ttk.Checkbutton(c, text="Otomatik aç", variable=self.v_open
                        ).pack(anchor="w", pady=(6, 0))

        # ── Butonlar ─────────────────────────────────────────────────────
        b = tk.Frame(f, bg=CARD); b.pack(anchor="w", pady=(0, 12))
        self.btn_search = ttk.Button(b, text="Ara", command=self._go_search)
        self.btn_search.pack(side="left")
        self.btn_rep = ttk.Button(b, text="Son Rapor", style="Sec.TButton",
                                  command=self._open_report, state="disabled")
        self.btn_rep.pack(side="left", padx=10)
        ttk.Button(b, text="Metrikleri Karşılaştır", style="Sec.TButton",
                   command=self._go_compare).pack(side="left")

        # ── Sonuç tablosu ────────────────────────────────────────────────
        cols = ("no", "u", "s", "sd", "f", "gpu", "ram", "cpu")
        heads = ("#", "Ürün", "Skor", "Sapma", "Fiyat", "GPU", "RAM", "İşlemci")
        widths = (45, 370, 85, 75, 105, 130, 85, 175)

        w = tk.Frame(f, bg=CARD); w.pack(fill="both", expand=True)
        self.tv_res = ttk.Treeview(w, columns=cols, show="headings", height=11)
        for c_, h_, wd in zip(cols, heads, widths):
            self.tv_res.heading(c_, text=h_)
            self.tv_res.column(c_, width=wd, anchor="w" if c_ == "u" else "center")
        sb = ttk.Scrollbar(w, orient="vertical", command=self.tv_res.yview)
        self.tv_res.configure(yscrollcommand=sb.set)
        self.tv_res.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tv_res.bind("<Double-1>", self._open_res)

    def _only_cosine(self) -> None:
        for k, v in self.v_metrics.items():
            v.set(k == "cosine")

    # ── Sekme 6: Ayarlar ──────────────────────────────────────────────────────

    def _tab_conf(self) -> None:
        f = self._card(self.t_conf)
        ttk.Label(f, text="Ayarlar", style="Head.TLabel").pack(anchor="w", pady=(0, 16))

        ttk.Label(f, text="RAM Limiti", style="Card.TLabel").pack(anchor="w")
        ttk.Label(f, text="0 = sınırsız. Aşılırsa konsola uyarı düşer.",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 6))
        r = tk.Frame(f, bg=CARD); r.pack(anchor="w", pady=(0, 18))
        self.v_ram = tk.IntVar(
            value=int(RAM_LIMIT_BYTES / 1024 / 1024) if RAM_LIMIT_BYTES else 0)
        ttk.Spinbox(r, from_=0, to=131072, increment=256,
                    textvariable=self.v_ram, width=12).pack(side="left")
        tk.Label(r, text=" MB", bg=CARD, fg=MUTED, font=FONT).pack(side="left")
        ttk.Button(r, text="Uygula", style="Sec.TButton",
                   command=self._apply_ram).pack(side="left", padx=14)

        ttk.Label(f, text="Parça Ağırlıkları", style="Card.TLabel").pack(anchor="w")
        ttk.Label(f, text="Genel skorda her parçanın etkisi.",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 10))
        wf = tk.Frame(f, bg=CARD); wf.pack(anchor="w", fill="x", pady=(0, 18))
        self.v_weights: dict[str, tk.DoubleVar] = {}
        for i, c in enumerate(COMPONENTS):
            r_, col = divmod(i, 3)
            cell = tk.Frame(wf, bg=CARD)
            cell.grid(row=r_, column=col, sticky="w", padx=(0, 32), pady=5)
            tk.Label(cell, text=c.label, bg=CARD, fg=TEXT, font=FONT_S,
                     width=15, anchor="w").pack(side="left")
            v = tk.DoubleVar(value=c.weight)
            self.v_weights[c.key] = v
            ttk.Spinbox(cell, from_=0.0, to=10.0, increment=0.1,
                        textvariable=v, width=6).pack(side="left")

        ttk.Button(f, text="Ağırlıkları Sıfırla", style="Sec.TButton",
                   command=self._reset_weights).pack(anchor="w", pady=(0, 18))

        ttk.Label(f, text="Klasörler", style="Card.TLabel").pack(anchor="w", pady=(0, 6))
        for label, path in [
            ("Ham veri", PATHS["raw_data"].parent),
            ("İşlenmiş", PATHS["processed_data"].parent),
            ("Index", PATHS["index_dir"]),
            ("Modeller", PATHS.get("models_dir", Path("models"))),
            ("Raporlar", PATHS["reports_dir"]),
            ("Loglar", PATHS["logs_dir"]),
        ]:
            r_ = tk.Frame(f, bg=CARD); r_.pack(anchor="w", fill="x", pady=2)
            tk.Label(r_, text=f"{label}:", bg=CARD, fg=MUTED, font=FONT_S,
                     width=13, anchor="w").pack(side="left")
            tk.Label(r_, text=str(path), bg=CARD, fg=TEXT,
                     font=("Consolas", 8)).pack(side="left")
            tk.Button(r_, text="Aç", bg=CARD2, fg=MUTED, font=FONT_XS, bd=0,
                      padx=9, cursor="hand2",
                      command=lambda p=path: self._open(p)).pack(side="left", padx=10)

    # ── Altyapı ───────────────────────────────────────────────────────────────

    def _log(self, msg: str, tag: str = "") -> None:
        self._logq.put((msg, tag))

    def _poll(self) -> None:
        try:
            while True:
                msg, tag = self._logq.get_nowait()
                self.console.insert("end", msg + "\n", tag)
                self.console.see("end")
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _busy(self, on: bool) -> None:
        st = "disabled" if on else "normal"
        for b in (self.btn_crawl, self.btn_index, self.btn_search):
            b.configure(state=st)
        if on:
            self.prog.pack(fill="x", pady=(6, 0))
            self.prog.start(11)
        else:
            self.prog.stop()
            self.prog.pack_forget()

    def _bg(self, fn, *args) -> None:
        if self._worker and self._worker.is_alive():
            messagebox.showwarning("Meşgul", "Başka bir işlem çalışıyor.")
            return

        def wrap():
            self._busy(True)
            try:
                fn(*args)
            except Exception as exc:
                self._log(f"HATA: {exc}", "err")
                for ln in traceback.format_exc().splitlines()[-6:]:
                    self._log(f"  {ln}", "err")
            finally:
                self._busy(False)
                self.after(0, self._status)

        self._worker = threading.Thread(target=wrap, daemon=True)
        self._worker.start()

    def _open(self, path) -> None:
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        try:
            import os, subprocess
            if sys.platform == "win32":
                os.startfile(str(p))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(p)])
            else:
                subprocess.run(["xdg-open", str(p)])
        except Exception as exc:
            self._log(f"Klasör açılamadı: {exc}", "err")

    def _status(self) -> None:
        parts = []
        if PATHS["raw_data"].exists():
            try:
                parts.append(
                    f"{len(json.loads(PATHS['raw_data'].read_text('utf-8')))} ürün")
            except Exception:
                pass
        if PATHS["index_dir"].exists():
            n = sum(1 for d in PATHS["index_dir"].iterdir()
                    if d.is_dir() and (d / "_meta.json").exists())
            if n:
                parts.append(f"{n} index")
        self.lbl_status.configure(text="  ·  ".join(parts) if parts else "veri yok")
        self._refresh_index_marks()

    # ── Normalizasyon ─────────────────────────────────────────────────────────

    def _norm_opts(self):
        from normalizer.text_norm import NormalizeOptions
        return NormalizeOptions(**{k: v.get() for k, v in self.v_norm.items()})

    def _preview_norm(self) -> None:
        try:
            from normalizer.text_norm import TextNormalizer
            out = TextNormalizer(self._norm_opts()).normalize(self.v_norm_in.get())
            self.txt_norm_out.delete("1.0", "end")
            self.txt_norm_out.insert("1.0", out or "(boş)")
        except Exception as exc:
            self.txt_norm_out.delete("1.0", "end")
            self.txt_norm_out.insert("1.0", f"Hata: {exc}")

    def _reset_norm(self) -> None:
        defaults = {
            "unicode_nfkc": True, "lowercase": True, "turkish_aware": True,
            "ascii_fold": False, "normalize_numbers": True,
            "normalize_units": True, "strip_punctuation": True,
            "remove_null_values": True, "remove_marketing": True,
            "remove_product_codes": False,
        }
        for k, v in defaults.items():
            if k in self.v_norm:
                self.v_norm[k].set(v)
        self._preview_norm()

    def _do_test_norm(self) -> None:
        from normalizer.text_norm import TextNormalizer
        if not PATHS["raw_data"].exists():
            self._log("Ham veri yok.", "warn")
            return
        raw = json.loads(PATHS["raw_data"].read_text("utf-8"))
        tn = TextNormalizer(self._norm_opts())
        tn.reset_stats()

        self._log(f"\n{'='*52}", "hi")
        self._log("NORMALIZASYON TESTI", "hi")
        self._log("="*52, "hi")

        for p in raw[:200]:
            tn.normalize(p.get("title", ""))
            for k, v in p.get("features", {}).items():
                tn.normalize(f"{k} {v}")

        self._log(f"{min(200, len(raw))} ürün işlendi", "ok")
        for k, v in tn.stats.items():
            self._log(f"  {k:22} {v}", "info")

        self._log("\nÖrnek dönüşümler:", "info")
        for p in raw[:4]:
            t = p.get("title", "")
            self._log(f"  Ham   : {t[:70]}", "info")
            self._log(f"  Temiz : {tn.normalize(t)[:70]}", "ok")

    # ── Ürünler ───────────────────────────────────────────────────────────────

    def _load_products(self) -> None:
        if not PATHS["raw_data"].exists():
            self._log("Ham veri yok — önce veri toplayın.", "warn")
            return
        try:
            self._products = json.loads(PATHS["raw_data"].read_text("utf-8"))
        except Exception as exc:
            self._log(f"Veri okunamadı: {exc}", "err")
            return

        from normalizer.normalize import normalize_product
        rows = []
        for i, p in enumerate(self._products, 1):
            try:
                n = normalize_product(
                    raw_features=p.get("features", {}),
                    title=p.get("title", ""), url=p.get("url", ""),
                    price=p.get("price", ""))
                rows.append((i, p.get("title", "")[:80], p.get("price", ""),
                             n.gpu, n.ram, n.storage, n.cpu[:34],
                             len(p.get("features", {}))))
            except Exception:
                rows.append((i, p.get("title", "")[:80], p.get("price", ""),
                             "", "", "", "", 0))
        self._rows = rows
        self._filter_data()
        self._log(f"{len(rows)} ürün yüklendi", "ok")

    def _filter_data(self) -> None:
        q = self.v_filter.get().lower()
        self.tv_data.delete(*self.tv_data.get_children())
        n = 0
        for row in self._rows:
            if q and q not in " ".join(str(x).lower() for x in row):
                continue
            self.tv_data.insert("", "end", values=row)
            n += 1
        self.lbl_count.configure(text=f"{n} / {len(self._rows)} ürün")

    def _open_prod(self, ev) -> None:
        s = self.tv_data.selection()
        if not s:
            return
        i = int(self.tv_data.item(s[0])["values"][0]) - 1
        if 0 <= i < len(self._products):
            u = self._products[i].get("url", "")
            if u:
                webbrowser.open(u)

    # ── Crawl ─────────────────────────────────────────────────────────────────

    def _go_crawl(self) -> None:
        if not self.v_url.get().strip():
            messagebox.showerror("Eksik", "Kategori URL girin.")
            return
        self._bg(self._do_crawl, self.v_url.get().strip(), self.v_limit.get(),
                 self.v_headless.get(), self.v_append.get())

    def _do_crawl(self, url, limit, headless, append) -> None:
        from config import settings as cfg
        cfg.CRAWL["headless"] = headless
        cfg.CRAWL["category_url"] = url
        from crawler.hepsiburada import scrape_category, scrape_products_batch

        self._log(f"\n{'='*52}", "hi")
        self._log(f"VERİ TOPLAMA — hedef {limit} ürün", "hi")
        self._log("="*52, "hi")

        urls = scrape_category(url, limit)
        self._log(f"{len(urls)} ürün linki bulundu", "ok")
        if not urls:
            self._log("Link bulunamadı.", "err")
            return

        existing, seen = [], set()
        out = PATHS["raw_data"]
        if append and out.exists():
            try:
                existing = json.loads(out.read_text("utf-8"))
                seen = {p.get("url", "") for p in existing}
                self._log(f"Mevcut: {len(existing)} ürün", "info")
            except Exception:
                pass

        new = [u for u in urls if u not in seen]
        self._log(f"Kazınacak yeni: {len(new)}", "info")
        if not new:
            self._log("Hepsi zaten mevcut.", "warn")
            return

        prods = scrape_products_batch(new)
        combined = existing + [p.to_dict() for p in prods]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(combined, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        self._log(f"\n+{len(prods)} yeni, toplam {len(combined)}", "ok")
        self._log("Index artık bayat — Modeller sekmesinden yeniden oluşturun.", "warn")
        self.after(0, self._load_products)

    def _do_fix_prices(self) -> None:
        from crawler.hepsiburada import _clean_price_text, _parse_price
        path = PATHS["raw_data"]
        if not path.exists():
            self._log("Ham veri yok.", "warn")
            return

        data = json.loads(path.read_text("utf-8"))
        fixed = empty = 0
        for p in data:
            old = p.get("price", "")
            new = _clean_price_text(old)
            if new != old:
                if new:
                    fixed += 1
                else:
                    empty += 1
                p["price"] = new
                p["price_float"] = _parse_price(new) if new else None

        path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        self._log(f"\nFiyat temizliği: {len(data)} ürün", "hi")
        self._log(f"  Düzeltildi: {fixed}", "ok")
        self._log(f"  Boşaltıldı: {empty}", "warn" if empty else "info")
        self.after(0, self._load_products)

    # ── Eğitim ────────────────────────────────────────────────────────────────

    def _go_train(self) -> None:
        if not PATHS["raw_data"].exists():
            messagebox.showerror("Veri yok", "Önce veri toplayın.")
            return
        self._bg(self._do_train)

    def _do_train(self) -> None:
        import time
        from embedder.custom_word2vec import CustomWord2Vec
        from scripts.train_custom_model import build_corpus

        self._log(f"\n{'='*52}", "hi")
        self._log("KENDI MODELIM — Skip-gram Eğitimi", "hi")
        self._log("="*52, "hi")

        docs = build_corpus()
        self._log(f"Korpus: {len(docs)} doküman", "info")

        t0 = time.perf_counter()
        m = CustomWord2Vec(
            dim=self.v_w2v_dim.get(), window=self.v_w2v_window.get(),
            epochs=self.v_w2v_epochs.get(), negatives=self.v_w2v_neg.get(),
        )
        m.train(docs, progress=lambda s: self._log(f"  {s}", "info"))

        out = PATHS.get("models_dir", Path("models")) / "custom_w2v"
        m.save(out)
        self._log(f"\nEğitim bitti ({time.perf_counter()-t0:.1f}s)", "ok")

        h = m.health_check()
        self._log("\nModel sağlığı:", "info")
        for k, v in h.items():
            self._log(f"  {k:18} {v}",
                      "ok" if k == "status" and "İYİ" in str(v) else "info")

        self._log("\nEn benzer kelimeler:", "info")
        for w in ["rtx", "4060", "intel", "ryzen", "ddr5", "lenovo"]:
            sims = m.most_similar(w, top_k=5)
            if sims:
                self._log(f"  {w:9} → " +
                          ", ".join(f"{t}({s:.2f})" for t, s in sims), "info")

    # ── Index ─────────────────────────────────────────────────────────────────

    def _go_index(self) -> None:
        models = [k for k, v in self.v_models.items() if v.get()]
        if not models:
            messagebox.showerror("Eksik", "En az bir model seçin.")
            return
        if not PATHS["raw_data"].exists():
            messagebox.showerror("Veri yok", "Önce veri toplayın.")
            return
        self._bg(self._do_index, models)

    def _do_index(self, models) -> None:
        from scripts.build_component_index import build_all
        self._log(f"\n{'='*52}", "hi")
        self._log(f"INDEX OLUŞTURMA — {len(models)} model", "hi")
        self._log("="*52, "hi")
        build_all(models, progress=lambda m: self._log(m, "info"))
        self._log("\nTüm indexler hazır.", "ok")
        self._engine = None   # motor yeniden yüklensin

    # ── Arama ─────────────────────────────────────────────────────────────────

    def _go_search(self) -> None:
        url = self.v_surl.get().strip()
        if not url or "hepsiburada.com" not in url:
            messagebox.showerror("Geçersiz URL", "Hepsiburada ürün linki girin.")
            return
        models = [k for k, v in self.v_models.items() if v.get()]
        if not models:
            messagebox.showerror("Eksik", "Modeller sekmesinden model seçin.")
            return
        metrics = [k for k, v in self.v_metrics.items() if v.get()]
        if not metrics:
            messagebox.showerror("Eksik", "En az bir benzerlik metriği seçin.")
            return
        self._bg(self._do_search, url, self.v_topk.get(), models,
                 metrics, self.v_hybrid.get())

    def _do_search(self, url, topk, models, metrics, hybrid) -> None:
        from search.component_ensemble import ComponentEnsembleEngine
        from reporter.component_report import generate

        self._log(f"\n{'='*52}", "hi")
        self._log(f"ARAMA — {len(metrics)} metrik, {len(models)} model"
                  + ("  (hibrit)" if hybrid else ""), "hi")
        self._log("="*52, "hi")

        weights = {k: v.get() for k, v in self.v_weights.items()}

        if self._engine is None or set(self._engine.models) != set(models):
            self._log("Modeller yükleniyor…", "info")
            eng = ComponentEnsembleEngine(
                model_keys=models, component_weights=weights,
                metrics=metrics, use_hybrid=hybrid,
                progress_cb=lambda m: self._log(f"  {m}", "info"))

            try:
                eng.load()
            except RuntimeError as exc:
                self._log(f"\n{exc}", "err")
                self.after(0, lambda: messagebox.showerror(
                    "Modeller yüklenemedi", str(exc)))
                return

            # Bazı modeller sorunluysa kullanıcıya sor
            problems = eng.load_problems
            if problems:
                self._log(f"\n{'!'*52}", "err")
                self._log(f"{len(problems)} MODEL KULLANILAMIYOR:", "err")
                for k, p in problems:
                    self._log(f"  · {k}: {p}", "err")
                self._log("!"*52, "err")

                names = "\n".join(f"  · {k}\n      {p}" for k, p in problems)
                ok_names = ", ".join(eng.models)
                answer: list[bool] = []

                def ask():
                    answer.append(messagebox.askyesno(
                        "Bazı modeller kullanılamıyor",
                        f"Şu modeller atlanacak:\n\n{names}\n\n"
                        f"Çözüm: Modeller sekmesinden bu modelleri seçip "
                        f"'Index Oluştur' deyin.\n\n"
                        f"Şimdilik kalan {len(eng.models)} model ile "
                        f"devam edilsin mi?\n({ok_names})"
                    ))
                self.after(0, ask)

                # Kullanıcı cevabını bekle
                import time as _t
                for _ in range(600):          # en fazla 60 saniye
                    if answer:
                        break
                    _t.sleep(0.1)

                if not answer or not answer[0]:
                    self._log("\nArama iptal edildi.", "warn")
                    return

            self._engine = eng
            self._log(f"{len(self._engine.models)} model hazır", "ok")
        else:
            self._engine.set_metrics(metrics)
            self._engine.set_weights(weights)
            self._engine._use_hybrid = hybrid

        rep = self._engine.search(url, top_k=topk)
        if rep.query_product is None:
            self._log("Ürün kazınamadı — URL'i kontrol edin.", "err")
            return

        self._report = rep
        self._log(f"\nAranan : {rep.query_product.title[:58]}", "ok")
        self._log(f"Bulunan: {rep.total_found} / {rep.total_indexed} ürün", "ok")
        self._log(f"Süre   : {rep.elapsed_ms:.0f} ms", "info")
        self._log(f"Metrik : {', '.join(rep.metrics_used)}", "info")
        self._log(f"Parça  : {len(rep.query_components)}/{len(COMPONENTS)} dolu",
                  "ok" if len(rep.query_components) >= 6 else "warn")
        for m, ms in rep.per_model_timings.items():
            self._log(f"   {m:24} {ms:>7.0f} ms", "info")

        def fill():
            self.tv_res.delete(*self.tv_res.get_children())
            for r in rep.results:
                m = r.metadata
                self.tv_res.insert("", "end", values=(
                    r.rank, m.get("title", "")[:72], f"{r.overall_score:.3f}",
                    f"±{r.std_dev:.3f}", m.get("price", ""), m.get("gpu", ""),
                    m.get("ram", ""), (m.get("cpu", "") or "")[:34]))
            self.btn_rep.configure(state="normal")
        self.after(0, fill)

        p = generate(rep)
        self._report_path = p
        self._log(f"\nRapor: {p}", "ok")
        if self.v_open.get():
            try:
                webbrowser.open(p.as_uri())
            except Exception:
                pass

    # ── Metrik karşılaştırma ──────────────────────────────────────────────────

    def _go_compare(self) -> None:
        url = self.v_surl.get().strip()
        if not url or "hepsiburada.com" not in url:
            messagebox.showerror("Geçersiz URL", "Önce bir ürün linki girin.")
            return
        models = [k for k, v in self.v_models.items() if v.get()]
        if not models:
            messagebox.showerror("Eksik", "Model seçin.")
            return
        self._bg(self._do_compare, url, models)

    def _do_compare(self, url, models) -> None:
        """
        Metrik karşılaştırması — URL bir kez kazınır, sonra her metrik
        aynı vektörler üzerinde çalıştırılır (hızlı).
        """
        import time
        import numpy as np
        from search.component_ensemble import ComponentEnsembleEngine
        from similarity.metrics import get_metric
        from crawler.hepsiburada import scrape_product
        from normalizer.normalize import normalize_product
        from normalizer.components import all_component_texts

        self._log(f"\n{'='*66}", "hi")
        self._log("METRİK KARŞILAŞTIRMASI", "hi")
        self._log("="*66, "hi")

        weights = {k: v.get() for k, v in self.v_weights.items()}
        eng = ComponentEnsembleEngine(
            model_keys=models, component_weights=weights,
            progress_cb=lambda m: self._log(f"  {m}", "info"))
        eng.load()

        self._log("Ürün kazınıyor (tek sefer)…", "info")
        raw = scrape_product(url)
        if raw is None:
            self._log("Ürün kazınamadı.", "err")
            return

        norm = normalize_product(
            raw_features=raw.features, title=raw.title, url=raw.url,
            price=raw.price, price_float=raw.price_float, sku=raw.sku)
        comps = {k: v for k, v in all_component_texts(norm).items() if v}
        self._log(f"Kazındı: {raw.title[:52]}  ({len(comps)} parça)", "ok")

        self._log("Sorgu vektörleri hesaplanıyor…", "info")
        qvec_by_model = {}
        for mk in eng.models:
            emb = eng._embedders[mk]
            qvec_by_model[mk] = {c: emb.encode_query(t) for c, t in comps.items()}

        results = {}
        for name in SIMILARITY_METRICS:
            t0 = time.perf_counter()
            mfn = get_metric(name)

            model_scores = []
            ref_ids = ref_meta = None
            for mk in eng.models:
                ci = eng._indexes[mk]
                if ref_ids is None:
                    ref_ids, ref_meta = ci.ids, ci.meta
                sc = ci.search_all(qvec_by_model[mk], metric_fn=mfn)

                n = len(ci.ids)
                ws = np.zeros(n); wt = np.zeros(n)
                for ck, arr in sc.items():
                    w = weights.get(ck, 1.0)
                    ok = ~np.isnan(arr)
                    ws[ok] += arr[ok] * w
                    wt[ok] += w
                with np.errstate(invalid="ignore", divide="ignore"):
                    model_scores.append(np.where(wt > 0, ws / wt, np.nan))

            with np.errstate(invalid="ignore"):
                overall = np.nanmean(np.vstack(model_scores), axis=0)

            order = np.argsort(np.nan_to_num(overall, nan=-1))[::-1]
            top = []
            for i in order[:6]:
                pid = ref_ids[i]
                m = ref_meta.get(pid, {})
                if m.get("url", "") == url:
                    continue
                top.append((m.get("title", pid), float(overall[i])))
                if len(top) >= 3:
                    break

            results[name] = top
            self._log(f"  {name:12} {(time.perf_counter()-t0)*1000:>7.0f} ms", "info")

        self._log(f"\n{'Metrik':<13} {'#1 Ürün':<42} {'Skor':>7}", "hi")
        self._log("-"*66, "info")
        for name, top in results.items():
            if top:
                self._log(f"{name:<13} {top[0][0][:40]:<42} {top[0][1]:>7.3f}", "info")

        firsts = [t[0][0] for t in results.values() if t]
        uniq = len(set(firsts))
        self._log(f"\n{uniq} farklı ürün #1 çıktı "
                  f"({len(SIMILARITY_METRICS)} metrik denendi)",
                  "ok" if uniq == 1 else "warn")
        if uniq == 1:
            self._log("Tüm metrikler aynı sonuca vardı — güvenilir eşleşme.", "ok")
        else:
            self._log("Metrikler ayrıştı — sonuç sınırda, sapmaya dikkat.", "warn")

    # ── Ayarlar ───────────────────────────────────────────────────────────────

    def _apply_ram(self) -> None:
        mb = self.v_ram.get()
        from config import settings as cfg
        import config.ram_guard as rg
        cfg.RAM_LIMIT_BYTES = None if mb <= 0 else mb * 1024 * 1024
        rg.RAM_LIMIT_BYTES = cfg.RAM_LIMIT_BYTES
        self._log(f"RAM limiti: {'sınırsız' if mb <= 0 else f'{mb} MB'}", "ok")

    def _reset_weights(self) -> None:
        for c in COMPONENTS:
            self.v_weights[c.key].set(c.weight)
        self._log("Ağırlıklar varsayılana döndü", "info")

    def _open_report(self) -> None:
        if self._report_path and self._report_path.exists():
            webbrowser.open(self._report_path.as_uri())

    def _open_res(self, ev) -> None:
        s = self.tv_res.selection()
        if not s or not self._report:
            return
        rank = int(self.tv_res.item(s[0])["values"][0])
        for r in self._report.results:
            if r.rank == rank:
                u = r.metadata.get("url", "")
                if u:
                    webbrowser.open(u)
                break


def main() -> None:
    App().mainloop()


if __name__ == "__main__":
    main()