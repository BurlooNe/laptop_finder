"""
reporter/component_report.py
=============================
Parça bazlı + çoklu metrik + hibrit detaylı HTML rapor.

Ana tablo (tek ekrana sığacak şekilde sıkıştırılmış):
    [ #  Ürün  Skor  Sapma  Fiyat  GPU  RAM  Depolama  İşlemci ]
    [ Embedding Modelleri: BGE | E5-B | E5-L | MPN | MINI | LaBSE | ★W2V ]
    [ Hibrit: EMB | JAC | NGR | NUM ]

Sütun başlıkları kısaltılmıştır; fare üzerine gelince tam ad görünür.
Detay panelinde tam adlar kullanılır.

Detay paneli (her satırda açılır):
    Parça × Model skorları + o parçanın hibrit bileşenleri
    → hangi parçanın sayısal olarak ne kadar uzak olduğu görülür
"""

from __future__ import annotations

import datetime
import html as _html
from pathlib import Path

from config.settings import PATHS
from config.logger import get_logger
from normalizer.components import COMPONENT_MAP
from similarity.metrics import SIMILARITY_METRICS
from search.component_ensemble import SearchReport

logger = get_logger(__name__)


# ─── Yardımcılar ──────────────────────────────────────────────────────────────

def _esc(s) -> str:
    return _html.escape(str(s)) if s else ""


def _color(v: float) -> str:
    if v >= 0.85: return "#4ade80"
    if v >= 0.70: return "#a3e635"
    if v >= 0.55: return "#facc15"
    if v >= 0.40: return "#fb923c"
    return "#f87171"


def _rel_color(v: float) -> str:
    """Göreceli konum rengi (0–1 aralığı)."""
    if v >= 0.80: return "#4ade80"
    if v >= 0.55: return "#a3e635"
    if v >= 0.30: return "#facc15"
    return "#fb923c"


def _price_cell(meta: dict) -> str:
    """
    Fiyat hücresi — indirim varsa liste fiyatını üstü çizili gösterir.

        36.999 TL      ← üstü çizili (liste fiyatı)
        35.999 TL  %3  ← satış fiyatı + indirim rozeti
    """
    price = meta.get("price", "")
    if not price:
        return ""

    if not meta.get("has_discount"):
        return _esc(price)

    lp = meta.get("list_price", "")
    p_val = meta.get("price_float")
    lp_val = meta.get("list_price_float")

    pct = ""
    if p_val and lp_val and lp_val > p_val:
        pct = f'<span class="disc-badge">%{round((1 - p_val / lp_val) * 100)}</span>'

    return f'<span class="list-price">{_esc(lp)}</span>{_esc(price)}{pct}'


# Uzun model adları → dar sütuna sığan kısaltmalar
_MODEL_ABBR = {
    "bge-m3":                "BGE",
    "multilingual-e5-base":  "E5-B",
    "multilingual-e5-large": "E5-L",
    "mpnet-multilingual":    "MPN",
    "minilm-multilingual":   "MINI",
    "labse":                 "LaBSE",
    "custom-word2vec":       "★W2V",
}


def _short_model(name: str) -> str:
    """Model adını dar sütun başlığı için kısaltır."""
    if name in _MODEL_ABBR:
        return _MODEL_ABBR[name]
    return (name.replace("multilingual-", "mL-")
                .replace("-multilingual", "-mL")[:6])


def _full_model(name: str) -> str:
    """Detay tablosu için biraz daha uzun ad."""
    return (name.replace("multilingual-", "mL-")
                .replace("-multilingual", "-mL")
                .replace("custom-word2vec", "★ kendi modelim"))


# (anahtar, kısa başlık, uzun ad, açıklama)
HYBRID_COLS = [
    ("embedding", "EMB", "Embedding",
     "Vektör benzerliği (tüm modellerin ortalaması)"),
    ("jaccard",   "JAC", "Jaccard",
     "Token kümesi kesişimi: |A∩B| / |A∪B|"),
    ("ngram",     "NGR", "N-gram",
     "Karakter 3-gram örtüşmesi (Dice katsayısı)"),
    ("numeric",   "NUM", "Numeric",
     "Sayısal yakınlık: min(a,b) / max(a,b)"),
]


# ─── Stil ─────────────────────────────────────────────────────────────────────

_CSS = """
:root{--bg:#0d0f16;--card:#171a24;--card2:#1e2230;--border:#2a2f42;
--accent:#7c6cff;--green:#4ade80;--yellow:#facc15;--text:#e4e8f0;
--muted:#6b7590;--red:#f87171;--hyb:#a3e635}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);
font-family:'Segoe UI',system-ui,-apple-system,sans-serif;
line-height:1.55;padding:18px;font-size:14px}
h1{font-size:1.55rem;color:var(--accent);margin-bottom:2px;font-weight:700}
h2{font-size:1.05rem;margin-bottom:14px;font-weight:600}
h3{font-size:.9rem;margin-bottom:8px;color:var(--muted);font-weight:600;
text-transform:uppercase;letter-spacing:.5px}
.meta{color:var(--muted);font-size:.83rem;margin-bottom:20px}
.meta span{margin-right:18px}
.card{background:var(--card);border:1px solid var(--border);
border-radius:14px;padding:20px;margin-bottom:18px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:9px}
.feat{font-size:.82rem;padding:7px 10px;background:var(--card2);
border-radius:7px;border-left:2px solid var(--accent)}
.feat .k{color:var(--muted);font-size:.76rem;display:block}
.feat .v{font-weight:600}
.chips{display:flex;gap:9px;flex-wrap:wrap;margin-top:14px}
.chip{background:var(--card2);border-radius:8px;padding:6px 13px;font-size:.79rem}
.chip .l{color:var(--muted)}.chip .v{color:var(--green);font-weight:700}
.wchip{background:var(--card2);border:1px solid var(--border);border-radius:16px;
padding:4px 12px;font-size:.76rem;margin:3px;display:inline-block}
.wchip b{color:var(--accent)}
.mchip{background:#252a3d;border:1px solid var(--accent);border-radius:16px;
padding:4px 12px;font-size:.76rem;margin:3px;display:inline-block}
.mchip .f{color:var(--muted);font-family:Consolas,monospace;font-size:.7rem}

/* ── Ana tablo — tek ekrana sığacak şekilde sıkıştırılmış ── */
/* ── Ana tablo — kompakt ama esnek ── */
table{width:100%;border-collapse:collapse;font-size:.79rem}
th{background:#1a1e2c;color:var(--muted);text-align:left;padding:7px 6px;
border-bottom:1px solid var(--border);font-size:.67rem;white-space:nowrap;
text-transform:uppercase;letter-spacing:.2px}
td{padding:7px 6px;border-bottom:1px solid #1a1e2c;vertical-align:middle}
tbody tr.row:hover td{background:#1a1e2c}

/* Ürün adı tek satırda kalsın, taşarsa ... ile kesilsin */
#t td:nth-child(2){max-width:290px;overflow:hidden;
text-overflow:ellipsis;white-space:nowrap}
/* Skor sütunu — daire + sayı, dar */
#t th:nth-child(3),#t td:nth-child(3){white-space:nowrap;width:78px}
/* İşlemci sütunu — tam ad sığsın */
#t td:nth-child(9){max-width:190px;overflow:hidden;
text-overflow:ellipsis;white-space:nowrap}
/* Model + hibrit sütunları dar ve ortalı */
#t th:nth-child(n+10),#t td:nth-child(n+10){text-align:center;padding:7px 3px}
.tbl-wrap{overflow-x:auto;border-radius:8px}

/* Skor göstergesi — renkli daire + sayı (çubuk yerine, yer tasarrufu) */
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;
margin-right:6px;vertical-align:middle;
box-shadow:0 0 0 2px rgba(255,255,255,.05)}
.sc{font-weight:700;white-space:nowrap;font-size:.78rem;vertical-align:middle}
.mini{font-size:.7rem;white-space:nowrap;font-variant-numeric:tabular-nums}
.hyb-cell{font-size:.7rem;white-space:nowrap;
font-variant-numeric:tabular-nums;background:#161d15;text-align:center}
.rank{color:var(--muted);font-weight:700;white-space:nowrap;font-size:.72rem}
.price{color:var(--yellow);font-weight:600;white-space:nowrap;font-size:.72rem}
.list-price{color:#6b7590;text-decoration:line-through;
font-size:.62rem;display:block;line-height:1.1}
.disc-badge{background:#4ade80;color:#0d0f16;border-radius:3px;
padding:0 3px;font-size:.58rem;font-weight:700;margin-left:3px}
.local-rank{display:none;background:var(--accent);color:#fff;
border-radius:8px;padding:0 5px;font-size:.62rem;font-weight:700;
margin-left:3px;vertical-align:middle}

a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
details summary{cursor:pointer;color:var(--accent);font-size:.78rem;
padding:3px 0;list-style:none;user-select:none}
details summary::-webkit-details-marker{display:none}
details summary:before{content:'▸ ';transition:.2s}
details[open] summary:before{content:'▾ '}

/* ── Detay tablosu — genişleyebilir ── */
.dbox{margin:10px 0 14px 0;background:#12151f;border-radius:8px;
padding:14px;border:1px solid var(--border);overflow-x:auto}
.dbox table{font-size:.76rem;margin-bottom:14px;table-layout:auto;width:auto;
min-width:100%}
.dbox th{background:transparent;padding:5px 9px;font-size:.68rem;
white-space:nowrap}
.dbox td{padding:5px 9px;border-bottom:1px solid #1a1e2c;white-space:nowrap}
.dbox h4{font-size:.75rem;color:var(--muted);margin:0 0 8px 0;
text-transform:uppercase;letter-spacing:.4px}
.cname{color:var(--text);font-weight:600}
.cw{color:var(--muted);font-size:.72rem}

input{background:var(--card2);border:1px solid var(--border);color:var(--text);
border-radius:8px;padding:9px 14px;width:300px;font-size:.85rem;outline:none}
input:focus{border-color:var(--accent)}
.note{font-size:.77rem;color:var(--muted);margin-top:12px;line-height:1.7}
.note b{color:var(--text)}
footer{margin-top:30px;color:var(--muted);font-size:.78rem;text-align:center}
.formula{background:#12151f;border-radius:8px;padding:12px 16px;
font-family:'Consolas',monospace;font-size:.78rem;color:var(--muted);
margin-top:10px;line-height:1.8;border:1px solid var(--border)}
.formula b{color:var(--accent)}

th.sortable{cursor:pointer;user-select:none;transition:.15s}
th.sortable:hover{background:#242a3d;color:var(--accent)}
th.sortable:after{content:'⇅';opacity:.25;font-size:.8em;margin-left:1px}
th.sorted-desc{color:var(--accent);background:#242a3d}
th.sorted-desc:after{content:'▼';opacity:1}
th.sorted-asc{color:var(--accent);background:#242a3d}
th.sorted-asc:after{content:'▲';opacity:1}
th.hybrid-col{background:#1f2a1e;color:var(--hyb)}
th.sortable.hybrid-col:hover{background:#25321f;color:var(--green)}
th.hybrid-col.sorted-desc,th.hybrid-col.sorted-asc{
background:#25321f;color:var(--green)}
.col-group{font-size:.6rem;letter-spacing:.4px;text-align:center;
padding:3px 0;text-transform:uppercase;border-bottom:1px solid var(--border)}
.grp-model{background:#1a1e2c;color:var(--accent)}
.grp-hybrid{background:#1f2a1e;color:var(--hyb)}
.grp-none{background:transparent}

#sortinfo{display:none;background:#1a1e2c;border-left:3px solid var(--accent);
border-radius:6px;padding:9px 14px;font-size:.8rem;margin-bottom:12px}
.sorthint{font-size:.77rem;color:var(--muted);margin-bottom:10px}
.sorthint b{color:var(--accent)}
.warnbox{background:#2d2410;border-left:3px solid #facc15;border-radius:6px;
padding:11px 15px;font-size:.79rem;color:#e4e8f0;margin-bottom:14px;
line-height:1.65}
.warnbox b{color:#facc15}
.spread{display:flex;gap:18px;flex-wrap:wrap;font-size:.78rem;
color:var(--muted);margin-top:8px}
.spread b{color:var(--text)}
.legend{font-size:.7rem;color:var(--muted);margin-top:8px;line-height:1.8}
.legend code{background:#1e2230;border-radius:3px;padding:1px 5px;
color:var(--text);font-size:.68rem}
"""

_JS = """
// ─── Filtre ───────────────────────────────────────────────────────
function ft(){
  const q = document.getElementById('f').value.toLowerCase();
  document.querySelectorAll('#t>tbody>tr.row').forEach(r=>{
    const show = r.textContent.toLowerCase().includes(q);
    r.style.display = show ? '' : 'none';
    const d = r.nextElementSibling;
    if (d && d.classList.contains('detail')) d.style.display = show ? '' : 'none';
  });
}

// ─── Sıralama ─────────────────────────────────────────────────────
// "#" numarası SABİT kalır — sadece fiziksel sıra değişir.
let sortState = { col: null, dir: 'desc' };

function sortBy(colIndex, header){
  const tbody = document.querySelector('#t tbody');
  const rows = Array.from(tbody.querySelectorAll('tr.row'));

  if (sortState.col === colIndex){
    sortState.dir = sortState.dir === 'desc' ? 'asc' : 'desc';
  } else {
    sortState.col = colIndex;
    // Sapma sütununda düşük değer daha iyi → artan
    sortState.dir = (colIndex === 3) ? 'asc' : 'desc';
  }

  const pairs = rows.map(r => ({
    row: r,
    detail: (r.nextElementSibling &&
             r.nextElementSibling.classList.contains('detail'))
             ? r.nextElementSibling : null,
    val: parseFloat(
      (r.children[colIndex]?.textContent || '')
        .replace(/[±#→%\\s]/g, '')
        .replace(',', '.')
    )
  }));

  pairs.sort((a, b) => {
    const av = isNaN(a.val) ? -Infinity : a.val;
    const bv = isNaN(b.val) ? -Infinity : b.val;
    return sortState.dir === 'desc' ? bv - av : av - bv;
  });

  pairs.forEach(p => {
    tbody.appendChild(p.row);
    if (p.detail) tbody.appendChild(p.detail);
  });

  document.querySelectorAll('#t thead th.sortable').forEach(th => {
    th.classList.remove('sorted-asc', 'sorted-desc');
  });
  header.classList.add(sortState.dir === 'desc' ? 'sorted-desc' : 'sorted-asc');

  pairs.forEach((p, i) => {
    const badge = p.row.querySelector('.local-rank');
    if (badge){
      badge.textContent = '→' + (i + 1);
      badge.style.display = 'inline-block';
    }
  });

  const info = document.getElementById('sortinfo');
  if (info){
    const name = header.getAttribute('data-full') || header.textContent.trim();
    info.innerHTML = '<b>' + name + '</b> sütununa göre sıralandı (' +
      (sortState.dir === 'desc' ? 'yüksekten düşüğe' : 'düşükten yükseğe') +
      ')  ·  <span style="color:#6b7590">#numara = genel sıra, ' +
      '→numara = bu sütundaki sıra</span>';
    info.style.display = 'block';
  }
}

function resetSort(){
  const tbody = document.querySelector('#t tbody');
  const pairs = Array.from(tbody.querySelectorAll('tr.row')).map(r => ({
    row: r,
    detail: (r.nextElementSibling &&
             r.nextElementSibling.classList.contains('detail'))
             ? r.nextElementSibling : null,
    val: parseInt(r.getAttribute('data-rank'))
  }));
  pairs.sort((a, b) => a.val - b.val);
  pairs.forEach(p => {
    tbody.appendChild(p.row);
    if (p.detail) tbody.appendChild(p.detail);
    const badge = p.row.querySelector('.local-rank');
    if (badge) badge.style.display = 'none';
  });
  document.querySelectorAll('#t thead th.sortable').forEach(th => {
    th.classList.remove('sorted-asc', 'sorted-desc');
  });
  sortState = { col: null, dir: 'desc' };
  const info = document.getElementById('sortinfo');
  if (info) info.style.display = 'none';
}
"""


# ─── Ana fonksiyon ────────────────────────────────────────────────────────────

def generate(report: SearchReport, output_path: Path | None = None) -> Path:
    """SearchReport → HTML dosyası."""
    if output_path is None:
        PATHS["reports_dir"].mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = PATHS["reports_dir"] / f"rapor_{ts}.html"

    qp = report.query_product
    now = datetime.datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    models = report.models_used
    comps = report.components_used
    metrics = report.metrics_used

    hybrid_active = report.hybrid_enabled and any(
        r.hybrid_parts for r in report.results)

    # ── Göreceli skor hesabı ─────────────────────────────────────────────────
    _scores = [r.overall_score for r in report.results]
    _lo = min(_scores) if _scores else 0.0
    _hi = max(_scores) if _scores else 1.0
    _span = (_hi - _lo) or 1e-9

    def _relative(v: float) -> float:
        """0 = setteki en uzak, 1 = setteki en yakın."""
        return (v - _lo) / _span

    def _query_price() -> str:
        """Aranan ürünün fiyatı — indirim varsa liste fiyatıyla."""
        if not qp or not qp.price:
            return ""
        lp = getattr(qp, "list_price", "")
        if lp and getattr(qp, "has_discount", False):
            return (f'<span class="list-price" style="display:inline;'
                    f'margin-right:8px">{_esc(lp)}</span>{_esc(qp.price)}')
        return _esc(qp.price)

    # ── Aranan ürün özellikleri ──────────────────────────────────────────────
    feat_html = ""
    if qp:
        fields = [
            ("brand", "Marka"), ("model", "Model"), ("cpu", "İşlemci"),
            ("cpu_cores", "Çekirdek"), ("cpu_speed", "İşlemci Hızı"),
            ("cpu_cache", "Önbellek"), ("gpu", "Ekran Kartı"),
            ("gpu_vram", "VRAM"), ("gpu_vram_type", "VRAM Tipi"),
            ("ram", "RAM"), ("ram_type", "RAM Tipi"), ("ram_speed", "RAM Hızı"),
            ("storage", "Depolama"), ("screen_size", "Ekran"),
            ("resolution", "Çözünürlük"), ("panel_type", "Panel"),
            ("refresh_rate", "Yenileme"), ("os", "İşletim Sistemi"),
            ("battery", "Pil"), ("weight", "Ağırlık"),
            ("keyboard", "Klavye"), ("color", "Renk"),
            ("warranty", "Garanti"),
        ]
        for fk, label in fields:
            v = getattr(qp, fk, "")
            if v and str(v).strip() and str(v).strip().lower() not in ("yok", "."):
                feat_html += (f'<div class="feat"><span class="k">{_esc(label)}</span>'
                              f'<span class="v">{_esc(v)}</span></div>')

    # ── Parça metinleri ──────────────────────────────────────────────────────
    comp_text_html = ""
    for ck, txt in report.query_components.items():
        c = COMPONENT_MAP.get(ck)
        lbl = c.label if c else ck
        w = report.component_weights.get(ck, 1.0)
        comp_text_html += (
            f'<div class="feat" style="border-left-color:#facc15">'
            f'<span class="k">{_esc(lbl)} · ağırlık {w}</span>'
            f'<span class="v" style="font-size:.78rem;font-weight:400">'
            f'{_esc(txt)}</span></div>'
        )

    weight_html = "".join(
        f'<span class="wchip">'
        f'{_esc(COMPONENT_MAP[c].label if c in COMPONENT_MAP else c)} '
        f'<b>×{report.component_weights.get(c,1.0)}</b></span>'
        for c in comps
    )

    metric_html = "".join(
        f'<span class="mchip">{_esc(SIMILARITY_METRICS.get(m,{}).get("label", m))}'
        f'<br><span class="f">{_esc(SIMILARITY_METRICS.get(m,{}).get("formula",""))}</span>'
        f'</span>'
        for m in metrics
    )

    model_html = "".join(
        f'<span class="wchip">{_esc(m)} '
        f'<span class="cw">({_esc(_short_model(m))})</span> '
        f'<b>{report.per_model_timings.get(m,0):.0f}ms</b></span>'
        for m in models
    )

    # ── Ana tablo sütun başlıkları ───────────────────────────────────────────
    # İndeks: 0:# 1:Ürün 2:Skor 3:Sapma 4:Fiyat 5:GPU 6:RAM 7:Depo 8:CPU
    model_ths = "".join(
        f'<th class="sortable" data-full="{_esc(m)}" '
        f'title="{_esc(m)} — bu modele göre sırala" '
        f'onclick="sortBy({9 + i}, this)" style="'
        f'{"color:#7c6cff;font-weight:700" if m == "custom-word2vec" else ""}'
        f'">{_esc(_short_model(m))}</th>'
        for i, m in enumerate(models)
    )

    hybrid_ths = ""
    if hybrid_active:
        base_idx = 9 + len(models)
        hw = report.hybrid_weights or {}
        hybrid_ths = "".join(
            f'<th class="sortable hybrid-col" data-full="{_esc(lbl)}" '
            f'title="{_esc(lbl)} (×{hw.get(key, 0):.2f}) — {_esc(desc)}" '
            f'onclick="sortBy({base_idx + i}, this)">'
            f'{_esc(short)}</th>'
            for i, (key, short, lbl, desc) in enumerate(HYBRID_COLS)
        )

    n_left = 9
    group_row = (
        '<tr>'
        f'<th colspan="{n_left}" class="col-group grp-none"></th>'
        f'<th colspan="{len(models)}" class="col-group grp-model">'
        'Embedding Modelleri</th>'
        + (f'<th colspan="{len(HYBRID_COLS)}" class="col-group grp-hybrid">'
           'Hibrit</th>' if hybrid_active else "")
        + '</tr>'
    )

    total_cols = n_left + len(models) + (len(HYBRID_COLS) if hybrid_active else 0)

    # Detay tablosundaki hibrit sütunları (embedding hariç — "Emb. Ort." zaten var)
    hyb_detail_cols = [(k, l) for k, _s, l, _d in HYBRID_COLS if k != "embedding"]

    # ── Sonuç satırları ──────────────────────────────────────────────────────
    rows = ""
    for r in report.results:
        m = r.metadata
        _full_title = m.get("title", r.product_id)
        title = _esc(_full_title)[:60]
        url = m.get("url", "")
        tcell = (f'<a href="{_esc(url)}" target="_blank" '
                 f'title="{_esc(_full_title)}">{title}</a>'
                 if url else f'<span title="{_esc(_full_title)}">{title}</span>')

        rel = _relative(r.overall_score)
        c = _color(r.overall_score)
        rc = _rel_color(rel)

        # Ana tablo: model sütunları
        mtds = ""
        for mk in models:
            s = r.model_scores.get(mk)
            mtds += (f'<td class="mini" style="color:{_color(s)}">{s:.3f}</td>'
                     if s is not None else '<td class="mini">—</td>')

        # Ana tablo: hibrit sütunları
        hyb_tds = ""
        if hybrid_active:
            hp = r.hybrid_parts or {}
            for key, _s, _lbl, _d in HYBRID_COLS:
                v = hp.get(key)
                if v is None or not isinstance(v, (int, float)):
                    hyb_tds += '<td class="hyb-cell">—</td>'
                else:
                    hyb_tds += (f'<td class="hyb-cell" style="color:{_color(v)}">'
                                f'{v:.3f}</td>')

        # ── Detay: parça × (model + hibrit) ──────────────────────────────
        chead = "".join(
            f'<th style="text-transform:none;'
            f'{"color:#7c6cff;font-weight:700" if mk == "custom-word2vec" else ""}'
            f'">{_esc(_full_model(mk))}</th>'
            for mk in models
        )
        chead_hyb = ""
        if hybrid_active:
            chead_hyb = "".join(
                f'<th class="hybrid-col" style="text-transform:none">{_esc(l)}</th>'
                for _k, l in hyb_detail_cols
            )

        crows = ""
        for ck in comps:
            if ck not in r.component_scores:
                continue
            comp = COMPONENT_MAP.get(ck)
            lbl = comp.label if comp else ck
            cw = report.component_weights.get(ck, 1.0)
            avg = r.component_avg.get(ck, 0.0)

            ctds = ""
            for mk in models:
                s = r.component_scores[ck].get(mk)
                ctds += (f'<td class="mini" style="color:{_color(s)}">{s:.3f}</td>'
                         if s is not None else '<td class="mini">—</td>')

            # Bu parçanın hibrit bileşenleri
            htds = ""
            if hybrid_active:
                ch = r.component_hybrid.get(ck, {})
                for key, _l in hyb_detail_cols:
                    v = ch.get(key)
                    if v is None:
                        htds += '<td class="hyb-cell">—</td>'
                    else:
                        htds += (f'<td class="hyb-cell" style="color:{_color(v)}">'
                                 f'{v:.3f}</td>')

            crows += (
                f'<tr><td class="cname">{_esc(lbl)} <span class="cw">×{cw}</span></td>'
                f'<td class="mini" style="color:{_color(avg)};font-weight:700">'
                f'{avg:.3f}</td>{ctds}{htds}</tr>'
            )

        # Detay: metrik dağılımı
        metric_rows = ""
        if r.metric_breakdown:
            for mn, mv in r.metric_breakdown.items():
                lbl = SIMILARITY_METRICS.get(mn, {}).get("label", mn)
                metric_rows += (
                    f'<tr><td class="cname">{_esc(lbl)}</td>'
                    f'<td class="mini" style="color:{_color(mv)};font-weight:700">'
                    f'{mv:.4f}</td></tr>'
                )

        # Detay: hibrit hesaplama adımları
        hybrid_rows = ""
        if hybrid_active and r.hybrid_parts:
            hw = report.hybrid_weights or {}
            for key, short, lbl, desc in HYBRID_COLS:
                v = r.hybrid_parts.get(key)
                if v is None or not isinstance(v, (int, float)):
                    continue
                w = hw.get(key, 0)
                hybrid_rows += (
                    f'<tr><td class="cname">{_esc(lbl)} '
                    f'<span class="cw">({_esc(short)}) ×{w:.2f}</span></td>'
                    f'<td class="mini" style="color:{_color(v)};font-weight:700">'
                    f'{v:.4f}</td>'
                    f'<td class="mini" style="color:#6b7590">{v * w:.4f}</td>'
                    f'<td class="cw">{_esc(desc)}</td></tr>'
                )

        detail_extra = ""
        if metric_rows:
            detail_extra += (
                '<h4>Metrik Dağılımı</h4>'
                '<table><thead><tr><th>Metrik</th><th>Skor</th></tr></thead>'
                f'<tbody>{metric_rows}</tbody></table>'
            )
        if hybrid_rows:
            detail_extra += (
                '<h4>Hibrit Hesaplama (Genel)</h4>'
                '<table><thead><tr><th>Bileşen</th><th>Skor</th>'
                '<th>Katkı</th><th>Açıklama</th></tr></thead>'
                f'<tbody>{hybrid_rows}</tbody></table>'
                f'<div style="font-size:.75rem;color:#6b7590;margin-top:-6px">'
                f'Embedding (hibrit öncesi): <b style="color:#e4e8f0">'
                f'{r.embedding_score:.4f}</b> → Hibrit sonrası: '
                f'<b style="color:#a3e635">{r.overall_score:.4f}</b></div>'
            )

        # Detay tablosu başlığı — hibrit varsa iki katmanlı
        if hybrid_active:
            detail_head = f"""<tr>
<th rowspan="2" style="vertical-align:bottom">Parça</th>
<th rowspan="2" style="vertical-align:bottom">Emb.<br>Ort.</th>
<th colspan="{len(models)}" class="col-group grp-model">Embedding Modelleri</th>
<th colspan="{len(hyb_detail_cols)}" class="col-group grp-hybrid">Hibrit</th>
</tr>
<tr>{chead}{chead_hyb}</tr>"""
            detail_title = "Parça Bazlı Skorlar — Model + Hibrit"
        else:
            detail_head = f'<tr><th>Parça</th><th>Ortalama</th>{chead}</tr>'
            detail_title = "Parça × Model Skorları"

        rows += f"""<tr class="row" data-rank="{r.rank}">
<td class="rank">#{r.rank}<span class="local-rank"></span></td>
<td>{tcell}</td>
<td><span class="dot" style="background:{rc}" title="Bu sonuç setinde %{rel*100:.0f} yakınlık"></span><span class="sc" style="color:{c}">{r.overall_score:.3f}</span></td>
<td class="mini">±{r.std_dev:.3f}</td>
<td class="price">{_price_cell(m)}</td>
<td class="mini">{_esc(m.get('gpu',''))}</td>
<td class="mini">{_esc(m.get('ram',''))}</td>
<td class="mini">{_esc(m.get('storage',''))}</td>
<td class="mini<td class="mini" title="{_esc(m.get('cpu',''))}">{_esc(m.get('cpu',''))}</td>
{mtds}{hyb_tds}
</tr>
<tr class="detail"><td colspan="{total_cols}" style="padding:0 9px 12px 32px">
<details><summary>Parça bazlı benzerlik detayı</summary>
<div class="dbox">
<h4>{detail_title}</h4>
<table><thead>{detail_head}</thead>
<tbody>{crows}</tbody></table>
{detail_extra}
</div></details></td></tr>"""

    # ── Zamanlama ────────────────────────────────────────────────────────────
    t = report.timings
    tchips = "".join(
        f'<div class="chip"><span class="l">{lbl} </span>'
        f'<span class="v">{t.get(key,0):.1f} ms</span></div>'
        for lbl, key in [("Kazıma", "scrape_ms"), ("Normalize", "normalize_ms"),
                         ("Embedding", "embed_ms"), ("Arama", "search_ms"),
                         ("Birleştirme", "merge_ms"), ("TOPLAM", "total_ms")]
    )

    # ── Hibrit açıklama kartı ────────────────────────────────────────────────
    hybrid_note = ""
    hybrid_card = ""
    if report.hybrid_enabled:
        hw = report.hybrid_weights or {}
        terms = " + ".join(
            f"{lbl.lower()}×{hw.get(k, 0):.2f}" for k, _s, lbl, _d in HYBRID_COLS
        )
        hybrid_note = f"<br><b>5)</b> hibrit_skor = {terms}"

        hcards = "".join(
            f'<span class="mchip" style="border-color:#a3e635">'
            f'{_esc(lbl)} <span class="cw">({_esc(short)})</span> '
            f'<b style="color:#a3e635">×{hw.get(k, 0):.2f}</b>'
            f'<br><span class="f">{_esc(desc)}</span></span>'
            for k, short, lbl, desc in HYBRID_COLS
        )
        hybrid_card = f"""
<h3 style="margin-top:16px">Hibrit Bileşenler</h3>
<div style="margin-bottom:10px">{hcards}</div>
<div class="formula" style="border-color:#3a4a2f">
Embedding tek başına sayısal farkları zayıf ayırt eder —
<b>RTX 2050</b> ile <b>RTX 5060</b> metinsel olarak benzer görünür.<br>
Hibrit mod vektör benzerliğine üç ölçüt daha ekler:
<b>Jaccard</b> ortak kelime oranını, <b>N-gram</b> yazım benzerliğini,
<b>Numeric</b> ise sayısal büyüklük oranını ölçer.<br>
Bu üç ölçüt <b>her parça için ayrı ayrı</b> hesaplanır, sonra parça
ağırlıklarıyla ortalanır. Satır detayında hangi parçanın sayısal olarak
ne kadar uzak olduğu tek tek görülür.
</div>"""

    n_disc = sum(1 for r in report.results if r.metadata.get("has_discount"))

    # ── Sütun kısaltma açıklaması ────────────────────────────────────────────
    legend_models = " · ".join(
        f'<code>{_esc(_short_model(m))}</code> {_esc(m)}' for m in models
    )
    legend_hybrid = ""
    if hybrid_active:
        legend_hybrid = "<br>" + " · ".join(
            f'<code>{_esc(s)}</code> {_esc(l)}' for _k, s, l, _d in HYBRID_COLS
        )
    dot_legend = (
        '<b>Skor dairesi</b> — bu sonuç setindeki göreceli konum:&nbsp; '
        '<span class="dot" style="background:#4ade80"></span>çok yakın&nbsp;&nbsp; '
        '<span class="dot" style="background:#a3e635"></span>yakın&nbsp;&nbsp; '
        '<span class="dot" style="background:#facc15"></span>orta&nbsp;&nbsp; '
        '<span class="dot" style="background:#fb923c"></span>uzak'
        '<br><span style="opacity:.7">Dairenin üzerine gelince yüzde değeri '
        'görünür. Yanındaki sayı ham skordur.</span>'
    )
    legend_html = (f'<div class="legend">{dot_legend}<br><br>'
                   f'<b>Sütun kısaltmaları:</b><br>'
                   f'{legend_models}{legend_hybrid}</div>')

    # ── Skor dağılımı ────────────────────────────────────────────────────────
    warn_html = ""
    if _span < 0.15 and len(_scores) > 5:
        warn_html = f"""<div class="warnbox">
<b>⚠ Skorlar dar bir aralıkta ({_lo:.3f} – {_hi:.3f})</b><br>
Tüm ürünler aynı kategoride olduğu için embedding vektörleri birbirine yakın.
Mutlak skor "ne kadar benzer" değil, <b>"bu set içinde ne kadar yakın"</b> demektir.
Yanındaki <b>%</b> değeri göreceli konumu gösterir.<br>
{'' if report.hybrid_enabled else
 '<b>Öneri:</b> Arama sekmesinden <b>Hibrit Mod</b>u açın — sayısal '
 'benzerlik (RAM/VRAM/depolama oranları) eklenir, skorlar daha çok yayılır.'}
</div>"""

    spread_html = f"""<div class="spread">
<span>En yüksek: <b>{_hi:.4f}</b></span>
<span>En düşük: <b>{_lo:.4f}</b></span>
<span>Aralık: <b>{_span:.4f}</b></span>
<span>Ortalama: <b>{sum(_scores)/len(_scores):.4f}</b></span>
</div>""" if _scores else ""

    html_out = f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Laptop Benzerlik Raporu</title><style>{_CSS}</style></head><body>

<h1>Gaming Laptop Benzerlik Raporu</h1>
<div class="meta">
<span>{now}</span>
<span>{len(models)} model</span>
<span>{len(metrics)} metrik</span>
<span>{len(comps)} parça</span>
<span>{report.total_indexed} ürün tarandı</span>
<span>{report.total_found} sonuç</span>
{f'<span style="color:#4ade80">{n_disc} indirimli</span>' if n_disc else ''}
{'<span style="color:#a3e635">HİBRİT MOD</span>' if report.hybrid_enabled else ''}
</div>

<div class="card">
<h2>Aranan Ürün</h2>
<div style="margin-bottom:6px"><strong style="font-size:1rem">
{_esc(qp.title if qp else report.query_url)}</strong>
<span class="price" style="margin-left:12px;font-size:.9rem">{_query_price()}</span></div>
<a href="{_esc(report.query_url)}" target="_blank" style="font-size:.78rem">
{_esc(report.query_url)[:95]}</a>

<h3 style="margin-top:18px">Tüm Özellikler</h3>
<div class="grid">{feat_html}</div>

<h3 style="margin-top:18px">Vektör Uzayına Giren Parça Metinleri</h3>
<div class="grid">{comp_text_html}</div>

<div class="chips">{tchips}</div>
<div style="margin-top:12px">{model_html}</div>
</div>

<div class="card">
<h2>Hesaplama Yöntemi</h2>

<h3>Kullanılan Benzerlik Metrikleri ({len(metrics)})</h3>
<div style="margin-bottom:14px">{metric_html}</div>

<h3>Parça Ağırlıkları</h3>
<div style="margin-bottom:10px">{weight_html}</div>

<div class="formula">
<b>1)</b> Her model, her parçayı ayrı embed eder ve kendi vektör uzayında arar<br>
<b>2)</b> parça_skoru = seçili metriklerin ortalaması<br>
<b>3)</b> model_skoru = Σ(parça_skoru × ağırlık) ÷ Σ(ağırlık)<br>
<b>4)</b> embedding_skoru = tüm model skorlarının aritmetik ortalaması{hybrid_note}<br>
<b>·</b> sapma = modeller arası standart sapma (düşük = modeller hemfikir)
</div>
{hybrid_card}

<h3 style="margin-top:16px">Skor Dağılımı</h3>
{spread_html}
</div>

<div class="card">
<h2>Sonuçlar — Genel Skora Göre ({report.total_found})</h2>

{warn_html}

<div class="sorthint">
<b>Genel Skor</b>, <b>Sapma</b>, herhangi bir <b>model</b> veya
<b>hibrit</b> sütununa tıklayarak sıralayabilirsiniz.
Ürün numaraları (<b>#</b>) genel sıralamayı gösterir ve değişmez;
<b>→</b> rozeti o sütundaki sırayı gösterir.
Sütun başlığına fare ile gelirseniz tam adı görünür.
</div>

<div style="margin-bottom:12px;display:flex;gap:10px;align-items:center">
<input id="f" oninput="ft()" placeholder="Filtrele — marka, GPU, RAM, işlemci…">
<button onclick="resetSort()" style="background:#1e2230;color:#e4e8f0;
border:1px solid #2a2f42;border-radius:8px;padding:9px 16px;
font-size:.82rem;cursor:pointer">Genel Sıralamaya Dön</button>
</div>

<div id="sortinfo"></div>

<div class="tbl-wrap">
<table id="t"><thead>
{group_row}
<tr>
<th>#</th><th>Ürün</th>
<th class="sortable" data-full="Genel Skor" onclick="sortBy(2, this)">Skor</th>
<th class="sortable" data-full="Sapma" onclick="sortBy(3, this)">Sapma</th>
<th>Fiyat</th><th>GPU</th><th>RAM</th><th>Depo</th><th>İşlemci</th>
{model_ths}{hybrid_ths}
</tr></thead><tbody>{rows}</tbody></table></div>

{legend_html}

<div class="note">
<b>Skorlar göreceli okunmalı</b>: tüm ürünler aynı kategoride olduğu için
embedding skorları dar bir aralıkta toplanır. Skorun yanındaki <b>%</b>
bu sonuç setindeki konumu gösterir (100% = en yakın, 0% = en uzak).<br>
<b>Skor</b>: {'hibrit formülün sonucu' if report.hybrid_enabled
              else 'tüm modellerin ağırlıklı parça skorlarının ortalaması'} ·
<b>Sapma</b>: modeller arası standart sapma — düşükse modeller aynı sonuca varmış ·
<b>Fiyat</b>: üstü çizili değer liste fiyatı, yeşil rozet indirim oranı ·
Her satırdaki <b>"Parça bazlı benzerlik detayı"</b> bağlantısı, o ürünün
her parçası için her modelin verdiği skoru{', o parçanın Jaccard/N-gram/Numeric '
'değerlerini ' if report.hybrid_enabled else ' '}ve metrik dağılımını gösterir.
</div>
</div>

<footer>Laptop Finder · {now}</footer>
<script>{_JS}</script></body></html>"""

    output_path.write_text(html_out, encoding="utf-8")
    logger.info(f"Rapor: {output_path}")
    return output_path