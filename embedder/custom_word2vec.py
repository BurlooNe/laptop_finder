"""
embedder/custom_word2vec.py
============================
Sıfırdan yazılmış Skip-gram (Word2Vec) embedding modeli.

Hazır model kullanılmaz — tokenizasyon, vocabulary, negatif örnekleme,
eğitim döngüsü ve vektör çıkarımı elle yazılmıştır.

Mimari:
    girdi:  merkez kelime (one-hot yerine embedding lookup)
    çıktı:  bağlam kelimesi olasılığı

    center_id ──► [Embedding W_in]  ──► v_c  (d boyutlu)
    context_id ─► [Embedding W_out] ──► u_o  (d boyutlu)

    skor = v_c · u_o
    kayıp = -log σ(v_c·u_o) - Σ log σ(-v_c·u_neg)   (negative sampling)

Eğitim sonrası ürün vektörü = kelimelerinin ortalaması (IDF ağırlıklı).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from config.logger import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Metni küçük harfli token listesine böler."""
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


# ─── Vocabulary ───────────────────────────────────────────────────────────────

class Vocabulary:
    """
    Kelime ↔ id eşlemesi + frekans tabanlı negatif örnekleme tablosu.

    Args:
        min_count: Bu sayıdan az geçen kelimeler atılır
        subsample: Sık kelimeleri seyreltme eşiği (0 = kapalı)
    """

    def __init__(self, min_count: int = 2, subsample: float = 1e-3,
                 auto_subsample: bool = True) -> None:
        self.min_count = min_count
        self.subsample = subsample
        self.auto_subsample = auto_subsample
        self.word2id: dict[str, int] = {}
        self.id2word: list[str] = []
        self.counts: np.ndarray = np.array([])
        self.total_tokens: int = 0
        self._neg_table: np.ndarray = np.array([])
        self._keep_prob: np.ndarray = np.array([])

    def build(self, corpus: list[list[str]]) -> "Vocabulary":
        """Korpustan kelime dağarcığı kurar."""
        counter: Counter = Counter()
        for doc in corpus:
            counter.update(doc)

        kept = [(w, c) for w, c in counter.most_common() if c >= self.min_count]
        self.id2word = [w for w, _ in kept]
        self.word2id = {w: i for i, w in enumerate(self.id2word)}
        self.counts = np.array([c for _, c in kept], dtype=np.float64)
        self.total_tokens = int(self.counts.sum())

        self._build_neg_table()
        self._build_keep_prob()

        logger.info(
            f"Vocabulary: {len(self.id2word)} kelime, "
            f"{self.total_tokens} token (min_count={self.min_count})"
        )
        return self

    def _build_neg_table(self, table_size: int = 1_000_000) -> None:
        """
        Negatif örnekleme dağılımı: P(w) ∝ freq(w)^0.75

        0.75 üssü Mikolov'un ampirik bulgusu — nadir kelimelere
        düz frekansa göre daha fazla şans verir.
        """
        if len(self.counts) == 0:
            self._neg_table = np.array([], dtype=np.int64)
            return
        probs = self.counts ** 0.75
        probs = probs / probs.sum()
        self._neg_table = np.random.choice(
            len(self.counts), size=table_size, p=probs
        ).astype(np.int64)

    def _build_keep_prob(self) -> None:
        """
        Subsampling olasılığı: P(keep) = (√(f/t) + 1) × (t/f)

        Küçük korpuslarda agresif subsampling veriyi yok eder —
        bu yüzden korpus boyutuna göre eşik otomatik gevşetilir.
        """
        if self.subsample <= 0 or self.total_tokens == 0:
            self._keep_prob = np.ones(len(self.counts))
            return

        # Küçük korpusta subsampling'i gevşet veya kapat
        t = self.subsample
        if self.auto_subsample:
            if self.total_tokens < 50_000:
                self._keep_prob = np.ones(len(self.counts))
                logger.info(
                    f"Korpus küçük ({self.total_tokens} token) — "
                    "subsampling kapatıldı"
                )
                return
            elif self.total_tokens < 500_000:
                t = max(self.subsample, 1e-2)

        freq = self.counts / self.total_tokens
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (np.sqrt(freq / self.subsample) + 1) * (self.subsample / freq)
        self._keep_prob = np.clip(np.nan_to_num(p, nan=1.0), 0.0, 1.0)

    def encode(self, tokens: list[str]) -> list[int]:
        """Token listesini id listesine çevirir (bilinmeyenler atılır)."""
        return [self.word2id[t] for t in tokens if t in self.word2id]

    def sample_negatives(self, n: int) -> np.ndarray:
        """Negatif örnekleme tablosundan n kelime çeker."""
        if len(self._neg_table) == 0:
            return np.zeros(n, dtype=np.int64)
        idx = np.random.randint(0, len(self._neg_table), size=n)
        return self._neg_table[idx]

    def should_keep(self, word_id: int) -> bool:
        """Subsampling kararı."""
        if len(self._keep_prob) == 0:
            return True
        return random.random() < self._keep_prob[word_id]

    def __len__(self) -> int:
        return len(self.id2word)


# ─── Skip-gram Model ──────────────────────────────────────────────────────────

class SkipGramModel:
    """
    Negatif örneklemeli Skip-gram.

    İki ayrı embedding matrisi tutulur:
        W_in  (V × d) — merkez kelime vektörleri  ← nihai embedding bu
        W_out (V × d) — bağlam kelime vektörleri

    Eğitim: SGD, elle yazılmış gradyan hesabı (PyTorch opsiyonel).
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int = 128,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        # Xavier benzeri başlatma
        bound = 0.5 / dim
        self.W_in = rng.uniform(-bound, bound, (vocab_size, dim)).astype(np.float32)
        self.W_out = np.zeros((vocab_size, dim), dtype=np.float32)
        self.dim = dim
        self.vocab_size = vocab_size

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        """Sayısal olarak kararlı sigmoid."""
        out = np.empty_like(x, dtype=np.float64)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        exp_x = np.exp(x[~pos])
        out[~pos] = exp_x / (1.0 + exp_x)
        return out

    def train_pair(
        self,
        center: int,
        context: int,
        negatives: np.ndarray,
        lr: float,
    ) -> float:
        """
        Tek bir (merkez, bağlam) çifti için bir SGD adımı.

        Kayıp:
            L = -log σ(v_c·u_o) - Σ_neg log σ(-v_c·u_neg)

        Gradyanlar elle türetilmiştir:
            ∂L/∂v_c = Σ (σ(v_c·u_j) - label_j) × u_j
            ∂L/∂u_j = (σ(v_c·u_j) - label_j) × v_c

        Returns:
            Bu adımın kaybı
        """
        v_c = self.W_in[center]                       # (d,)
        targets = np.concatenate(([context], negatives))
        labels = np.zeros(len(targets), dtype=np.float64)
        labels[0] = 1.0                               # pozitif örnek

        u = self.W_out[targets]                       # (k+1, d)
        scores = u @ v_c                              # (k+1,)
        pred = self._sigmoid(scores)                  # (k+1,)

        err = pred - labels                           # (k+1,)

        grad_v = err @ u                              # (d,)
        grad_u = np.outer(err, v_c)                   # (k+1, d)

        self.W_in[center] -= (lr * grad_v).astype(np.float32)
        self.W_out[targets] -= (lr * grad_u).astype(np.float32)

        eps = 1e-10
        loss = -np.log(pred[0] + eps) - np.log(1 - pred[1:] + eps).sum()
        return float(loss)

    def get_vector(self, word_id: int) -> np.ndarray:
        return self.W_in[word_id]


# ─── Eğitilebilir Embedder ────────────────────────────────────────────────────

class CustomWord2Vec:
    """
    Uçtan uca kendi embedding modelim.

    Kullanım:
        model = CustomWord2Vec(dim=128, window=5, epochs=5)
        model.train(product_texts)
        model.save("models/custom_w2v")

        vec = model.encode("RTX 4060 16 GB DDR5")
    """

    def __init__(
        self,
        dim: int = 128,
        window: int = 5,
        negatives: int = 5,
        epochs: int = 5,
        lr: float = 0.025,
        min_lr: float = 0.0001,
        min_count: int = 2,
        subsample: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.window = window
        self.negatives = negatives
        self.epochs = epochs
        self.lr = lr
        self.min_lr = min_lr
        self.seed = seed

        self.vocab = Vocabulary(min_count=min_count, subsample=subsample)
        self.model: SkipGramModel | None = None
        self._idf: np.ndarray | None = None
        self._loss_history: list[float] = []

        random.seed(seed)
        np.random.seed(seed)

    # ── Eğitim ────────────────────────────────────────────────────────────────

    def train(
        self,
        documents: list[str],
        progress=None,
    ) -> "CustomWord2Vec":
        """
        Args:
            documents: Ürün metinleri
            progress:  callback(mesaj) — ilerleme bildirimi
        """
        say = progress or (lambda m: logger.info(m))

        corpus = [tokenize(d) for d in documents]
        self.vocab.build(corpus)

        if len(self.vocab) == 0:
            raise ValueError("Vocabulary boş — min_count'u düşürün.")

        self.model = SkipGramModel(len(self.vocab), self.dim, self.seed)
        self._compute_idf(corpus)

        encoded = [self.vocab.encode(doc) for doc in corpus]
        total_pairs = sum(max(0, len(d) * self.window * 2) for d in encoded)
        say(f"Eğitim başlıyor: {len(self.vocab)} kelime, "
            f"~{total_pairs:,} çift, {self.epochs} epoch")

        step = 0
        total_steps = max(total_pairs * self.epochs, 1)

        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            epoch_pairs = 0
            random.shuffle(encoded)

            for doc in encoded:
                # Subsampling
                kept = [w for w in doc if self.vocab.should_keep(w)]
                if len(kept) < 2:
                    continue

                for i, center in enumerate(kept):
                    # Dinamik pencere — yakın kelimelere daha fazla ağırlık
                    b = random.randint(1, self.window)
                    lo = max(0, i - b)
                    hi = min(len(kept), i + b + 1)

                    for j in range(lo, hi):
                        if j == i:
                            continue
                        context = kept[j]
                        negs = self.vocab.sample_negatives(self.negatives)

                        # Lineer öğrenme oranı azalması
                        progress_ratio = step / total_steps
                        cur_lr = max(
                            self.min_lr,
                            self.lr * (1.0 - progress_ratio)
                        )

                        loss = self.model.train_pair(center, context, negs, cur_lr)
                        epoch_loss += loss
                        epoch_pairs += 1
                        step += 1

            avg = epoch_loss / max(epoch_pairs, 1)
            self._loss_history.append(avg)
            say(f"  epoch {epoch}/{self.epochs}  "
                f"kayıp={avg:.4f}  çift={epoch_pairs:,}")

        say("Eğitim tamamlandı.")
        return self

    def _compute_idf(self, corpus: list[list[str]]) -> None:
        """Ürün vektörü oluştururken kullanılacak IDF ağırlıkları."""
        n_docs = len(corpus)
        df = np.zeros(len(self.vocab))
        for doc in corpus:
            for wid in set(self.vocab.encode(doc)):
                df[wid] += 1
        self._idf = np.log((1 + n_docs) / (1 + df)) + 1.0

    # ── Vektör Çıkarımı ───────────────────────────────────────────────────────

    def encode(self, text: str, use_idf: bool = True) -> np.ndarray:
        """
        Metni tek bir vektöre çevirir.

        Yöntem: kelime vektörlerinin IDF ağırlıklı ortalaması.
        Nadir kelimeler ("5060") yaygın olanlardan ("gb") daha etkili olur.
        """
        if self.model is None:
            raise RuntimeError("Model eğitilmemiş — önce train() çağırın.")

        ids = self.vocab.encode(tokenize(text))
        if not ids:
            return np.zeros(self.dim, dtype=np.float32)

        vecs = self.model.W_in[ids]                    # (k, d)

        if use_idf and self._idf is not None:
            w = self._idf[ids].reshape(-1, 1)          # (k, 1)
            vec = (vecs * w).sum(axis=0) / w.sum()
        else:
            vec = vecs.mean(axis=0)

        norm = np.linalg.norm(vec)
        return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)

    def encode_batch(self, texts: list[str], use_idf: bool = True) -> np.ndarray:
        """Toplu encode."""
        return np.vstack([self.encode(t, use_idf) for t in texts])

    # ── İnceleme ──────────────────────────────────────────────────────────────

    def collapse_score(self) -> float:
        """
        Vektör kollapsını ölçer.

        Tüm kelime vektörlerinin ortalama ikili cosine benzerliği.
        Sağlıklı model: 0.0 - 0.3
        Kollaps etmiş  : > 0.9  (tüm kelimeler aynı yöne bakıyor)

        Returns:
            Ortalama ikili benzerlik [0, 1]
        """
        if self.model is None:
            return 0.0
        W = self.model.W_in
        norms = np.linalg.norm(W, axis=1, keepdims=True)
        Wn = W / np.where(norms == 0, 1.0, norms)

        # Büyük vocab için örnekle
        n = len(Wn)
        if n > 500:
            idx = np.random.choice(n, 500, replace=False)
            Wn = Wn[idx]

        sim = Wn @ Wn.T
        np.fill_diagonal(sim, 0.0)
        k = len(Wn)
        if k < 2:
            return 0.0
        return float(sim.sum() / (k * (k - 1)))

    def health_check(self) -> dict:
        """
        Model sağlık raporu.

        Returns:
            {"collapse": float, "status": str, "vocab_size": int, ...}
        """
        c = self.collapse_score()
        if c > 0.85:
            status = "KOLLAPS — vektörler ayrışmamış"
        elif c > 0.5:
            status = "ZAYIF — daha fazla veri/epoch gerekli"
        elif c > 0.15:
            status = "İYİ"
        else:
            status = "ÇOK İYİ"

        losses = self._loss_history
        improving = (
            len(losses) >= 2 and losses[-1] < losses[0]
        )

        return {
            "collapse_score": round(c, 4),
            "status": status,
            "vocab_size": len(self.vocab),
            "dim": self.dim,
            "total_tokens": self.vocab.total_tokens,
            "loss_start": round(losses[0], 4) if losses else None,
            "loss_end": round(losses[-1], 4) if losses else None,
            "loss_improving": improving,
        }

    def most_similar(self, word: str, top_k: int = 10) -> list[tuple[str, float]]:
        """
        Bir kelimeye en yakın kelimeleri döner.
        Modelin gerçekten öğrenip öğrenmediğini görmenin en iyi yolu.
        """
        if self.model is None:
            raise RuntimeError("Model eğitilmemiş.")
        wid = self.vocab.word2id.get(word.lower())
        if wid is None:
            return []

        W = self.model.W_in
        norms = np.linalg.norm(W, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        Wn = W / norms

        q = Wn[wid]
        sims = Wn @ q
        sims[wid] = -np.inf

        top = np.argsort(sims)[::-1][:top_k]
        return [(self.vocab.id2word[i], float(sims[i])) for i in top]

    def analogy(self, a: str, b: str, c: str, top_k: int = 5) -> list[tuple[str, float]]:
        """
        a : b  ::  c : ?   analojisi

        Örnek: nvidia : rtx :: amd : ?  →  radeon
        """
        if self.model is None:
            raise RuntimeError("Model eğitilmemiş.")
        ids = [self.vocab.word2id.get(w.lower()) for w in (a, b, c)]
        if any(i is None for i in ids):
            return []

        W = self.model.W_in
        norms = np.linalg.norm(W, axis=1, keepdims=True)
        Wn = W / np.where(norms == 0, 1.0, norms)

        target = Wn[ids[1]] - Wn[ids[0]] + Wn[ids[2]]
        tn = np.linalg.norm(target)
        if tn > 0:
            target = target / tn

        sims = Wn @ target
        for i in ids:
            sims[i] = -np.inf

        top = np.argsort(sims)[::-1][:top_k]
        return [(self.vocab.id2word[i], float(sims[i])) for i in top]

    # ── Kayıt / Yükleme ───────────────────────────────────────────────────────

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)

        np.save(str(d / "W_in.npy"), self.model.W_in)
        np.save(str(d / "W_out.npy"), self.model.W_out)
        if self._idf is not None:
            np.save(str(d / "idf.npy"), self._idf)

        (d / "vocab.json").write_text(json.dumps({
            "id2word": self.vocab.id2word,
            "counts": self.vocab.counts.tolist(),
            "total_tokens": self.vocab.total_tokens,
            "min_count": self.vocab.min_count,
            "subsample": self.vocab.subsample,
        }, ensure_ascii=False), encoding="utf-8")

        (d / "config.json").write_text(json.dumps({
            "dim": self.dim,
            "window": self.window,
            "negatives": self.negatives,
            "epochs": self.epochs,
            "lr": self.lr,
            "loss_history": self._loss_history,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        logger.info(f"CustomWord2Vec kaydedildi: {d}")

    @classmethod
    def load(cls, directory: str | Path) -> "CustomWord2Vec":
        d = Path(directory)
        cfg = json.loads((d / "config.json").read_text("utf-8"))
        vjson = json.loads((d / "vocab.json").read_text("utf-8"))

        obj = cls(
            dim=cfg["dim"], window=cfg["window"],
            negatives=cfg["negatives"], epochs=cfg["epochs"], lr=cfg["lr"],
            min_count=vjson.get("min_count", 2),
            subsample=vjson.get("subsample", 1e-3),
        )

        obj.vocab.id2word = vjson["id2word"]
        obj.vocab.word2id = {w: i for i, w in enumerate(vjson["id2word"])}
        obj.vocab.counts = np.array(vjson["counts"])
        obj.vocab.total_tokens = vjson["total_tokens"]
        obj.vocab._build_neg_table()
        obj.vocab._build_keep_prob()

        obj.model = SkipGramModel(len(obj.vocab), cfg["dim"])
        obj.model.W_in = np.load(str(d / "W_in.npy"))
        obj.model.W_out = np.load(str(d / "W_out.npy"))

        idf_path = d / "idf.npy"
        if idf_path.exists():
            obj._idf = np.load(str(idf_path))

        obj._loss_history = cfg.get("loss_history", [])
        logger.info(f"CustomWord2Vec yüklendi: {d} ({len(obj.vocab)} kelime)")
        return obj

    @property
    def loss_history(self) -> list[float]:
        return self._loss_history