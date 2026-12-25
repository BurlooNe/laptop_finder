# syntax=docker/dockerfile:1
#
# laptop_finder — Tkinter masaüstü arayüzü + Playwright crawler
#
# Konteynerde ekran yoktur; bu yüzden imaj sanal bir X sunucusu (Xvfb) ve
# noVNC barındırır. Uygulama açıldığında arayüze tarayıcıdan bağlanılır:
#     http://localhost:6080
#
# Taban imaj olarak debian:bookworm-slim seçildi. python:3.11-slim'de
# tkinter yoktur ve apt'ten kurulan python3-tk, imajın /usr/local altındaki
# Python'ıyla eşleşmez. Sistem Python'u + venv bu sorunu ortadan kaldırır.

FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DISPLAY=:99 \
    SCREEN=1600x1000x24 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4

# ─── Sistem paketleri ─────────────────────────────────────────────────
#   python3-tk / tk / libtk8.6  → tkinter arayüzü
#   xvfb, x11vnc, novnc         → başsız sunucuda pencere + tarayıcı erişimi
#   fluxbox                     → pencere yöneticisi (başlık çubuğu, taşıma)
#   fonts-dejavu-core           → yazıların kare kutu görünmemesi için
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-tk \
        tk \
        libtk8.6 \
        libtcl8.6 \
        xvfb \
        x11vnc \
        x11-utils \
        fluxbox \
        novnc \
        websockify \
        ca-certificates \
        curl \
        fonts-dejavu-core \
    && ln -sf /usr/share/novnc/vnc.html /usr/share/novnc/index.html \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv "$VIRTUAL_ENV" \
    && pip install --no-cache-dir --upgrade pip setuptools wheel

WORKDIR /app

# ─── Bağımlılıklar ────────────────────────────────────────────────────
# Önce sadece requirements → kod değiştiğinde bu katman cache'ten gelir.
COPY requirements.docker.txt ./
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.docker.txt

# ─── Playwright + Chromium ────────────────────────────────────────────
# Crawler sekmesi için gerekli. Sadece arama/index kullanacaksan bu satırı
# yorum satırı yapıp imajı ~500 MB küçültebilirsin.
RUN playwright install --with-deps chromium

# ─── Uygulama kodu ────────────────────────────────────────────────────
COPY . .

# models/ index/ data/ .dockerignore ile imaja alınmaz; volume olarak bağlanır.
RUN mkdir -p /app/models/hf /app/index \
             /app/data/raw /app/data/processed \
             /app/reports /app/logs

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && chmod +x /usr/local/bin/entrypoint.sh

# noVNC arayüzü
EXPOSE 6080
# doğrudan VNC istemcisiyle bağlanmak isteyenler için
EXPOSE 5900

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fsS http://localhost:6080/ >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "run_gui.py"]
