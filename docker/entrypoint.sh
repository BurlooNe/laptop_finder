#!/usr/bin/env bash
#
# Sanal ekranı ve noVNC köprüsünü ayağa kaldırır, sonra asıl komutu çalıştırır.
#   Xvfb        → belleğe çizen sahte X sunucusu
#   fluxbox     → pencere yöneticisi
#   x11vnc      → X ekranını VNC olarak yayınlar (5900)
#   websockify  → VNC'yi tarayıcıya taşır (6080)
#
set -euo pipefail

DISPLAY="${DISPLAY:-:99}"
SCREEN="${SCREEN:-1600x1000x24}"
NOVNC_PORT="${NOVNC_PORT:-6080}"
VNC_PORT="${VNC_PORT:-5900}"
DISPLAY_NUM="${DISPLAY#:}"
DISPLAY_NUM="${DISPLAY_NUM%%.*}"
export DISPLAY

cleanup() { pkill -P $$ >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM
# Bayat X kilidini temizle — konteyner temiz kapanmazsa Xvfb geride bırakır
# ve restart'ta "Server is already active for display 99" döngüsüne girer.
DISPLAY_NUM="${DISPLAY#:}"
DISPLAY_NUM="${DISPLAY_NUM%%.*}"
if [ -e "/tmp/.X${DISPLAY_NUM}-lock" ] || [ -e "/tmp/.X11-unix/X${DISPLAY_NUM}" ]; then
    echo "⚠ Bayat X kilidi temizleniyor (display :${DISPLAY_NUM})"
    pkill -f "Xvfb ${DISPLAY}" >/dev/null 2>&1 || true
    sleep 0.5
    rm -f "/tmp/.X${DISPLAY_NUM}-lock" "/tmp/.X11-unix/X${DISPLAY_NUM}"
fi

# ─── Bayat kilit dosyalarını temizle ──────────────────────────────────
# Konteyner temiz kapanmazsa (Ctrl+C, kill) Xvfb /tmp/.X99-lock dosyasını
# geride bırakır. Restart'ta /tmp silinmediği için "Server is already active
# for display 99" hatası verip sonsuz yeniden başlatma döngüsüne girer.
# Konteynerde bizden başka X sunucusu olmadığı için kilidi silmek güvenli.
if [ -e "/tmp/.X${DISPLAY_NUM}-lock" ] || [ -e "/tmp/.X11-unix/X${DISPLAY_NUM}" ]; then
    echo "⚠ Bayat X kilidi bulundu, temizleniyor (display :${DISPLAY_NUM})"
    pkill -f "Xvfb ${DISPLAY}" >/dev/null 2>&1 || true
    sleep 0.5
    rm -f "/tmp/.X${DISPLAY_NUM}-lock" "/tmp/.X11-unix/X${DISPLAY_NUM}"
fi

echo "▶ Xvfb başlatılıyor  (DISPLAY=$DISPLAY, ${SCREEN})"
Xvfb "$DISPLAY" -screen 0 "$SCREEN" -nolisten tcp -ac &

# Ekran hazır olana kadar bekle (en fazla ~10 sn)
for _ in $(seq 1 40); do
    if xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; then break; fi
    sleep 0.25
done
if ! xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; then
    echo "✖ Xvfb açılamadı." >&2
    exit 1
fi

echo "▶ fluxbox"
fluxbox >/dev/null 2>&1 &

echo "▶ x11vnc  (port $VNC_PORT)"
x11vnc -display "$DISPLAY" -forever -shared -nopw -quiet \
       -rfbport "$VNC_PORT" -bg >/dev/null 2>&1

echo "▶ noVNC   (port $NOVNC_PORT)"
websockify --web=/usr/share/novnc "$NOVNC_PORT" "localhost:$VNC_PORT" \
       >/dev/null 2>&1 &

echo ""
echo "  ✔ Arayüz hazır →  http://localhost:${NOVNC_PORT}"
echo "    (Connect'e bas, şifre yok)"
echo ""

exec "$@"