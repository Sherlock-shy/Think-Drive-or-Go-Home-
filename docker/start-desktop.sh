#!/usr/bin/env bash
# Virtual X display + VNC + noVNC. Open http://localhost:6080/vnc.html on the host.
set -e

GEOMETRY="${VNC_GEOMETRY:-1600x900x24}"

if ! pgrep -x Xvfb >/dev/null; then
    rm -f /tmp/.X1-lock /tmp/.X11-unix/X1
    Xvfb :1 -screen 0 "$GEOMETRY" -nolisten tcp >/tmp/xvfb.log 2>&1 &
    for _ in $(seq 50); do [ -e /tmp/.X11-unix/X1 ] && break; sleep 0.1; done
    DISPLAY=:1 fluxbox >/tmp/fluxbox.log 2>&1 &
    x11vnc -display :1 -forever -shared -nopw -quiet -rfbport 5900 >/tmp/x11vnc.log 2>&1 &
    websockify --web /usr/share/novnc 6080 localhost:5900 >/tmp/novnc.log 2>&1 &
    echo "[tdgh] desktop: http://localhost:6080/vnc.html"
fi
