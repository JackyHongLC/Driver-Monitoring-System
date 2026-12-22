#!/bin/bash
set -eu
cd "$(dirname "$(readlink -f "$0")")"
mkdir -p results
exec 9>results/launch.lock
flock -n 9 || exit 0
url=http://127.0.0.1:8765/
ready() { curl -fsS --max-time 2 "$url" 2>/dev/null | grep -q '行車守護'; }
started=0
if ! ready; then
    started=1
    mode=()
    if [[ -d results/active-trt ]]; then
        mode=(--trt-dir results/active-trt)
    fi
    export YOLO_AUTOINSTALL=false OMP_NUM_THREADS=2
    nohup /usr/bin/python3 -u -m src.dashboard --device cuda:0 --distraction-backend yolo-pose "${mode[@]}" </dev/null >>results/server.log 2>&1 9>&- &
    pid=$!
    echo "$pid" >results/server.pid
    for i in {1..90}; do
        ready && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    if ! ready; then
        zenity --error --text="行車守護啟動失敗，請查看 $PWD/results/server.log"
        exit 1
    fi
fi
exec 9>&-
# Reuse the active dashboard so a second click does not pause its cameras.
if [[ $started == 0 ]] && /usr/bin/python3 - <<'PY'
import gi
gi.require_version('Wnck', '3.0')
gi.require_version('Gtk', '3.0')
from gi.repository import Gtk, Wnck, GdkX11, Gdk
screen = Wnck.Screen.get_default()
screen.force_update()
for window in screen.get_windows_stacked()[::-1]:
    if window.get_name() == '行車守護 - Chromium':
        window.activate(GdkX11.x11_get_server_time(Gdk.get_default_root_window()))
        Gdk.flush()
        break
else:
    raise SystemExit(1)
PY
then exit 0; fi
exec /snap/bin/chromium "$url"
