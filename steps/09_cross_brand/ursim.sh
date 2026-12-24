#!/usr/bin/env bash
# Start / stop / check URSim e-Series (UR5e) in Docker for milestone 09.
#   ./ursim.sh start   -> container "ursim09", ports mapped on localhost
#   ./ursim.sh power   -> power on + brake release via the dashboard server
#   ./ursim.sh status  -> robot mode / safety mode
#   ./ursim.sh stop    -> stop and remove the container (the image is kept)
# The image is x86 only: on Apple Silicon it runs under emulation (slow boot,
# ~1-2 min, and a looser real-time clock than a real controller).
# Ports: 29999 dashboard, 30001-30004 primary/secondary/realtime/RTDE, 6080 web VNC
# (open http://localhost:6080/vnc.html to see PolyScope).
set -euo pipefail
NAME=ursim09
IMAGE=universalrobots/ursim_e-series
HOST=127.0.0.1

dash() {  # send one dashboard command, print the reply
  python3 - "$1" <<'PY'
import socket, sys
s = socket.create_connection(("127.0.0.1", 29999), timeout=5)
s.recv(1024)  # welcome banner
s.sendall((sys.argv[1] + "\n").encode())
print(s.recv(1024).decode().strip())
PY
}

case "${1:-}" in
  start)
    docker run -d --rm --name "$NAME" --platform linux/amd64 -e ROBOT_MODEL=UR5 \
      -p 29999:29999 -p 30001-30004:30001-30004 -p 6080:6080 "$IMAGE" >/dev/null
    echo "waiting for the dashboard server (emulated boot, up to ~3 min)..."
    for _ in $(seq 1 180); do
      if dash "robotmode" >/dev/null 2>&1; then echo "URSim up"; exit 0; fi
      sleep 1
    done
    echo "URSim did not come up"; exit 1 ;;
  power)
    dash "power on"; sleep 3; dash "brake release"; sleep 3; dash "robotmode"; dash "safetystatus" ;;
  status)
    dash "robotmode"; dash "safetystatus" ;;
  stop)
    docker stop "$NAME" >/dev/null 2>&1 || true; echo "stopped (image kept)" ;;
  *)
    echo "usage: $0 start|power|status|stop"; exit 2 ;;
esac
