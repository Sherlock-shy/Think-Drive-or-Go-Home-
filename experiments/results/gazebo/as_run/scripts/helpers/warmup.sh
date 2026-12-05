#!/usr/bin/env bash
# Load llama3.2:3b in the host's Ollama before a run, from inside the ROS container, with the options of
# a real ask (num_ctx 4096 as LiveRanker sends), and keep it loaded for 60 min. Then show what is loaded.
curl -s -m 300 "$OLLAMA_HOST/api/generate" \
  -d '{"model":"llama3.2:3b","prompt":"Reply OK","stream":false,"keep_alive":"60m","options":{"num_ctx":4096,"num_predict":4}}' |
  python3 -c 'import json, sys
r = json.load(sys.stdin)
print("warm-up reply:", repr(r.get("response", "").strip()[:20]), "| load", round(r.get("load_duration", 0) / 1e9, 2),
      "s | total", round(r.get("total_duration", 0) / 1e9, 2), "s", "| error:", r.get("error"))'
curl -s -m 5 "$OLLAMA_HOST/api/ps" |
  python3 -c 'import json, sys
ms = json.load(sys.stdin)["models"]
print("loaded:", [(m["name"], m.get("expires_at", "")[:19], round(m.get("size_vram", 0) / 2**30, 2)) for m in ms] or "nothing")'
