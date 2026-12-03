#!/bin/bash
# One-screen status for the optimization loop.
cd "$(dirname "$0")/.."
echo "== Loop"
pgrep -af "agent_loop.sh" | grep -v pgrep | head -1 || echo "loop NOT running"
L=$(ls -t results/agent_logs/loop_*.log 2>/dev/null | head -1); [ -n "$L" ] && tail -3 "$L"

echo; echo "== Agent (latest action)"
I=$(ls -t results/agent_logs/iter_*.json 2>/dev/null | head -1)
[ -n "$I" ] && python3 - "$I" <<'EOF'
import json, sys
last = "(no events yet)"
for line in open(sys.argv[1]):
    try: e = json.loads(line)
    except Exception: continue
    if e.get("type") == "assistant":
        for c in e["message"]["content"]:
            if c.get("type") == "tool_use": last = f'tool {c["name"]}: {json.dumps(c["input"])[:160]}'
            elif c.get("type") == "text": last = f'says: {c["text"][:160]}'
    elif e.get("type") == "result":
        last = f'FINISHED ({e.get("subtype")}): {str(e.get("result"))[:160]}'
print(last)
EOF

echo; ./scripts/status.sh 2>/dev/null | sed -n '/Queue/,$p' | head -8

echo; echo "== Experiments"
python3 - <<'EOF'
import json
for l in open("results/experiments.jsonl"):
    e = json.loads(l); m = e.get("metrics") or {}
    print(f'{e["exp_id"]:5} {str(e.get("verdict")):10} {str(m.get("geomean_speedup_vs_cuda","-")):>7}  {(e.get("hypothesis") or "")[:60]}')
EOF

echo; echo "== Leaderboard"; column -s, -t < results/leaderboard.csv