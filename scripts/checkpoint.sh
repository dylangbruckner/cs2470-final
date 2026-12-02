#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MSG="${1:-checkpoint}"

# Pull results (best effort)
bash "$REPO_DIR/scripts/pull_results.sh" 2>/dev/null || true

# Index runs (best effort, script may not exist yet)
if [ -f "$REPO_DIR/scripts/index_runs.py" ]; then
    python3 "$REPO_DIR/scripts/index_runs.py" 2>/dev/null || true
fi

cd "$REPO_DIR"

# Stage everything respecting .gitignore
git add -A

# Check if there are changes to commit
if git diff --cached --quiet; then
    echo "Nothing to commit"
    exit 0
fi

git commit -m "$MSG"

# Push (non-fatal)
GIT_SSH_COMMAND="ssh -4 -o IPQoS=throughput" git push 2>/dev/null || {
    echo "Push failed (non-fatal, will retry next checkpoint)"
}

echo "Checkpoint complete: $MSG"
