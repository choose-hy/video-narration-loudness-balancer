#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REPO_NAME="${1:-video-narration-loudness-balancer}"
read -r -p "GitHub username or organization: " USERNAME
if [[ -z "$USERNAME" ]]; then
  echo "GitHub username is required." >&2
  exit 1
fi

if [[ ! -d .git ]]; then
  echo "No local .git directory found. Initializing this project as an independent repository."
  git init -b main
fi

git status
python scripts/check_repo_ready.py

ORIGIN=""
if git remote get-url origin >/tmp/vnlb-origin.txt 2>/dev/null; then
  ORIGIN="$(cat /tmp/vnlb-origin.txt)"
  echo "Existing origin: $ORIGIN"
  read -r -p "Use existing origin? Type yes to continue: " CONFIRM
  if [[ "$CONFIRM" != "yes" ]]; then
    echo "Aborted." >&2
    exit 1
  fi
fi

git add .
git commit -m "chore: prepare v0.1.0-alpha public release"

if command -v gh >/dev/null 2>&1; then
  gh auth status
  if [[ -z "$ORIGIN" ]]; then
    gh repo create "$USERNAME/$REPO_NAME" --public --source=. --remote=origin --push
  else
    git push -u origin HEAD
  fi
else
  echo "gh CLI not found. Create https://github.com/$USERNAME/$REPO_NAME manually, then run:"
  echo "git remote add origin https://github.com/$USERNAME/$REPO_NAME.git"
  echo "git push -u origin HEAD"
fi

git tag v0.1.0-alpha
git push origin v0.1.0-alpha
