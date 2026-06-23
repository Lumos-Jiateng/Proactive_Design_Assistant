#!/usr/bin/env bash
# Push code to GitHub via SSH (Lumos-Jiateng/Proactive_Design_Assistant).
#
# Prerequisites:
#   1. Repo must already exist at https://github.com/Lumos-Jiateng/Proactive_Design_Assistant
#   2. The SSH key ~/.ssh/id_ed25519_lumos must be added to the Lumos-Jiateng account.
#      Public key: run `cat ~/.ssh/id_ed25519_lumos.pub` to get it.
#      Add at: https://github.com/settings/keys  (while logged in as Lumos-Jiateng)
#
# Usage:
#   bash push_to_github.sh

set -euo pipefail

GITHUB_USER="Lumos-Jiateng"
REPO_NAME="Proactive_Design_Assistant"
# Uses the github-lumos host alias defined in ~/.ssh/config
REMOTE_URL="git@github-lumos:${GITHUB_USER}/${REPO_NAME}.git"

cd "$(dirname "$0")"

# ── Verify SSH auth ───────────────────────────────────────────────────────────
echo "Verifying SSH access to GitHub as ${GITHUB_USER} …"
SSH_OUTPUT=$(ssh -T git@github-lumos 2>&1 || true)
if echo "$SSH_OUTPUT" | grep -q "successfully authenticated"; then
  echo "  SSH OK: $SSH_OUTPUT"
else
  echo "Error: SSH authentication failed."
  echo "  Add this public key to https://github.com/settings/keys (logged in as ${GITHUB_USER}):"
  cat ~/.ssh/id_ed25519_lumos.pub
  exit 1
fi

# ── Stage all files (respects .gitignore) ────────────────────────────────────
git add .

if git diff --cached --quiet; then
  echo "Nothing to commit — working tree already clean."
else
  git commit -m "Initial commit: Proactive Design Assistant research code"
fi

# ── Set remote and push ───────────────────────────────────────────────────────
if git remote get-url origin &>/dev/null; then
  git remote set-url origin "$REMOTE_URL"
else
  git remote add origin "$REMOTE_URL"
fi

git branch -M main
git push -u origin main

echo ""
echo "Done! Repository live at: https://github.com/${GITHUB_USER}/${REPO_NAME}"
