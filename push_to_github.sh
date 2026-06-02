#!/usr/bin/env bash
#
# push_to_github.sh — one-time setup to publish Sentinel-Afrika to GitHub.
#
# PREREQUISITES
#   1. A GitHub account.
#   2. Either the GitHub CLI (`gh`) installed and authenticated (`gh auth login`),
#      OR an empty repo already created on github.com.
#
# USAGE
#   Option A (with GitHub CLI — easiest):
#       ./push_to_github.sh --gh <repo-name>
#       e.g. ./push_to_github.sh --gh sentinel-afrika
#
#   Option B (manual — you already made an empty repo on github.com):
#       ./push_to_github.sh --url https://github.com/<username>/<repo>.git
#
set -euo pipefail

MODE="${1:-}"
ARG="${2:-}"

if [[ -z "$MODE" ]]; then
  echo "Usage:"
  echo "  ./push_to_github.sh --gh <repo-name>            # uses GitHub CLI to create + push"
  echo "  ./push_to_github.sh --url <git-remote-url>      # push to an existing empty repo"
  exit 1
fi

# Initialize git if needed
if [[ ! -d .git ]]; then
  git init
  git branch -M main
fi

git add .
git commit -m "Sentinel-Afrika: African pharmacovigilance MVP" || echo "(nothing new to commit)"

case "$MODE" in
  --gh)
    if ! command -v gh >/dev/null; then
      echo "GitHub CLI (gh) not found. Install it (https://cli.github.com/) or use --url."
      exit 1
    fi
    # Creates the repo under your account and pushes in one step
    gh repo create "$ARG" --public --source=. --remote=origin --push
    echo "Done. Repo created and pushed."
    ;;
  --url)
    git remote add origin "$ARG" 2>/dev/null || git remote set-url origin "$ARG"
    git push -u origin main
    echo "Done. Pushed to $ARG"
    ;;
  *)
    echo "Unknown mode: $MODE (use --gh or --url)"
    exit 1
    ;;
esac
