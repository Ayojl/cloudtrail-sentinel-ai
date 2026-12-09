#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d .git ]; then
  git init -b main
fi

git config user.name "Ayojl"
git config user.email "ayojl@users.noreply.github.com"
git add .
git commit -m "feat: PROJET 13 CloudTrail Sentinel (Rules + Isolation Forest + Random Forest + FastAPI + Streamlit)" || true
git branch -M main
git remote remove origin 2>/dev/null || true
git remote add origin "${1:-https://github.com/Ayojl/cloudtrail-sentinel.git}"
git push -u origin main --force
echo "Pushed successfully to https://github.com/Ayojl/cloudtrail-sentinel"
