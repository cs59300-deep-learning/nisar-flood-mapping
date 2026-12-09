#!/usr/bin/env bash
# Assemble the Docker build context for the demo app.
#
# The app code is on feature/webapp; the chips, labels and checkpoints are
# gitignored and live only in a working checkout. This script puts both in one
# directory so `docker build` can see them.
#
#     deploy/build_context.sh /tmp/nisar-ctx
set -euo pipefail

CTX="${1:?usage: build_context.sh <context-dir>}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRANCH="${APP_BRANCH:-origin/feature/webapp}"

rm -rf "$CTX"
mkdir -p "$CTX/runs/unet_resnet50/seed0" "$CTX/runs/unet_maxvit/seed0" "$CTX/data"

git -C "$REPO" archive "$BRANCH" src configs | tar -x -C "$CTX"

cp -R "$REPO/reports" "$CTX/reports"
mkdir -p "$CTX/docs"
cp -R "$REPO/docs/evidence" "$CTX/docs/evidence"
cp -R "$REPO/docs/findings" "$CTX/docs/findings"
cp -R "$REPO/data/chips" "$CTX/data/chips"
cp -R "$REPO/data/labels" "$CTX/data/labels"
cp -R "$REPO/data/gauge" "$CTX/data/gauge"
cp "$REPO/data/granule_manifest.csv" "$CTX/data/"
cp "$REPO/runs/unet_resnet50/seed0/best.pt" "$CTX/runs/unet_resnet50/seed0/"
cp "$REPO/runs/unet_maxvit/seed0/best.pt"   "$CTX/runs/unet_maxvit/seed0/"
find "$CTX/data" -name '*.aux.xml' -delete

cp "$REPO/deploy/Dockerfile" "$REPO/deploy/requirements-app.txt" \
   "$REPO/deploy/.dockerignore" "$CTX/"

echo "context ready: $CTX ($(du -sh "$CTX" | cut -f1))"
