#!/bin/bash
# ChestXStudio (Study 4 research model) - double-click to start. Close this window to stop the app.
set -e
REPO="$HOME/Desktop/chestxray-vlm-latest"
MODEL="$HOME/Desktop/results-2/study4_app"
echo "ChestXStudio - research model, not for diagnosis"
if [ ! -d "$REPO/.git" ]; then
  echo "Downloading the app code (first time only)..."
  git clone -q --branch feat/data-integrity https://github.com/saadsadi0164/chestxray-VLM.git "$REPO"
fi
cd "$REPO"
git pull -q origin feat/data-integrity || echo "(offline: using the code already on this Mac)"
if [ ! -f "$REPO/.deps_ok" ] || [ requirements-backup.txt -nt "$REPO/.deps_ok" ]; then
  echo "Installing what the app needs (first time only, a few minutes)..."
  python3 -m pip install -q -r requirements-backup.txt && touch "$REPO/.deps_ok"
fi
if [ ! -f "$MODEL/vision_core.pt" ]; then
  echo "ERROR: the model is missing: $MODEL/vision_core.pt"; read -n 1 -s -r -p "Press any key to close"; exit 1
fi
echo "Starting... your browser will open at http://127.0.0.1:7860 in about 20 seconds."
BACKUP_MODEL_DIR="$MODEL" python3 app_backup.py
