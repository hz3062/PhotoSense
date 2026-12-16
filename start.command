#!/bin/bash
# Run with bash start.command from the extracted folder.
set -e
cd "$(dirname "$0")"
exec > >(tee startup.log) 2>&1
trap 'echo "Startup stopped. Read the error above or open startup.log in the PhotoSense folder."' ERR
echo "1/3  Checking Python"
if [ ! -x .venv/bin/python ]; then
  py=""
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in [(3,11),(3,12)])' 2>/dev/null; then
      py="$candidate"
      break
    fi
  done
  if [ -z "$py" ]; then
    echo "Install Python 3.12 or 3.11 from python.org, reopen Terminal and run bash start.command again."
    exit 1
  fi
  if [ "$(uname -s)" = Darwin ] && [ "$("$py" -c 'import platform; print(platform.machine())')" = x86_64 ]; then
    echo "This Python is running as Intel x86_64. The pinned PyTorch version needs native Apple Silicon on macOS."
    echo "On Apple Silicon, reopen Terminal without Rosetta and use an arm64 Python. On an Intel Mac, use a supported Linux or Windows machine."
    exit 1
  fi
  "$py" -m venv .venv
fi
echo "2/3  Preparing the Python packages"
if ! cmp -s requirements.txt .venv/installed.txt; then
  if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ]; then
    .venv/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
  fi
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/installed.txt
fi
echo "3/3  Loading models. The first run downloads around 625 MiB. Leave Terminal running. Use Control-C to stop."
.venv/bin/python -u app.py --open-browser
