#!/bin/bash
# Double-click in Finder to launch the Vector DB tutorial on http://localhost:8501
cd "$(dirname "$0")"
export PATH="$HOME/.pyenv/shims:$HOME/.pyenv/bin:/usr/local/bin:/opt/homebrew/bin:$PATH"
if python3 -c "import streamlit, sentence_transformers, qdrant_client, pypdf" 2>/dev/null; then
  PY=python3
else
  if [ ! -x .venv/bin/python ]; then
    echo "First run: creating .venv and installing requirements (a few minutes, PyTorch is large)..."
    python3 -m venv .venv || exit 1
  fi
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt || { echo "pip install failed"; read -r; exit 1; }
  PY=.venv/bin/python
fi
echo "Using: $($PY -c 'import sys;print(sys.executable)')"
exec $PY -m streamlit run streamlit_app.py --server.port 8501 --server.headless true
