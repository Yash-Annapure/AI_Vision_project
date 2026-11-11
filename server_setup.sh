#!/usr/bin/env bash
# Run this on the data lab after every container restart (a restart wipes the home folder):
#     bash server_setup.sh
# Safe to run any time; it only repairs what is missing. Everything that must survive lives in ~/vault.
cd "$(dirname "$0")"
export UV_LINK_MODE=copy  # .venv (vault) and uv's cache (home) are on different disks

echo "== 1. Python environment (.venv in this repo, kept in vault)"
[ -x .venv/bin/python ] || uv venv .venv --python 3.11 --seed
.venv/bin/python -c "import torch" 2>/dev/null \
  || uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -c "import ipykernel" 2>/dev/null || uv pip install --python .venv ipykernel
# The experiment packages (SAM 2, MobileSAM, ...) come from each notebook's install step, same list on every machine.

echo "== 2. Jupyter kernel (the kernel list lives in the home folder, so it is re-made every time)"
.venv/bin/python -m ipykernel install --user --name ai-vision --display-name "Python (ai-vision)"

echo "== 3. GitHub login for pushing from here"
# The token is kept in ~/vault, outside the repo, so it never ends up in git.
CRED=~/vault/.git-credentials
if [ ! -s "$CRED" ]; then
  echo "No saved token yet. Make a fine-grained token on GitHub: only this repo, Contents = Read and write,"
  echo "expiry about 30 days. Typing the token is hidden."
  read -rp "GitHub username: " gh_user
  read -rsp "GitHub token: " gh_token; echo
  (umask 077; printf 'https://%s:%s@github.com\n' "$gh_user" "$gh_token" > "$CRED")
  unset gh_token
fi
chmod 600 "$CRED"
git config credential.helper "store --file $CRED"  # repo setting: lives in .git, which is in vault
[ -n "$(git config user.name)" ] || { read -rp "Name for commits made here: " n; git config user.name "$n"; }
[ -n "$(git config user.email)" ] || { read -rp "Email for commits (your GitHub noreply address works): " e; git config user.email "$e"; }

echo "== 4. Checks"
.venv/bin/python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT available')"
git ls-remote origin >/dev/null 2>&1 && echo "GitHub: token works" \
  || echo "GitHub: token NOT working (delete $CRED and run this again)"
