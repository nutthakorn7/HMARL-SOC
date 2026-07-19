#!/usr/bin/env bash
# Sync the HMARL-SOC code to the Mac mini and print the launch command for the matrix.
# Prereqs on the mini: unlocked past FileVault, Remote Login ON, ssh key set up (Host 'macmini' in ~/.ssh/config).
set -uo pipefail
REMOTE="${REMOTE:-macmini}"
RDIR="${RDIR:-hmarl-soc-code}"          # lands in ~/hmarl-soc-code on the mini
LOCAL="$(cd "$(dirname "$0")" && pwd)"

echo ">> checking ssh to $REMOTE ..."
if ! ssh -o ConnectTimeout=8 "$REMOTE" 'echo ok:$(sysctl -n hw.model)' 2>/dev/null; then
  echo "!! cannot reach $REMOTE."
  echo "   1) unlock FileVault on the mini:  ssh pop7@Nutthakorns-Mac-mini.local  (type password)"
  echo "   2) System Settings > General > Sharing > Remote Login = ON"
  echo "   3) from here:  ssh-copy-id macmini"
  exit 1
fi

echo ">> rsync code -> $REMOTE:~/$RDIR/"
rsync -az --delete \
  --exclude 'checkpoints/' --exclude '__pycache__/' --exclude '*.pt' \
  --exclude '.DS_Store' --exclude 'wandb/' \
  "$LOCAL/" "$REMOTE:$RDIR/"

echo ">> checking python env on the mini"
ssh "$REMOTE" '
  if [ -d ~/.venvs/hmarl ]; then
    source ~/.venvs/hmarl/bin/activate && python3 -c "import torch;print(\"torch\",torch.__version__)"
  else
    echo "!! ~/.venvs/hmarl missing on mini — create it:"
    echo "   python3 -m venv ~/.venvs/hmarl && source ~/.venvs/hmarl/bin/activate && pip install -r ~/'"$RDIR"'/requirements.txt"
  fi'

cat <<EOF

Done syncing. To launch the full matrix on the mini (detached; survives disconnect + sleep):
  ssh $REMOTE 'cd $RDIR && source ~/.venvs/hmarl/bin/activate && WORKERS=4 PARALLEL=2 nohup ./run_matrix.sh > matrix.log 2>&1 &'

Quick A0-vs-A1 sanity first (2 seeds, ~1 hr each arm):
  ssh $REMOTE 'cd $RDIR && source ~/.venvs/hmarl/bin/activate && SEEDS="42 1" PARALLEL=2 WORKERS=4 nohup ./run_matrix.sh > matrix_smoke.log 2>&1 &'

Watch progress:
  ssh $REMOTE 'tail -f $RDIR/matrix.log'
Pull results back:
  rsync -az $REMOTE:$RDIR/checkpoints/matrix/ "$LOCAL/checkpoints/matrix_mini/"
EOF
