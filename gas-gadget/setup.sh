#!/usr/bin/env bash
set -euo pipefail

python3 -m pip install -r "$(dirname "$0")/requirements.txt"

if command -v anvil >/dev/null 2>&1 || [[ -x "$HOME/.foundry/bin/anvil" ]]; then
  echo "Anvil is already installed."
  exit 0
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required to install Foundry/Anvil." >&2
  exit 1
fi

curl -L https://foundry.paradigm.xyz | bash
"$HOME/.foundry/bin/foundryup"
echo "Installed Foundry/Anvil under $HOME/.foundry/bin."
