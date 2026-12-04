#!/bin/zsh
set -eu
r=logs/runs/20261203-v5-alternatives
o=build/v5-alternatives
while ps -p 70328 -o command= | rg -q 'history-parse.sh'; do sleep 3; done
shasum -a 256 -c "$r/working/frozen.sha256"
zsh "$r/actions/develop.sh" > "$o/final-dev.log" 2>&1
zsh "$r/actions/windows.sh" > "$o/final-windows.log" 2>&1
zsh "$r/actions/blind.sh" > "$o/fresh.log" 2>&1
