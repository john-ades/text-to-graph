#!/bin/zsh
set -eu
while ps -p 69572 -o command= | rg -q 'actions/windows.sh'; do sleep 3; done
r=logs/runs/20261203-v5-alternatives
o=build/v5-alternatives
mkdir -p "$o/iteration-three"
cp -R "$o/dev" "$o/iteration-three/"
cp -R "$o/windows" "$o/iteration-three/"
cp "$o/regression.json" "$o/iteration-three/"
zsh "$r/actions/develop.sh" > "$o/dev4.log" 2>&1
zsh "$r/actions/parse.sh" >> "$o/parse.log" 2>&1
