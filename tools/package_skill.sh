#!/usr/bin/env bash
# Build dist/regspill.skill: the skill folder plus copies of the tool, so it works on its own
# (e.g. uploaded as a Claude skill, or unzipped into ~/.claude/skills/).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/regspill/scripts" "$root/dist"
cp -r "$root/skills/regspill/." "$work/regspill/"
cp "$root/regspill.py" "$root/regspill_mcp.py" "$work/regspill/scripts/"
cp "$root/requirements.txt" "$work/regspill/scripts/"
rm -f "$root/dist/regspill.skill"
(cd "$work" && zip -qr "$root/dist/regspill.skill" regspill)
echo "built $root/dist/regspill.skill"
