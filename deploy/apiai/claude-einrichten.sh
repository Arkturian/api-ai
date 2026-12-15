#!/bin/bash
# #3658: Claude-CLI fuer den Dienst apiai, wie codex in 3165-einrichten.sh.
# Als root am Kern und im Kundenlauf, wiederholbar (Aktualisierung = erneut ausfuehren);
# legt /usr/local/lib/api-ai selbst an, wenn er fehlt.
# - eigene Programmkopie per npm unter /usr/local/lib/api-ai/claude-npm.XXXXXX,
#   Verweis /usr/local/lib/api-ai/claude, Aufruf /usr/local/lib/api-ai/bin/claude
# - Fassung aus deploy/apiai/claude-fassung (eine Zeile, wandert mit dem Release der
#   api-ai, #4784); CLAUDE_FASSUNG aus der Umgebung uebersteuert von Hand.
#   --nur-fassung gibt nur die aufgeloeste Fassung aus und aendert nichts.
# - root-eigen, fuer alle nur lesbar/ausfuehrbar; kein Home von alex im Pfad
set -euo pipefail
umask 077
BASIS=/usr/local/lib/api-ai
PROG=$BASIS/claude
FASSUNG_DATEI="$(dirname "$(readlink -f "$0")")/claude-fassung"
if [[ -n "${CLAUDE_FASSUNG:-}" ]]; then
  V=$CLAUDE_FASSUNG
elif [[ -r "$FASSUNG_DATEI" ]]; then
  V=$(tr -d '[:space:]' < "$FASSUNG_DATEI")
else
  echo "Claude-Fassung fehlt: $FASSUNG_DATEI nicht lesbar" >&2; exit 1
fi
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Claude-Fassung unklar: $V" >&2; exit 1; }
if [[ "${1:-}" == "--nur-fassung" ]]; then echo "$V"; exit 0; fi
# #4784: auf einer frischen Box fehlt $BASIS; mktemp legt nur das Blatt an
install -d -m 0755 -o root -g root "$BASIS"
IST=$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["version"])' "$PROG/package.json" 2>/dev/null || true)
if [[ "$IST" != "$V" ]]; then
  NEU=$(mktemp -d "$BASIS/claude-npm.XXXXXX")
  ( umask 022; npm install --global --prefix "$NEU" --no-fund --no-audit "@anthropic-ai/claude-code@$V" >/dev/null )
  chmod -R a+rX,go-w "$NEU"; chmod 755 "$NEU"
  ln -sfn "$NEU/lib/node_modules/@anthropic-ai/claude-code" "$PROG.neu" && mv -Tf "$PROG.neu" "$PROG"
  echo "installiert: $V in $NEU (vorher: ${IST:-keine})"
fi
install -d -m 0755 -o root -g root "$BASIS/bin"
B=$(python3 -I -c 'import json,sys;b=json.load(open(sys.argv[1])).get("bin");print(b["claude"] if isinstance(b,dict) else b)' "$PROG/package.json")
ln -sfn "$PROG/$B" "$BASIS/bin/claude.neu" && mv -Tf "$BASIS/bin/claude.neu" "$BASIS/bin/claude"
echo "Aufruf: $BASIS/bin/claude -> $(readlink -f "$BASIS/bin/claude")"
# Probe als Benutzer der Unit (Kern: apiai; Kundenbox mit API_AI_UNIT=agentos-api-ai, ohne User= dort root, #4784, #6832)
DU=$(systemctl show -p User --value "${API_AI_UNIT:-api-ai}" 2>/dev/null || true); DU=${DU:-root}
DH=$(getent passwd "$DU" | cut -d: -f6 || true)
echo "Fassung als $DU: $(sudo -n -u "$DU" env -i HOME="${DH:-/nonexistent}" PATH=$BASIS/bin:/usr/bin:/bin "$BASIS/bin/claude" --version 2>&1 | tail -1)"
