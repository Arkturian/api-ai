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
# Probe als Benutzer der Unit (Kern api-ai, Kundenbox agentos-api-ai; API_AI_UNIT uebersteuert, #4784, #6832)
# Eine Unit ohne User= laeuft als root. Keine oder eine nicht lesbare Unit heisst dagegen: nicht geprueft, Abbruch.
UNIT=""
for u in ${API_AI_UNIT:-api-ai agentos-api-ai}; do
  L=$(systemctl show -p LoadState --value "$u") || { echo "systemctl show $u gescheitert" >&2; exit 1; }
  if [[ "$L" == loaded ]]; then UNIT=$u; break; fi
done
[[ -n "$UNIT" ]] || { echo "keine Unit der api-ai geladen (API_AI_UNIT setzen)" >&2; exit 1; }
DU=$(systemctl show -p User --value "$UNIT") || { echo "Benutzer von $UNIT nicht lesbar" >&2; exit 1; }
DU=${DU:-root}
DH=$(getent passwd "$DU" | cut -d: -f6) && [[ -n "$DH" ]] || { echo "Konto $DU von $UNIT gibt es nicht" >&2; exit 1; }
IST=$(sudo -n -u "$DU" env -i HOME="$DH" PATH=$BASIS/bin:/usr/bin:/bin "$BASIS/bin/claude" --version) \
  || { echo "claude startet nicht als $DU" >&2; exit 1; }
[[ " $IST " == *" $V "* ]] || { echo "claude meldet als $DU nicht die Fassung $V" >&2; exit 1; }
echo "Fassung als $DU: $IST"
