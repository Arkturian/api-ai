#!/bin/bash
# deploy/install.sh — installiert api-ai nach /opt/api-ai aus der root-eigenen Kopie eines main-Stands
# (#5498, Teil von #5384, Reihe 0). Vorlage: 3d-api deploy/install.sh (#5409).
#
# Aufruf am Kern nur durch `/usr/local/sbin/agentos-deploy api-ai <commit>`: als root, cwd ist die frische, root-eigene
# Kopie /usr/local/src/api-ai. Gelesen wird nur dieses cwd und die festen Ziele unten, nie der Runner-Baum. Als root
# laeuft nichts aus dem venv: pip laeuft als Dienstnutzer apiai und nur mit Wheels; Health wertet System-python3 aus.
#
# Warum /opt (#5384, #5409): Der alte Baum /var/www/api-ai.arkturian.com gehoerte github-runner. Jeder Job jedes Repos
# auf einem Kern-Runner konnte dort Code ablegen, der beim naechsten Neustart als apiai lief, mit allen Anbieter-
# Schluesseln und Budgets. Darum prueft das Skript vor jeder Aenderung die ganze Kette ueber Quelle und Ziel
# (kette_sicher): jedes Glied root-eigen, fuer niemanden sonst schreibbar, kein Verweis. Sonst Abbruch ohne Aenderung.
#
# Sollzustand:
#   - /opt/api-ai root 0755 ohne ACL. Darin app/ (Code, root D755/F644, BUILD_COMMIT), app.prev/ (der Vorstand) und
#     venv/ (root; nur fuer pip geht es an apiai und danach bei jedem Ausgang zurueck). fassung-venv/, ton-venv/ und
#     dfn-modell/ liegen daneben (Radio-Werkzeuge, #4054) und werden hier nie angefasst.
#   - Ausgeliefert wird nur die Allowlist AUSLIEFERN: main.py, ai/, static/ (realtime-test), tools/ (die Radio-Werkzeuge
#     startet der Dienst zur Laufzeit aus app/tools) und die beiden requirements-Dateien.
#   - Das venv entsteht aus requirements.lock: genau gepinnte Versionen, --no-deps, nur Wheels. requirements.txt bleibt
#     die Absicht (Kundeninstanzen loesen sie selbst auf); ein Paket-Update ist eine Aenderung an requirements.lock.
#   - Daten liegen ausserhalb (/var/lib/api-ai*, die Unit hat ProtectSystem=strict). Unit, Drop-ins, EnvironmentFile
#     und Wrapper in /usr/local/libexec/api-ai gehoeren dem Betrieb (Cloud-Operator); das Skript fasst sie nicht an.
#   - Das Skript liefert erst, wenn die Unit schon auf /opt/api-ai/app zeigt. Sonst Exit 2 ohne Aenderung: So kann der
#     Umzug nicht in eine Unit laufen, die noch den alten Baum startet.
#   - Ruhe vor dem Neustart: Ein Neustart beendet laufende CLI-Aufrufe (agy, codex) und narrate-Jobs. Das Skript wartet
#     bis RUHE_S Sekunden, bis keiner mehr laeuft. Bleibt es belegt, endet es mit Exit 1 ohne Tausch; hatte pip das
#     venv schon geaendert, kommen die Pakete des Vorstands zurueck. Nichts wird abgeschossen.
#   - Rueckweg: Meldet Health nicht status=healthy mit commit = HEAD, kommt app.prev zurueck, nach pip auch dessen
#     Pakete. Beim ersten Lauf nach /opt gibt es kein app.prev; dann fuehren die alten Drop-ins zurueck auf den alten
#     Baum (docs/INSTANZ.md, Rueckweg), bis er abgeraeumt ist.
#
# Exit: 0 installiert und gesund · 1 Schritt rot, belegt oder nicht gesund (Vorstand zurueck, soweit vorhanden) ·
#       2 Aufruf, Quelle, Kette, Nutzer oder Unit falsch, nichts geaendert.
# Testhaken API_AI_INSTALL_WURZEL (Praefix aller Ziele), API_AI_INSTALL_WARTEN (Health) und API_AI_INSTALL_RUHE
# (Ruhe) gelten nur ohne root; dann kommen die Werkzeuge aus PATH.
set -euo pipefail
umask 022
trap 'echo "install.sh: Schritt rot (Zeile $LINENO)" >&2; exit 1' ERR

DIENST=api-ai
NUTZER=apiai
HEALTH=http://127.0.0.1:8000/health
AUSLIEFERN=(main.py ai static tools requirements.txt requirements.lock)

if [ "$(id -u)" = 0 ]; then
  PATH=/usr/sbin:/usr/bin:/sbin:/bin
  unset API_AI_INSTALL_WURZEL API_AI_INSTALL_WARTEN API_AI_INSTALL_RUHE
  WURZEL=""; EIGNER=0; WARTEN=60; RUHE_S=240
else
  WURZEL="${API_AI_INSTALL_WURZEL:-}"
  [ -n "$WURZEL" ] || { echo "install.sh: nur als root ueber agentos-deploy" >&2; exit 2; }
  EIGNER="$(id -u)"; WARTEN="${API_AI_INSTALL_WARTEN:-60}"; RUHE_S="${API_AI_INSTALL_RUHE:-240}"
fi
export PATH
[[ "$WARTEN" =~ ^[0-9]{1,3}$ ]] || { echo "install.sh: API_AI_INSTALL_WARTEN ungueltig" >&2; exit 2; }
[[ "$RUHE_S" =~ ^[0-9]{1,4}$ ]] || { echo "install.sh: API_AI_INSTALL_RUHE ungueltig" >&2; exit 2; }

ZIEL="$WURZEL/opt/$DIENST"
APP="$ZIEL/app"
PREV="$ZIEL/app.prev"
VENV="$ZIEL/venv"
NARRATE="$WURZEL/var/lib/api-ai/narrate_jobs"
UNIT_WD="/opt/$DIENST/app"   # so steht es in der Unit, auch im Test ohne Praefix

# Ein Pfad ist unsicher, wenn er ein Verweis ist, weder root noch dem Eigner gehoert oder fuer Gruppe bzw. andere
# schreibbar ist. Ein ACL-Schreibrecht zeigt stat in der Gruppenstelle (Maske), es faellt also auf (/var/www: 775).
# Ein schreibbarer Ordner mit Sticky-Bit (/tmp) laesst niemanden fremde Eintraege umbenennen; der Eintrag darunter
# wird selbst geprueft.
unsicher() {
  local p=$1 u m
  [ -L "$p" ] && return 0
  u="$(stat -c %u "$p")" || return 0
  [ "$u" = 0 ] || [ "$u" = "$EIGNER" ] || return 0
  m="$(stat -c %a "$p")" || return 0
  if (( 8#$m & 8#022 )); then
    [ -d "$p" ] && (( 8#$m & 8#1000 )) || return 0
  fi
  return 1
}
kette_sicher() { # <pfad>: der Pfad und alle Ordner darueber bis /
  local p=$1
  while :; do
    if unsicher "$p"; then
      echo "install.sh: nicht sicher: $p ($(stat -c '%U:%G %a' "$p" 2>/dev/null || echo fehlt))" >&2
      return 1
    fi
    [ "$p" = / ] && return 0
    p="$(dirname "$p")"
  done
}

# 1. Quelle: nur die root-eigene Kopie. Jeder Eintrag darin (auch .git, git liest dessen config) gehoert root bzw. im
#    Test dem Eigner, ist fuer andere nicht schreibbar und kein Verweis.
QUELLE="$(pwd -P)"
if [ -z "$WURZEL" ] && [ "$QUELLE" != "/usr/local/src/$DIENST" ]; then
  echo "install.sh: cwd muss die root-eigene Kopie /usr/local/src/$DIENST sein, nicht $QUELLE" >&2; exit 2
fi
kette_sicher "$QUELLE" || { echo "install.sh: Quelle nicht root-eigen, nichts installiert" >&2; exit 2; }
SCHLECHT="$(find "$QUELLE" \( -type l -o \( \! -uid 0 \! -uid "$EIGNER" \) -o -perm /022 \) -print | head -5)"
if [ -n "$SCHLECHT" ]; then
  printf 'install.sh: in der Quelle Verweis, fremd oder schreibbar, nichts installiert:\n%s\n' "$SCHLECHT" >&2
  exit 2
fi
for f in "${AUSLIEFERN[@]}"; do
  [ -e "$QUELLE/$f" ] || { echo "install.sh: $f fehlt in $QUELLE" >&2; exit 2; }
done
COMMIT="$(GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -C "$QUELLE" rev-parse --verify --quiet 'HEAD^{commit}' \
  || true)"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "install.sh: $QUELLE ist kein Git-Stand" >&2; exit 2; }

# 2. Dienstnutzer und Unit. Den Nutzer legt das Skript nicht an: Er traegt Rechte in sudoers und Ablagen (#2937).
getent passwd "$NUTZER" >/dev/null || { echo "install.sh: Dienstnutzer $NUTZER fehlt" >&2; exit 2; }
UNIT_IST="$(systemctl show -p WorkingDirectory --value "$DIENST" || true)"
if [ "$UNIT_IST" != "$UNIT_WD" ]; then
  echo "install.sh: Unit $DIENST startet aus '${UNIT_IST:-?}', nicht aus $UNIT_WD; erst die Drop-ins umstellen" >&2
  exit 2
fi

# 3. Ziel: /opt/api-ai, root-eigen bis zur Wurzel. Fehlt es, entsteht es unter einem sicheren Ordner.
if [ -e "$ZIEL" ] || [ -L "$ZIEL" ]; then
  kette_sicher "$ZIEL" || { echo "install.sh: Ziel nicht sicher, nichts installiert" >&2; exit 2; }
else
  kette_sicher "$(dirname "$ZIEL")" || { echo "install.sh: Ort des Ziels nicht sicher, nichts installiert" >&2; exit 2; }
  mkdir -m 0755 "$ZIEL"
fi
setfacl -b "$ZIEL"
chmod 0755 "$ZIEL"
for p in "$APP" "$PREV" "$VENV"; do
  [ ! -L "$p" ] || { echo "install.sh: $p ist ein Verweis" >&2; exit 2; }
done

als_nutzer() { # Befehl als Dienstnutzer, mit leerer Umgebung und ohne pip-Konfiguration
  (cd / && runuser -u "$NUTZER" -- env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 \
    PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 "$@")
}
pip_lock() { # <lock-datei>: genau diese Versionen, ohne Aufloesung, nur Wheels
  als_nutzer "$VENV/bin/pip" install --quiet --no-cache-dir --no-deps --only-binary :all: -r "$1"
}

health_commit() { # <json> → druckt commit, wenn status=healthy und ein voller Hash; sonst nichts
  python3 -I -c 'import json, sys
try:
    d = json.loads(sys.argv[1])
except ValueError:
    sys.exit(0)
if not isinstance(d, dict) or d.get("status") != "healthy":
    sys.exit(0)
c = d.get("commit")
if isinstance(c, str) and len(c) == 40 and all(x in "0123456789abcdef" for x in c):
    print(c)' "$1"
}

gesund_mit() { # <commit> → 0, wenn Health ihn innerhalb von WARTEN s meldet
  local i antwort=""
  for i in $(seq 1 "$WARTEN"); do
    antwort="$(curl -sf --max-time 3 "$HEALTH" 2>/dev/null || true)"
    [ "$(health_commit "$antwort")" = "$1" ] && return 0
    sleep 1   # Warten auf den Start von uvicorn, kein Wiederholen eines Fehlers
  done
  echo "install.sh: Health ${antwort:-ohne Antwort}" | cut -c1-300 >&2
  return 1
}

# Laufende Arbeit, die ein Neustart abbrechen wuerde: ein CLI-Wrapper (nach Pfad, nicht nach Text, damit eine Suche
# nach dem Namen nicht zaehlt) oder ein narrate-Job im Zustand running.
belegt() {
  local wer
  wer="$(ps -eo args= | grep -E '(^|[ /])/usr/local/libexec/api-ai/(agy-als-dienst|codex-als-alex|codex-als-dienst)( |$)' \
    | head -3 || true)"
  if [ -z "$wer" ] && [ -d "$NARRATE" ]; then
    wer="$(grep -lE '"state"[[:space:]]*:[[:space:]]*"running"' "$NARRATE"/*.json 2>/dev/null | head -3 || true)"
  fi
  [ -n "$wer" ] || return 1
  BELEGT_DURCH="$wer"
  return 0
}
ruhe_abwarten() { # 0, sobald nichts laeuft; 1 nach RUHE_S Sekunden
  local i
  for i in $(seq 0 "$RUHE_S"); do
    belegt || return 0
    [ "$i" = "$RUHE_S" ] || sleep 1   # Warten auf das Ende laufender Arbeit, nicht auf einen Fehler
  done
  printf 'install.sh: nach %s s noch belegt:\n%s\n' "$RUHE_S" "$BELEGT_DURCH" | cut -c1-300 >&2
  return 1
}

NEU=""
pip_lief=0
venv_an_root() { if [ -d "$VENV" ] && [ ! -L "$VENV" ]; then chown -R root:root "$VENV" || true; fi; }
venv_vorstand() { # nach pip: die Pakete des laufenden Stands zurueck (nur, wenn es einen gibt)
  [ "$pip_lief" = 1 ] && [ -f "$1/requirements.lock" ] || return 0
  chown -R "$NUTZER:$NUTZER" "$VENV" || true
  pip_lock "$1/requirements.lock" || echo "install.sh: pip fuer den Vorstand rot, venv bleibt auf dem neuen Stand" >&2
  venv_an_root
}
# Ab hier aendert das Skript etwas: Der halbe neue Ordner geht weg, das venv gehoert bei jedem Ausgang wieder root.
trap 'rc=$?; [ -z "$NEU" ] || rm -rf "${NEU:?}"; venv_an_root; exit "$rc"' EXIT

# 4. Neuer Code in einem frischen Ordner (mktemp: kein vorher angelegter Name kann umlenken). Nur die Allowlist,
#    Rechte nach Vorgabe, nicht nach der Quelle; ohne -o/-g gehoert alles root.
NEU="$(mktemp -d "$ZIEL/.app-XXXXXX")"
(cd "$QUELLE" && rsync -rt --chmod=D755,F644 --exclude '__pycache__' -- "${AUSLIEFERN[@]}" "$NEU/")
printf '%s\n' "$COMMIT" > "$NEU/BUILD_COMMIT"
chmod 0644 "$NEU/BUILD_COMMIT"
chmod 0755 "$NEU"
chown -R root:root "$NEU"

# 5. Abhaengigkeiten vor dem Tausch, nur wenn sich das Lock aendert: als Dienstnutzer, genau gepinnt, nur Wheels.
if [ ! -x "$VENV/bin/pip" ] || ! cmp -s "$QUELLE/requirements.lock" "$APP/requirements.lock"; then
  if [ ! -x "$VENV/bin/pip" ]; then
    [ -d "$VENV" ] || mkdir -m 0755 "$VENV"
    chown -R "$NUTZER:$NUTZER" "$VENV"
    als_nutzer python3 -m venv "$VENV"
  fi
  chown -R "$NUTZER:$NUTZER" "$VENV"
  pip_lief=1
  # Die Kopie ist root und fuer andere lesbar: apiai liest requirements.lock dort, schreiben kann er sie nicht.
  pip_lock "$QUELLE/requirements.lock" || { echo "install.sh: pip rot, nichts getauscht" >&2; venv_vorstand "$APP"; exit 1; }
  venv_an_root
fi

# 6. Ruhe abwarten, dann tauschen. Belegt: nichts getauscht, Pakete des Vorstands zurueck.
if ! ruhe_abwarten; then
  echo "install.sh: belegt, nichts getauscht; spaeter erneut ausrollen" >&2
  venv_vorstand "$APP"
  exit 1
fi
rm -rf "$PREV"
if [ -d "$APP" ]; then mv -T "$APP" "$PREV"; fi
mv -T "$NEU" "$APP"
NEU=""

if systemctl restart "$DIENST" && gesund_mit "$COMMIT"; then
  echo "$DIENST installiert: $COMMIT als $NUTZER in $APP"
  exit 0
fi

# 7. Rueckweg.
trap - ERR
echo "install.sh: $COMMIT nicht gesund" >&2
if [ ! -d "$PREV" ]; then
  echo "install.sh: kein Vorstand in $ZIEL (erster Lauf); zurueck geht es ueber die alten Drop-ins (docs/INSTANZ.md)" >&2
  exit 1
fi
echo "install.sh: hole den Vorstand zurueck" >&2
rm -rf "$ZIEL/app.failed"
mv -T "$APP" "$ZIEL/app.failed"
mv -T "$PREV" "$APP"
venv_vorstand "$APP"
systemctl restart "$DIENST" || echo "install.sh: Neustart im Rueckweg rot" >&2
vorstand="$(cat "$APP/BUILD_COMMIT" 2>/dev/null || true)"
if [[ "$vorstand" =~ ^[0-9a-f]{40}$ ]] && gesund_mit "$vorstand"; then
  echo "install.sh: Vorstand gesund: $vorstand" >&2
fi
exit 1
