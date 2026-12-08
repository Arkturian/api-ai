#!/bin/bash
# deploy/install.sh — installiert api-ai nach /opt/api-ai aus der root-eigenen Kopie eines main-Stands
# (#5498, Teil von #5384, Reihe 0). Vorlage: 3d-api deploy/install.sh (#5409); Zweitpruefung ReviewCodex 21941.
#
# Aufruf am Kern nur durch `/usr/local/sbin/agentos-deploy api-ai <commit>`: als root, cwd ist die frische, root-eigene
# Kopie /usr/local/src/api-ai. Gelesen wird nur dieses cwd und die festen Ziele unten, nie der Runner-Baum. Als root
# laeuft nichts aus einem venv: pip laeuft als Dienstnutzer apiai und nur mit Wheels; Health wertet System-python3 aus.
#
# Warum /opt (#5384, #5409): Der alte Baum /var/www/api-ai.arkturian.com gehoerte github-runner. Jeder Job jedes Repos
# auf einem Kern-Runner konnte dort Code ablegen, der beim naechsten Neustart als apiai lief, mit allen Anbieter-
# Schluesseln und Budgets.
#
# Ablauf:
#   1. Pruefen, ohne etwas zu schreiben: Quelle (Kette bis / root-eigen, nichts schreibbar, kein Verweis, Allowlist
#      vollstaendig, Git-Stand), Dienstnutzer, die WIRKSAME Unit (User=apiai, WorkingDirectory /opt/api-ai/app, genau
#      ein ExecStart mit /opt/api-ai/app/venv/bin/python -m uvicorn main:app, kein Pfad des alten Baums in Environment
#      und EnvironmentFiles) und das Ziel (Kette root-eigen, app und app.prev keine Verweise). Jede Abweichung: Exit 2,
#      nichts geaendert.
#   2. Neuer Stand in einem frischen mktemp-Ordner unter /opt/api-ai: nur die Allowlist AUSLIEFERN (main.py, ai/,
#      static/, tools/ mit den Radio-Werkzeugen, requirements.txt, requirements.lock), root D755/F644, BUILD_COMMIT.
#   3. Ein EIGENES venv je Release in <neu>/venv: angelegt als apiai, pip `--no-deps --only-binary :all:
#      --require-hashes -r requirements.lock` (genau die gepinnten Wheels mit Pruefsumme), danach root und geprueft
#      (kein fremder Eigner, nichts fuer Gruppe/andere schreibbar, Verweise nur in das venv oder auf /usr/bin/python3.x).
#      Ein vorhandenes venv wird nie benutzt oder veraendert. Gestartet wird nur mit `venv/bin/python -m …`; die
#      Konsolenskripte in venv/bin tragen den Bauort und werden nicht benutzt.
#   4. Ruhe: Ein Neustart beendet laufende CLI-Aufrufe (agy, codex) und narrate-Jobs. Bis RUHE_S Sekunden warten, bis
#      keiner mehr laeuft. Bleibt es belegt: Exit 1, der neue Ordner geht weg, am laufenden Stand ist nichts geaendert.
#   5. Tausch app → app.prev, neu → app, Neustart, Health mit status=healthy und commit = HEAD. Sonst kommt app.prev
#      zurueck, mit seinem eigenen venv (exakter Paketbestand des Vorstands); der rote Stand bleibt als app.failed.
#
# fassung-venv/, ton-venv/, dfn-modell/ und vorher/ in /opt/api-ai gehoeren anderen (Radio-Werkzeuge, Rueckweg des
# ersten Laufs) und werden hier nie angefasst. Unit, Drop-ins, EnvironmentFile und Wrapper in /usr/local/libexec/api-ai
# gehoeren dem Betrieb (Cloud-Operator). Beim ersten Lauf gibt es kein app.prev; dann fuehrt der Rueckweg-Drop-in des
# Betriebs auf die root-eigene Kopie /opt/api-ai/vorher (docs/INSTANZ.md, Rueckweg).
#
# Exit: 0 installiert und gesund · 1 Schritt rot, belegt oder nicht gesund (laufender Stand bzw. Vorstand bleibt) ·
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
ALTER_BAUM=/var/www/api-ai.arkturian.com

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
NARRATE="$WURZEL/var/lib/api-ai/narrate_jobs"
UNIT_WD="/opt/$DIENST/app"                       # so steht es in der Unit, auch im Test ohne Praefix
UNIT_ENV=/etc/api-ai/api-ai.env                  # die umgezogene .env, root 600 (Cloud-Operator)
UNIT_PROGRAMM="$UNIT_WD/venv/bin/python"
UNIT_ARGUMENTE="$UNIT_PROGRAMM -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 2"

nein() { echo "install.sh: $1, nichts geaendert" >&2; exit 2; }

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

# ---- 1. Pruefen, ohne zu schreiben ----------------------------------------------------------------------------------

QUELLE="$(pwd -P)"
if [ -z "$WURZEL" ] && [ "$QUELLE" != "/usr/local/src/$DIENST" ]; then
  nein "cwd muss die root-eigene Kopie /usr/local/src/$DIENST sein, nicht $QUELLE"
fi
kette_sicher "$QUELLE" || nein "Quelle nicht root-eigen"
SCHLECHT="$(find "$QUELLE" \( -type l -o \( \! -uid 0 \! -uid "$EIGNER" \) -o -perm /022 \) -print | head -5)"
[ -z "$SCHLECHT" ] || nein "in der Quelle Verweis, fremd oder schreibbar: $(echo "$SCHLECHT" | tr '\n' ' ')"
for f in "${AUSLIEFERN[@]}"; do
  [ -e "$QUELLE/$f" ] || nein "$f fehlt in $QUELLE"
done
# Jede Zeile des Locks mit Version traegt eine Pruefsumme (pip prueft sie mit --require-hashes zusaetzlich selbst).
grep -qE -- '--hash=sha256:[0-9a-f]{64}' "$QUELLE/requirements.lock" || nein "requirements.lock ohne Pruefsummen"
COMMIT="$(GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -C "$QUELLE" rev-parse --verify --quiet 'HEAD^{commit}' \
  || true)"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || nein "$QUELLE ist kein Git-Stand"

# Den Nutzer legt das Skript nicht an: Er traegt Rechte in sudoers und Ablagen (#2937).
getent passwd "$NUTZER" >/dev/null || nein "Dienstnutzer $NUTZER fehlt"

# Die wirksame Unit (Basis plus Drop-ins), in EINER Abfrage, die gelingen muss (ReviewCodex 21941/1, 21982): Jede
# Eigenschaft muss genau einmal kommen, eine fehlgeschlagene oder unvollstaendige Abfrage ist kein „alles gut“.
# EINZELN kommen genau einmal. MEHRFACH darf systemd auf mehrere Zeilen verteilen (EnvironmentFiles: eine Zeile je
# Datei, ExecStart: eine je Eintrag); sie werden gesammelt. ExecStart muss vorkommen.
EINZELN=(LoadState User WorkingDirectory)
MEHRFACH=(ExecStart Environment EnvironmentFiles)
UNIT_ROH="$(systemctl show "${EINZELN[@]/#/--property=}" "${MEHRFACH[@]/#/--property=}" "$DIENST" 2>/dev/null)" \
  || nein "Unit $DIENST nicht lesbar (systemctl show)"
declare -A UNIT=()
for k in "${MEHRFACH[@]}"; do UNIT[$k]=""; done
declare -A GESEHEN=()
while IFS= read -r zeile; do
  k="${zeile%%=*}"
  if [[ " ${EINZELN[*]} " == *" $k "* ]]; then
    [ -z "${GESEHEN[$k]+x}" ] || nein "Unit $DIENST: $k mehrfach in der Abfrage"
    UNIT[$k]="${zeile#*=}"
  elif [[ " ${MEHRFACH[*]} " == *" $k "* ]]; then
    UNIT[$k]+="${UNIT[$k]:+$'\n'}${zeile#*=}"
  else
    continue
  fi
  GESEHEN[$k]=1
done <<<"$UNIT_ROH"
# Jedes abgefragte Feld muss kommen (ReviewCodex 22052). systemd gibt Environment auch leer aus; EnvironmentFiles
# laesst es weg, wenn die Unit keine hat, und die api-ai hat immer welche. Fehlt eines, ist die Abfrage kein Beleg.
for k in "${EINZELN[@]}" "${MEHRFACH[@]}"; do
  [ -n "${GESEHEN[$k]+x}" ] || nein "Unit $DIENST: $k fehlt in der Abfrage"
done
# Die Umgebung der umgezogenen .env (#5498) muss geladen werden, als Datei ohne „-“ (Fehlen waere sonst still).
grep -qxF "$UNIT_ENV (ignore_errors=no)" <<<"${UNIT[EnvironmentFiles]}" \
  || nein "Unit $DIENST laedt $UNIT_ENV nicht (EnvironmentFile ohne -)"
# Und sie muss wirklich da sein (ReviewCodex 22060): systemd liest sie erst beim Start, dann scheiterten neuer Stand
# und Rueckweg an derselben Datei. Gelesen wird sie hier nicht, nur ihre Art, ihr Eigner und ihre Rechte.
ENV_DATEI="$WURZEL$UNIT_ENV"
[ -f "$ENV_DATEI" ] && [ ! -L "$ENV_DATEI" ] || nein "$UNIT_ENV fehlt oder ist keine normale Datei"
kette_sicher "$ENV_DATEI" || nein "$UNIT_ENV nicht sicher (Eigner root, fuer niemanden sonst schreibbar)"
# Geheimnisse (ReviewCodex 22064, 22091): genau einer der zwei vorgesehenen Vertraege, root:root 0600 oder
# root:apiai 0640, und keine erweiterten ACL-Eintraege (mit ACL zeigt die Gruppenstelle nur die Maske, die Gruppe
# allein belegt dann nicht, wer lesen darf).
ACL="$(getfacl --skip-base --absolute-names -- "$ENV_DATEI" 2>/dev/null)" || nein "ACL von $UNIT_ENV nicht lesbar"
[ -z "$ACL" ] || nein "$UNIT_ENV hat erweiterte ACL-Eintraege"
ENV_MODUS="$(stat -c %a "$ENV_DATEI")"
case "$ENV_MODUS" in
  600) ;;
  640) [ "$(stat -c %G "$ENV_DATEI")" = "$NUTZER" ] \
         || nein "$UNIT_ENV ist 0640, aber fuer die Gruppe $(stat -c %G "$ENV_DATEI") statt $NUTZER" ;;
  *) nein "$UNIT_ENV hat Modus $ENV_MODUS; erlaubt sind nur 0600 oder 0640 root:$NUTZER" ;;
esac
[ "${UNIT[LoadState]}" = loaded ] || nein "Unit $DIENST nicht geladen (${UNIT[LoadState]})"
[ "${UNIT[User]}" = "$NUTZER" ] || nein "Unit $DIENST laeuft nicht als $NUTZER (${UNIT[User]})"
[ "${UNIT[WorkingDirectory]}" = "$UNIT_WD" ] \
  || nein "Unit $DIENST startet aus '${UNIT[WorkingDirectory]}', nicht aus $UNIT_WD; erst die Drop-ins umstellen"
# Genau ein ExecStart, und zwar mit exakt diesem Programm (path, das systemd wirklich startet) und exakt diesen
# Argumenten. Format: { path=<programm> ; argv[]=<argumente> ; ignore_errors=… ; … }
[ "$(grep -o 'path=' <<<"${UNIT[ExecStart]}" | wc -l)" = 1 ] || nein "Unit $DIENST hat nicht genau ein ExecStart"
[[ "${UNIT[ExecStart]}" =~ ^\{\ path=([^ ]+)\ \;\ argv\[\]=(.*)\ \;\ ignore_errors= ]] \
  || nein "ExecStart der Unit nicht lesbar"
[ "${BASH_REMATCH[1]}" = "$UNIT_PROGRAMM" ] \
  || nein "ExecStart der Unit startet '${BASH_REMATCH[1]}', nicht $UNIT_PROGRAMM"
[ "${BASH_REMATCH[2]}" = "$UNIT_ARGUMENTE" ] \
  || nein "ExecStart der Unit hat die Argumente '${BASH_REMATCH[2]}', nicht '$UNIT_ARGUMENTE'"
for k in ExecStart Environment EnvironmentFiles; do
  [[ "${UNIT[$k]}" != *"$ALTER_BAUM"* ]] || nein "Unit $DIENST nennt in $k noch $ALTER_BAUM"
done

if [ -e "$ZIEL" ] || [ -L "$ZIEL" ]; then
  kette_sicher "$ZIEL" || nein "Ziel nicht sicher"
else
  kette_sicher "$(dirname "$ZIEL")" || nein "Ort des Ziels nicht sicher"
fi
for p in "$APP" "$PREV"; do
  [ ! -L "$p" ] || nein "$p ist ein Verweis"
  [ ! -e "$p" ] || kette_sicher "$p" || nein "$p nicht sicher"
done

# ---- Hilfen ---------------------------------------------------------------------------------------------------------

als_nutzer() { # Befehl als Dienstnutzer, mit leerer Umgebung und ohne pip-Konfiguration
  (cd / && runuser -u "$NUTZER" -- env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 \
    PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 "$@")
}

venv_vertrauenswuerdig() { # <venv>: alles root (bzw. im Test der Eigner), nichts schreibbar, Verweise nur nach innen
  local v=$1 l z
  [ -z "$(find "$v" ! -type l \( \( \! -uid 0 \! -uid "$EIGNER" \) -o -perm /022 \) -print -quit)" ] \
    || { echo "install.sh: venv mit fremdem Eigner oder schreibbar" >&2; return 1; }
  while IFS= read -r -d '' l; do
    z="$(realpath -e "$l" 2>/dev/null)" || { echo "install.sh: Verweis ohne Ziel: $l" >&2; return 1; }
    if [[ "$z" == "$v"/* ]]; then continue; fi
    [[ "$z" =~ ^/usr/bin/python3\.[0-9]+$ ]] && [ "$(stat -c %u "$z")" = 0 ] \
      || { echo "install.sh: Verweis aus dem venv hinaus: $l -> $z" >&2; return 1; }
  done < <(find "$v" -type l -print0)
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

# ---- 2. Neuer Stand -------------------------------------------------------------------------------------------------

NEU=""
# Ab hier wird geschrieben. Der halbe neue Ordner geht bei jedem Ausgang weg; am laufenden Stand aendert sich bis zum
# Tausch nichts.
trap 'rc=$?; [ -z "$NEU" ] || rm -rf "${NEU:?}"; exit "$rc"' EXIT

if [ ! -e "$ZIEL" ]; then mkdir -m 0755 "$ZIEL"; fi
setfacl -b "$ZIEL"
chmod 0755 "$ZIEL"
NEU="$(mktemp -d "$ZIEL/.app-XXXXXX")"
chmod 0755 "$NEU"
(cd "$QUELLE" && rsync -rt --chmod=D755,F644 --exclude '__pycache__' -- "${AUSLIEFERN[@]}" "$NEU/")
printf '%s\n' "$COMMIT" > "$NEU/BUILD_COMMIT"
chmod 0644 "$NEU/BUILD_COMMIT"
chown -R root:root "$NEU"

# ---- 3. Eigenes venv je Release -------------------------------------------------------------------------------------

mkdir -m 0755 "$NEU/venv"
chown "$NUTZER:$NUTZER" "$NEU/venv"
als_nutzer python3 -m venv "$NEU/venv"
# Die Kopie ist root und fuer andere lesbar: apiai liest requirements.lock dort, schreiben kann er sie nicht.
als_nutzer "$NEU/venv/bin/python" -m pip install --quiet --no-cache-dir --no-deps --only-binary :all: --require-hashes \
  -r "$QUELLE/requirements.lock" || { echo "install.sh: pip rot, nichts getauscht" >&2; exit 1; }
chown -R root:root "$NEU/venv"
chmod -R go-w "$NEU/venv"
venv_vertrauenswuerdig "$NEU/venv" || { echo "install.sh: venv nicht vertrauenswuerdig, nichts getauscht" >&2; exit 1; }

# ---- 4. Ruhe --------------------------------------------------------------------------------------------------------

if ! ruhe_abwarten; then
  echo "install.sh: belegt, nichts getauscht; spaeter erneut ausrollen" >&2
  exit 1
fi

# ---- 5. Tausch, Neustart, Rueckweg ----------------------------------------------------------------------------------

rm -rf "$PREV"
if [ -d "$APP" ]; then mv -T "$APP" "$PREV"; fi
mv -T "$NEU" "$APP"
NEU=""

if systemctl restart "$DIENST" && gesund_mit "$COMMIT"; then
  echo "$DIENST installiert: $COMMIT als $NUTZER in $APP"
  exit 0
fi

trap - ERR
echo "install.sh: $COMMIT nicht gesund" >&2
if [ ! -d "$PREV" ]; then
  echo "install.sh: kein Vorstand in $ZIEL (erster Lauf); zurueck geht es ueber den Rueckweg-Drop-in auf /opt/api-ai/vorher (docs/INSTANZ.md)" >&2
  exit 1
fi
echo "install.sh: hole den Vorstand zurueck" >&2
rm -rf "$ZIEL/app.failed"
mv -T "$APP" "$ZIEL/app.failed"
mv -T "$PREV" "$APP"
systemctl restart "$DIENST" || echo "install.sh: Neustart im Rueckweg rot" >&2
vorstand="$(cat "$APP/BUILD_COMMIT" 2>/dev/null || true)"
if [[ "$vorstand" =~ ^[0-9a-f]{40}$ ]] && gesund_mit "$vorstand"; then
  echo "install.sh: Vorstand gesund: $vorstand" >&2
fi
exit 1
