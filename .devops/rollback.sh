#!/usr/bin/env bash

#############################################
# Rollback Script
#
# Stellt den CODE einer früheren Sicherung wieder her, startet den Dienst neu
# und prüft /health (#4441). Nicht angefasst werden .env, venv und __pycache__:
# Konfiguration und Geheimnisse bleiben, wie sie sind (#3251), die venv passt
# zum laufenden Stand bzw. wird beim nächsten Deploy neu gebaut.
#
# Aufruf:
#   sudo .devops/rollback.sh                       # interaktiv auswählen
#   sudo .devops/rollback.sh --latest --yes        # jüngste Sicherung
#   sudo .devops/rollback.sh --backup <name> --yes # bestimmte Sicherung
#
# Wieder vor: dieselbe Aufruf mit der Sicherung "<prefix>-pre-rollback-<zeit>",
# die jeder Lauf vorher vom aktuellen Stand anlegt.
#
# Umgebung (Vorgaben passen zum Kern arkserver):
#   DEPLOY_PATH   /var/www/api-ai.arkturian.com
#   BACKUP_DIR    /var/backups
#   BACKUP_PREFIX api-ai            (so nennen deploy*.yml ihre Sicherungen)
#   SERVICE_NAME  api-ai
#   HEALTH_URL    http://127.0.0.1:8000/health
#   HEALTH_FRIST_S 60
#   RESTART_CMD   "systemctl restart $SERVICE_NAME"
#############################################

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

DEPLOY_PATH="${DEPLOY_PATH:-/var/www/api-ai.arkturian.com}"
BACKUP_DIR="${BACKUP_DIR:-/var/backups}"
BACKUP_PREFIX="${BACKUP_PREFIX:-api-ai}"
SERVICE_NAME="${SERVICE_NAME:-api-ai}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8000/health}"
HEALTH_FRIST_S="${HEALTH_FRIST_S:-60}"
RESTART_CMD="${RESTART_CMD:-systemctl restart $SERVICE_NAME}"

AUSWAHL=""
JA=0
while [ $# -gt 0 ]; do
  case "$1" in
    --latest) AUSWAHL="__latest__"; shift ;;
    --backup) AUSWAHL="${2:?--backup braucht einen Namen}"; shift 2 ;;
    --yes|-y) JA=1; shift ;;
    -h|--help) sed -n '3,27p' "$0"; exit 0 ;;
    *) echo -e "${RED}❌ Unbekannter Schalter: $1${NC}" >&2; exit 2 ;;
  esac
done

[ -d "$DEPLOY_PATH" ] || { echo -e "${RED}❌ DEPLOY_PATH fehlt: $DEPLOY_PATH${NC}" >&2; exit 1; }

echo -e "${YELLOW}🔙 Rollback Tool${NC}\n"

mapfile -t BACKUPS < <(ls -t "$BACKUP_DIR" | grep "^${BACKUP_PREFIX}-" || true)

if [ "${#BACKUPS[@]}" -eq 0 ]; then
  echo -e "${RED}❌ No backups found (${BACKUP_DIR}/${BACKUP_PREFIX}-*)${NC}" >&2
  exit 1
fi

if [ "$AUSWAHL" = "__latest__" ]; then
  SELECTED_BACKUP="${BACKUPS[0]}"
elif [ -n "$AUSWAHL" ]; then
  SELECTED_BACKUP=""
  for b in "${BACKUPS[@]}"; do [ "$b" = "$AUSWAHL" ] && SELECTED_BACKUP="$b"; done
  [ -n "$SELECTED_BACKUP" ] || { echo -e "${RED}❌ Sicherung nicht gefunden: $AUSWAHL${NC}" >&2; exit 1; }
else
  echo -e "${GREEN}Available backups:${NC}"
  for i in "${!BACKUPS[@]}"; do
    echo -e "  ${GREEN}[$i]${NC} ${BACKUPS[$i]}"
  done
  echo -ne "\n${YELLOW}Enter backup number to restore (0-$((${#BACKUPS[@]}-1))): ${NC}"
  read -r SELECTION
  if ! [[ "$SELECTION" =~ ^[0-9]+$ ]] || [ "$SELECTION" -ge ${#BACKUPS[@]} ]; then
    echo -e "${RED}❌ Invalid selection${NC}" >&2
    exit 1
  fi
  SELECTED_BACKUP="${BACKUPS[$SELECTION]}"
fi

BACKUP_PATH="$BACKUP_DIR/$SELECTED_BACKUP"

if [ "$JA" -ne 1 ]; then
  echo -e "\n${YELLOW}⚠️  You are about to rollback to: $SELECTED_BACKUP${NC}"
  echo -ne "${YELLOW}Continue? (y/n): ${NC}"
  read -r CONFIRM
  if [[ "$CONFIRM" != "y" ]]; then
    echo -e "${RED}❌ Rollback cancelled${NC}"
    exit 0
  fi
fi

TIMESTAMP=$(date -u +%Y%m%d-%H%M%S)
CURRENT_BACKUP="$BACKUP_DIR/${BACKUP_PREFIX}-pre-rollback-$TIMESTAMP"

echo -e "${YELLOW}💾 Backing up current code to $CURRENT_BACKUP ...${NC}"
# Nur Code: keine Kopie der .env mehr in /var/backups (#3251), venv bleibt am Ort.
mkdir -p "$CURRENT_BACKUP"
chmod 700 "$CURRENT_BACKUP"
rsync -rltp --exclude='/.env' --exclude='/venv/' --exclude='__pycache__/' \
  "$DEPLOY_PATH/" "$CURRENT_BACKUP/"

# -c: Inhalt vergleichen, nicht Größe+Zeit (cp -r setzt in Sicherungen die Kopierzeit).
# Besitzer wie der Zielordner (heute github-runner am Kern), nichts fest eingetragen.
BESITZER=$(stat -c '%U:%G' "$DEPLOY_PATH")

echo -e "${YELLOW}🔙 Restoring code from $SELECTED_BACKUP (owner $BESITZER) ...${NC}"
rsync -rltpc --delete --chown="$BESITZER" --chmod=go-w \
  --exclude='/.env' --exclude='/venv/' --exclude='__pycache__/' \
  "$BACKUP_PATH/" "$DEPLOY_PATH/"

echo -e "${YELLOW}♻️  Restarting: $RESTART_CMD${NC}"
bash -c "$RESTART_CMD"

echo -e "${YELLOW}🩺 Health: $HEALTH_URL (Frist ${HEALTH_FRIST_S}s)${NC}"
ENDE=$(( $(date +%s) + HEALTH_FRIST_S ))
until curl -fsS -m 5 -o /dev/null "$HEALTH_URL"; do
  if [ "$(date +%s)" -ge "$ENDE" ]; then
    echo -e "${RED}❌ Health nicht grün nach ${HEALTH_FRIST_S}s. Wieder vor: --backup $(basename "$CURRENT_BACKUP") --yes${NC}" >&2
    exit 3
  fi
  sleep 2
done

echo -e "${GREEN}✅ Rollback completed, health green ($(date -u +%H:%M:%SZ))${NC}"
echo -e "${GREEN}📍 Restored from: $BACKUP_PATH${NC}"
echo -e "${GREEN}💾 Current state saved: $CURRENT_BACKUP${NC}"
