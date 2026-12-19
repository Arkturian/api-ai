# api-ai auf einer Kundeninstanz

Was eine isolierte AgentOS-Instanz braucht, damit api-ai läuft — und
womit man prüft, dass sie wirklich isoliert ist.

## Ausliefern

```bash
git fetch --tags
git checkout tenant-release      # NICHT main, NICHT dev
```

`tenant-release` zeigt auf einen Stand, der auf der Föderation läuft und
dessen Tests grün sind. Der Tag wird bewegt, nicht neu erfunden.

## Pflicht-Umgebung

```bash
# --- Zugang -------------------------------------------------------------
API_ACCESS_KEY=<je Instanz erzeugen>       # openssl rand -hex 24
```

Ohne `API_ACCESS_KEY` antworten die Modellrouten (`/ai/chatgpt`, `/ai/claude`,
`/ai/gemini`, `/ai/grok`) einer Instanz mit eigener auth-api mit 503 (#3607), die
Bezahlpfade sind dann offen; der Start warnt laut ins Journal. **Je Instanz erzeugen, niemals aus einer
Vorlage erben** — sonst tragen alle Kunden denselben Schlüssel.

```bash
# --- Anbieter (nur was die Instanz nutzt) --------------------------------
OPENAI_API_KEY=…
ELEVENLABS_API_KEY=…          # TTS
MINIMAX_MULTIMODAL_API_KEY=…  # MiniMax
KLING_API_KEY=…               # Video
TENCENT_SECRET_ID=… TENCENT_SECRET_KEY=…   # 3D
```

Fehlende Anbieterschlüssel sind unkritisch: Der Dienst startet, und der
betroffene Endpunkt scheitert **laut** beim Aufruf (`openai_api_key_missing`
→ 500). Ein Fehlen ist sichtbar, nicht still.

```bash
# --- Fremde Dienste: MÜSSEN auf die lokale Instanz zeigen ----------------
CLOUD_API_URL=https://<lokal>
STORAGE_API_URL=https://<lokal>
STORAGE_API_KEY=<je Instanz>       # PFLICHT, siehe unten
KNOWLEDGE_API_URL=https://<lokal>   # ohne Wert: knowledge_query aus
ARTRACK_API_URL=https://<lokal>     # ohne Wert: pois_near und osm_nearby aus
```

Eine Instanz mit eigener auth-api faellt bei Knowledge und ArTrack nicht auf uns
zurueck (#3604): Ohne eigenen Wert sind die Werkzeuge aus und melden
`status: unavailable`, die Koordinaten gehen nirgends hin.

**`STORAGE_API_KEY` ist Pflicht, auch wenn die Instanz Storage nicht nutzt.**
Ist er unbesetzt, greift ein fest eingebauter Rückfallwert, und die Instanz
meldet sich mit dem Schlüssel des Betreibers gegen dessen storage-api an —
still, mit einer einzigen Warnzeile.

```bash
# --- Eigene auth-api: PFLICHT auf jeder Instanz (seit fffc7f3, 16.11.) ---
REALTIME_AUTH_ISSUER=<kunde>.example.com
REALTIME_AUTH_JWKS_URL=http://127.0.0.1:8010/api/v1/auth/.well-known/jwks.json
REALTIME_AUTH_GRANT_URL=http://127.0.0.1:8010/api/v1/auth/realtime-grant
AGENTOS_JWT_STATE_DIR=/var/lib/api-ai/agentos_jwt   # beschreibbar fuer den Dienst
```

Trotz des Namens gelten diese drei nicht mehr nur fuer Sprache. Ab
`fffc7f3` prueft api-ai **jedes** mitgeschickte JWT gegen sie (`agentos_jwt`):
/ai/jev, /ai/decisions, /ai/genimage (Zuordnung) und /ai/verbrauch (Admin-
Pruefung ueber `<GRANT_URL ohne letztes Segment>/me`). Die Widerrufsliste kommt
von `<JWKS_URL ohne letztes Segment>/revoked-agent-jtis`
(`AGENTOS_JWT_REVOCATION_URL` ueberschreibt).
**Fehlen alle drei, faellt die Instanz auf auth-api.arkturian.com zurueck:**
Sie nimmt dann JWTs des Betreibers an, holt Schluessel und Sperrliste bei ihm,
und /ai/verbrauch schickt das Bearer-Token des Kunden an die auth-api des
Betreibers. Das sieht im Code aus wie unser Kern, deshalb prueft es der Rollout.

**Fehlt nur ein Teil oder zeigt ein Wert auf den Betreiber (#3604):** Tausch und
Token-Pruefung sind aus, Antwort 503 `realtime_auth_unvollstaendig`, `/health`
meldet `realtime_auth: unvollstaendig`. Eine Adresse unter arkturian.com ist nur
erlaubt, wenn ihr Host der eigene Aussteller ist (z. B. `ele.arkturian.com`).

```bash
# --- Realtime (nur wenn Sprache genutzt wird) ---------------------------
REALTIME_PROFILE_ID=<profil[,profil]>
REALTIME_GRANT_SERVICE_KEY=<identisch mit der lokalen auth-api>
OPENAI_REALTIME_MONTHLY_BUDGET_EUR=<UNTER dem Guthaben des Kunden>
REALTIME_BUDGET_WINDOW=daily|monthly        # Vorgabe: daily
```

**Aussteller und Schlüsselquelle immer gemeinsam setzen.** Ein fremder
Aussteller mit fremder Schlüsselquelle ist eine Prüfung, die nur so
aussieht.

**Das Monatsbudget hat die Vorgabe 100.** Liegt das Guthaben des Kunden
darunter, bremst der Wächter erst, wenn das Anbieterkonto längst leer ist.

```bash
# --- Urteile (nur wenn genutzt, #3580) -----------------------------------
JEV_DEFAULT_ENGINE=jev|openai     # Vorgabe jev; "aus" kennt api-ai NICHT
TYPESAFE_API_KEY=…                # eigener Vertrag, sonst 503 typesafe_key_missing
# engine=openai (/ai/decisions) nutzt OPENAI_API_KEY der Instanz
```

„aus“ ist kein Wert fuer `JEV_DEFAULT_ENGINE` (unbekannte Werte laufen wie
`jev`). Abschalten heisst: den Aufrufer nicht anbieten (cloud-api/MCP) bzw.
ohne Schluessel lassen — dann antwortet api-ai laut mit 503.

```bash
# --- Textweg ueber den OpenAI-Schluessel (nur wenn genannt, #3640) -------
OPENAI_TEXT_DAILY_MAX_USD=0.5     # Pflicht fuer diesen Weg, ohne Wert 503
# OPENAI_TEXT_DAILY_MAX_REQUESTS=2000   # Vorgabe
```

`POST /ai/openai` laeuft ueber den `OPENAI_API_KEY` der Instanz (Responses API,
`gpt-6-luna`, `store: false`). Ohne Schluessel oder ohne gueltige Tagesgrenze
antwortet er 503, ein Rueckfall auf einen anderen Schluessel existiert nicht. Ist
die Grenze erreicht, kommt 429 mit `error: kontingent` und `resets_at`.

`GET /ai/wege` zeigt je Weg (`agy`, `codex`, `openai_schluessel`) den Zustand,
ohne Modellaufruf. Der Pfad verlangt den Betreiber- oder Instanzschluessel und
kennt keine Ausnahme fuer den eigenen Host. `/health` nennt die Wege bewusst nicht.

## Dienstbenutzer (#6832)

api-ai gehört nicht unter root. `deploy/apiai/dienstbenutzer.py` stellt eine Instanz auf den Benutzer `apiai` um, codex
läuft dann als `apiai-codex` mit eigener Anmeldung. Den Aufruf macht der Kundenlauf, als root auf der Box:

```bash
D="python3 -I deploy/apiai/dienstbenutzer.py"
$D einrichten --unit agentos-api-ai                               # ändert am laufenden Dienst nichts, wiederholbar
$D umschalten --unit agentos-api-ai --anmeldung verschieben       # oder: --anmeldung neu
$D pruefen    --unit agentos-api-ai                               # nur lesen, Exit 1 bei einem roten Punkt
$D zurueck    --unit agentos-api-ai                               # Rückweg
$D wrapper    --unit agentos-api-ai                               # nur Wrapper dieses Stands, vor jedem Neustart
```

- **`wrapper` (#7528):** Setzt die Wrapper unter `/usr/local/libexec/api-ai` aus den Vorlagen dieses Stands neu, aber nur
  die, die dort schon liegen (`codex-als-dienst`, `agy-als-dienst`), und nur wenn die Unit als `apiai` läuft. Sonst Exit 2
  ohne Änderung. Fehlt im Dienstmodus der codex-Wrapper, Exit 3. Benutzer, Ordner, sudoers und Konten bleiben `einrichten`
  vorbehalten. Der Kundenlauf ruft `wrapper` in jedem Lauf nach dem Einspielen des neuen Codes und vor dem Neustart, damit
  Code und Wrapper zusammen passen (#151: der Code ruft `bild-entfernen`, das erst der neue Wrapper kennt). Geht der
  Lauf zurück, bleibt der neue Wrapper stehen; er nimmt die Aufrufe des alten Codes weiter an (Test
  `test_neuer_wrapper_nimmt_die_aufrufe_des_alten_codes`).

- **`--anmeldung verschieben`** nur, wenn außer api-ai niemand die Anmeldung benutzt, auch nicht über einen Verweis. Einen
  laufenden fremden codex-Prozess mit derselben Datei erkennt die Vorprüfung, einen ruhenden Agenten nicht. Genommen wird
  die neuere Datei aus `/root/.codex` und `/root/.codex-text`. Kopiert wird nie: Das Refresh-Token rotiert, zwei Kopien
  entwerten sich gegenseitig.
- **`--anmeldung neu`**, wenn Agenten sie mitbenutzen, sie fehlt oder tot ist. Das codex-Konto von api-ai braucht dann eine
  eigene Anmeldung durch einen Menschen, bis dahin meldet `/ai/wege` `codex: nicht_angemeldet`. Soll es dabei bleiben,
  setzt `CODEX_AUTH_EXPECTED=false` in der `.env` `/health` `clis.codex.auth.expected` auf `false` (#7615).
- **Vorher ansehen** (im Container gemessen, 19.12.2026): Liegt `/root/.claude/.credentials.json` da und hat der Dienst kein
  `CLAUDE_CONFIG_DIR`, lehnt die Vorprüfung ab (Exit 2). Sind `/root` oder die `.env` für andere lesbar, wird die Prüfung
  nach dem Start rot und alles geht zurück (Exit 3). Richtig sind `/root` 0700 und `.env` 0600.
- **`--agy`** zusätzlich bei jedem Schritt, wenn `AGY_RUN_AS_USER` gesetzt ist. `/usr/local/lib/api-ai/agy` muss da sein.
- **Umgebung:** Die Werte für den Dienst stehen in `/etc/<unit>-dienstbenutzer.env`, nicht als `Environment=` im Drop-in.
  Die `.env` der Unit ist ein `EnvironmentFile` und hätte sonst Vorrang. `pruefen` liest am laufenden Hauptprozess nach,
  ob Kennung, Gruppen und Umgebung wirklich gelten, und an `/health`, ob codex im Dienst selbst startet.
- **Rückweg:** Er richtet sich nach dem, was wirklich daliegt, nicht nach dem letzten Schritt, und heilt auch einen harten
  Abbruch. Die Anmeldung geht in ihrer neuesten Fassung an den Ort zurück, von dem sie kam.
  - Liegt dort inzwischen eine andere oder fehlt sie an beiden Orten, lehnt `zurueck` ab, und der Dienst läuft weiter.
    Ein Mensch entscheidet dann, welche gilt, und entfernt die falsche. Überschrieben wird nie.
  - Liegt im Zustandsordner etwas, das root nicht gefahrlos umbesitzen kann, etwa eine Datei mit zwei Namen, lehnt er
    ebenso ab, bevor er den Dienst anhält.
  - Läuft nach dem Anhalten noch ein Prozess eines Dienstkontos, lässt sich einer nicht lesen oder taucht erst jetzt ein
    Konflikt auf, ändert er nichts und startet den Dienst wieder (Exit 4). War der Stand schon vorher nur halb, bleibt
    der Dienst stehen, bis `zurueck` durchläuft.
  - Bricht er mittendrin ab, ruft man `zurueck` einfach erneut auf. Er erkennt die eigene, auch die inzwischen erneuerte
    Anmeldung wieder und räumt nur eigene Zwischendateien weg.
  - Drop-in und Umgebungsdatei löscht er nur, wenn ihr Inhalt noch der geschriebene ist. Hat sie jemand geändert, lehnt er
    ab, solange der Dienst läuft. Gibt es einen der beiden Orte schon vorher, lehnt `umschalten` ab.
  - Dateien, die seit dem Umschalten neu oder ersetzt sind, gehören danach root und behalten ihre Rechte ohne setuid.
- **Exit:** 2 = abgelehnt, nichts geändert. 3 = gescheitert und von selbst zurückgerollt. 4 = der Vermerk liegt noch, ein
  Mensch muss hin und danach `zurueck` erneut aufrufen. Der Vermerk liegt in `/var/lib/api-ai-sicherung` (nur root) und
  enthält keine Anmeldung, nur ihren Abdruck.
- **Dienstkonten,** die es schon gibt, müssen getrennte Kennungen, die eigene Hauptgruppe und außer `apiai-cli` keine
  weitere Gruppe haben. Kein fremdes Konto darf in einer ihrer Gruppen sein, auch nicht über seine Hauptgruppe. Sonst lehnt
  schon `einrichten` ab.
- **Dateien, die der Prozess selbst liest** (Variablen mit einem Pfad, etwa ein Dienstausweis), müssen vorher für `apiai`
  lesbar sein. Sonst lehnt die Vorprüfung ab und nennt den Namen der Variable.
- **Claude:** Die Anmeldung unter `/var/lib/api-ai/.claude-letzte-stufe` geht mit an `apiai`.
- **Zähler und Kostenbuch** bleiben, nur der Besitzer wechselt.

Geprüft mit `tests/test_6832_dienstbenutzer.py` und mit echten Benutzern und sudo in `tools/probe_6832` (Container, ohne
systemd). Auf einer Instanz gefahren: `verschieben` (neoit). `neu` bisher nur im Container, auch mit drei laufenden Agenten
an derselben Anmeldung (#7615).

## Verify-Checkliste

Nach jedem Ausrollen, in dieser Reihenfolge:

```bash
# 1 Dienst lebt
curl -fsS http://127.0.0.1:8000/health

# 2 Sperre greift
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:8000/ai/chatgpt \
     -H 'Content-Type: application/json' -d '{"prompt":"x"}'
#   erwartet: 401   (200 = API_ACCESS_KEY fehlt, Instanz ist offen)

# 3 Realtime ist NICHT von der Sperre betroffen
curl -s -X POST http://127.0.0.1:8000/ai/realtime/token \
     -H 'Content-Type: application/json' -d '{"companion_mode":"arcturian"}'
#   erwartet: realtime_user_jwt_required
#   NICHT:    api_key_required   ← dann sperrt der Schlüssel den Browser aus

# 4 Umgebung im LAUFENDEN Prozess, nicht in der Datei
PID=$(systemctl show -p MainPID --value <dienst>)
tr '\0' '\n' < /proc/$PID/environ | grep -E '^(REALTIME_AUTH_|AGENTOS_JWT_|API_ACCESS_KEY|STORAGE_API_KEY)' | sed -E 's/=.*/=…/'
#   erwartet: REALTIME_AUTH_ISSUER, _JWKS_URL und _GRANT_URL alle drei gesetzt
```

Punkt 4 ist kein Formalismus: Eine Variable in der `.env`, die der Dienst
nie geladen hat, sieht bei jeder Dateiprüfung richtig aus.

### Isolationsprüfung

```bash
curl -s -X POST http://127.0.0.1:8000/ai/realtime/token \
     -H "Authorization: Bearer <JWT DES BETREIBERS>" \
     -H 'Content-Type: application/json' -d '{"companion_mode":"arcturian"}'
```

Er **muss** abgewiesen werden — und zwar am **Aussteller**. Kommt
`realtime_profile_misconfigured` oder ein anderer Konfigurationsfehler, ist
die Prüfung **nicht** bestanden: Sie ist an einem früheren Riegel gescheitert,
und über den Aussteller ist damit nichts bewiesen.

## Was auf einer Kundeninstanz NICHT gilt

- **Der GCP-Budget-Webhook** (`/ai/gemini/gcp-budget-webhook`) ist von der
  Zugangssperre ausgenommen, weil Google keinen Schlüssel tragen kann. Wer
  ihn nicht braucht, sollte den Pfad im vorgelagerten Server blockieren.
- **Die Text-CLI-Pfade** (`/ai/claude`, `/ai/chatgpt`, `/ai/gemini`,
  `/ai/grok`) laufen über Anmeldungen im Home des Dienstnutzers, nicht über
  Umgebungsvariablen. Ohne eigene Logins existieren diese Endpunkte auf der
  Instanz faktisch nicht.

## Gemini über den Kern (#3656, nur P3)

Eine Instanz ohne eigenes agy (P3) nutzt Gemini Hydrogen und Carbon über den Kern. Ohne `GEMINI_KERN_URL` ändert sich nichts.

| Variable | Bedeutung |
|---|---|
| `GEMINI_KERN_URL` | z. B. `https://api-ai.arkturian.com`. `/ai/gemini` reicht dann reine Textaufrufe an `<URL>/ai/extern/hydrogen` weiter. |
| `GEMINI_KERN_SCHLUESSEL_DATEI` | Datei mit dem Zugangsschlüssel, Vorgabe `/etc/agentos/kern-hydrogen.key` (0600). |
| `GEMINI_KERN_AUFRUFER` | Kommaliste freigegebener Aufrufer (geprüftes JWT, sonst `X-Agent-Name`). Leer heißt: niemand. P3: zuerst nur `Cloud` (Sprechstile). Weitere erst nach Jaschas Zustimmung. |

Nicht über den Kern: Bilder, `conversation_history`, `persona_variant`, Werkzeuge und andere Modelle als `gemini-4-hydrogen[-low|-medium|-high|-xhigh]` und `gemini-4-carbon[-low|-medium|-high]` (422 `gemini_kern_nicht_moeglich`). Nicht freigegebene Aufrufer bekommen 403 `gemini_kern_aufrufer_gesperrt`, bevor etwas die Instanz verlässt.

Auf dem Kern: Zugang je Instanz in `/etc/api-ai/extern_zugang.json` (nur Hash, `tag_max`, optional `aufrufer`), Protokoll nur mit Metadaten, agy-Verlauf wird alle 5 Minuten gelöscht, was älter als 10 Minuten ist (`agy-verlauf-aufraeumen.timer`): `conversations`, `brain`, `log`, und solange kein agy läuft, die Zusammenfassungen und der Zwischenspeicher `cache/conversation_metadata.json` mit Titel und Vorschau je Unterhaltung (seit #7537; bis 18.12.2026 lag er unbefristet). Ob wirklich nichts liegen bleibt, prüft die tägliche Kennwort-Gegenprobe `tools/kanarie_cli_heime.py` über das ganze Heim.
