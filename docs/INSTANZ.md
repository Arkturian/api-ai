# api-ai: Instanz

## Zweck

api-ai ist die KI-Schicht der Föderation. Sie bietet Text, Vision, Bild, Video, 3D, Sprache (TTS, STT, Realtime), Jev-Urteile und die Safety-Prüfung der storage-api. Bezahlte Wege prüft sie vorab, bucht sie je Aufrufer im Kostenbuch und legt die Ergebnisse im Storage ab.

Kundeninstanzen mit eigener auth-api beschreibt `TENANT.md`. Diese Datei gilt für die Knoten des Betreibers.

## Knoten

| Knoten | Code | Dienst | Port | Benutzer | Ausrollen |
|---|---|---|---|---|---|
| arkserver (Kern) | `/opt/api-ai/app` (root, seit #5498; vorher `/var/www/api-ai.arkturian.com`) | `api-ai` | 127.0.0.1:8000 | `apiai` (Drop-in `zzz-apiai.conf`) | `deploy-arkserver.yml` → `sudo agentos-deploy api-ai <commit>` → `deploy/install.sh` |
| oneal (aiserver) | `/var/code/api-ai` (git) | api-ai | 127.0.0.1:8003 | `gsgbot` | `deploy.yml`, Job `deploy-aiserver` (`ENABLE_AISERVER_DEPLOY`) |
| arkturian | — | — | — | — | aus seit 14.11. (`ENABLE_ARKTURIAN_DEPLOY=false`, #2935) |

Ausgerollt wird nur über `./devops release` (dev → main → Actions). Ein Push auf main bedient alle eingeschalteten Knoten.

**Am Kern seit #5498 (Teil von #5384):** Der Runner kopiert nichts mehr. `agentos-deploy` (root) holt nur die Spitze von main mit einem Deploy-Schlüssel in die root-eigene Kopie `/usr/local/src/api-ai` und startet deren `deploy/install.sh`. Das Skript
- prüft vorab, **ohne etwas zu schreiben**: die Kette von Quelle und Ziel bis `/` (root-eigen, nicht schreibbar, kein Verweis), die vollständige Allowlist, ein Lock mit Prüfsummen und die **wirksame Unit**. Für die Unit heißt das:
  - `User=apiai` und `WorkingDirectory=/opt/api-ai/app`;
  - genau ein `ExecStart`, und zwar `/opt/api-ai/app/venv/bin/python -m uvicorn main:app …`;
  - kein `/var/www/api-ai.arkturian.com` in ExecStart, Environment und EnvironmentFiles;
  - alle sechs abgefragten Eigenschaften stehen in der Ausgabe von `systemctl show`, und die Abfrage gelingt;
  - `EnvironmentFile=/etc/api-ai/api-ai.env` als Pflichtdatei (ohne `-`). **Voraussetzung:** Die Datei liegt als normale Datei dort, root-eigen, für niemanden sonst schreibbar, für root lesbar, Eigentümer root, Modus genau 0600 (Gruppe beliebig, sie hat ohne erweiterte ACL kein Leserecht; am Kern root:root) oder genau 0640 mit Gruppe apiai, in beiden Fällen ohne erweiterte ACL-Einträge. Gelesen wird sie vom Skript nicht.

  Jede Abweichung ergibt Exit 2, ohne dass sich etwas ändert;
- liefert nur die Allowlist aus: `main.py`, `ai/`, `static/`, `tools/` (Radio-Werkzeuge, die der Dienst zur Laufzeit startet), `requirements.txt`, `requirements.lock`, dazu `BUILD_COMMIT` (root D755/F644);
- baut **je Release ein eigenes venv** in `app/venv` aus `requirements.lock`: genau gepinnt, mit sha256 je Wheel (`--require-hashes`), `--no-deps`, nur Wheels, als `apiai`. Danach gehört es root und wird geprüft (kein fremder Eigner, nichts schreibbar, Verweise nur ins venv oder auf `/usr/bin/python3.x`). Ein vorhandenes venv wird nie benutzt oder verändert. Gestartet wird nur mit `venv/bin/python -m …`, denn die Konsolenskripte in `venv/bin` tragen den Bauort. `requirements.txt` bleibt die Absicht und gilt auf den Kundeninstanzen, deren Bootstrap selbst auflöst. Ein Paket-Update am Kern ist eine Änderung am Lock;
- wartet bis 240 s, bis kein `agy-als-dienst`, `codex-als-dienst`, `codex-als-alex` und kein laufender narrate-Job mehr da ist. Bleibt es belegt, endet es mit Exit 1. Dann ist am laufenden Stand nichts geändert und nichts abgeschossen; später erneut ausrollen (Job neu starten);
- tauscht `app` gegen den neuen Stand (der alte bleibt als `app.prev`, samt venv), startet neu und verlangt `status: healthy` mit `commit` = HEAD. Sonst kommt `app.prev` mit seinem eigenen venv zurück, der rote Stand bleibt als `app.failed`.

`fassung-venv/`, `ton-venv/` und `dfn-modell/` in `/opt/api-ai` gehören den Radio-Werkzeugen, `vorher/` dem Rückweg des ersten Laufs; alle bleiben unberührt. Unit, Drop-ins, Umgebungsdateien und die Wrapper in `/usr/local/libexec/api-ai` gehören dem Betrieb; Vorlagen liegen in `deploy/apiai/`. Konfiguration von `agentos-deploy`: `/etc/agentos/deploy/api-ai.conf` (`HEALTH=http://127.0.0.1:8000/health`, `HEALTH_OK=status=healthy`, `BUILD_COMMIT_DATEI=/opt/api-ai/app/BUILD_COMMIT`).

## Abhängigkeiten

- **storage-api:** Ablage der Ergebnisse (`STORAGE_API_URL`). Für die Safety-Prüfung ruft der Worker der storage-api api-ai auf demselben Host mit lokalen Dateipfaden auf (siehe `VISION_LOKALE_WURZELN`).
- **auth-api:** prüft JWTs (Dienst-JWT, Agenten-JWT) und stellt den Realtime-Tausch aus.
- **Config-API:** Schnappschuss `schnappschuss-api-ai.json`, siehe unten.
- **CLIs mit Abo-Anmeldung:** codex (als `CODEX_RUN_AS_USER`) und agy (als `AGY_RUN_AS_USER`). Text und Vision laufen über diese Abos. Fehlen die Anmeldungen, gibt es diese Wege auf dem Knoten nicht.
- **Claude-Abo** (#4783): Claude-CLI `claude` im PATH des Dienstes (`deploy/apiai/claude-einrichten.sh` als root, am Kern wie im Kundenlauf; die Fassung steht in `deploy/apiai/claude-fassung` und wandert mit dem Release der api-ai, `CLAUDE_FASSUNG` übersteuert von Hand, `--nur-fassung` zeigt sie ohne Änderung; das Skript legt `/usr/local/lib/api-ai` selbst an, wenn er auf einer frischen Box fehlt, und prüft am Schluss als Benutzer der Unit `api-ai` (am Kern `apiai`, ohne `User=` root), #4784) mit einer eigenen Anmeldung in `CLAUDE_CONFIG_DIR` (am Kern `/var/lib/api-ai/.claude-letzte-stufe`, Drop-in `zzzz-claude-3658.conf`). Keine Kopie der Anmeldung eines Agenten: Claude erneuert die Tokens rollierend, eine Kopie macht beide kaputt. `ANTHROPIC_API_KEY` wird vor dem Start entfernt, es läuft nie die bezahlte API. Seit #5508 läuft jeder Aufruf mit `--tools ""` und `--strict-mcp-config`. Das Modell hat also keine eingebauten Werkzeuge: Vorher lasen Read, Glob und Grep in `-p` ohne Freigabe jede Datei des Dienstnutzers. MCP-Server gibt es nur aus der Persona. Bilder nimmt der Claude-Weg darum nicht an (422 `claude_ohne_bilder`), bis sie als Inhaltsblöcke kommen (#4580). Der Weg trägt die dritte Stufe der Kette und `KI_VERARBEITUNG=claude` (Vorgabe `haiku`, erlaubt `haiku` und `sonnet`, sonst 503 `modell_ungueltig`). In `/ai/kette` wählt der Aufrufer das Modell je Aufruf mit `wege: [{"weg": "claude", "model": …}]`: ohne Angabe `haiku`, erlaubt sind Namen mit `haiku` oder `sonnet`, ein Name mit `opus` oder ein anderer gibt 422 (#5440; die project-api schickt Sonnet bei Projekten mit Umfang normal und groß). Der Tagesdeckel zählt Haiku und Sonnet gemeinsam. `/ai/wege` zeigt ihn als `claude`. Auf Kundeninstanzen meldet der Inhaber den Weg im Portal mit `claude setup-token` an (#4794): `POST /ai/wege/claude/anmeldung` startet den Vorgang und liefert den Link, `POST …/{vorgang}/code` nimmt den Code, `GET` zeigt den Stand, `DELETE` meldet ab. Alle vier nur mit X-API-KEY der Instanz bzw. des Betreibers; die cloud-api der Instanz reicht sie durch und prüft Inhaber bzw. Admin. Das Token (rund ein Jahr gültig) liegt in `$CLAUDE_CONFIG_DIR/.agentos-oauth-token` (600, Eigner der Unit-Benutzer), hat Vorrang vor `.credentials.json` und geht nur als `CLAUDE_CODE_OAUTH_TOKEN` in die Umgebung des claude-Aufrufs, nie in die Unit, eine Antwort oder das Journal. Ein 401 setzt den Merker `.agentos-oauth-token.ungueltig`, `/ai/wege` zeigt dann `nicht_angemeldet` mit `grund: token_ungueltig`, bis ein neues Token kommt. Gelöscht wird dabei nichts.
- **pdftoppm** (Systempaket `poppler-utils`) im PATH des Dienstes: PDF-Seiten für den Bildweg von `/ai/gemini` (#4580, Belege). Fehlt es, meldet `/health` → `pdf.faehig: false` mit `grund: pdftoppm_fehlt`, und eine PDF im Bildweg gibt 503 `pdf_werkzeug_fehlt`. Bilder ohne PDF gehen weiter.
- **ffmpeg und ffprobe** im PATH des Dienstes: Transkription (Format, Umwandlung, Dauer), TTS, Mischen, Abschrift. Fehlen sie, meldet `/health` → `transcribe.faehig: false` mit `grund: ffmpeg_fehlt`, und `/ai/transcribe` antwortet 503 `transcribe_nicht_bereit` (#4468). Die cloud-api blendet danach das Mikrofon aus.
- **Vorlesen ohne Ablage** (`POST /ai/tts/sprechen`, #4475): OpenAI-TTS mit dem Schlüssel dieser Instanz, liefert `audio/mpeg` direkt, nichts im Storage, kein Text im Log. Leser ist die cloud-api (Vorlesen im Portal). Tor ist die Bezahlpfad-Middleware (`/ai/tts`): am Kern ohne Schlüssel wie `/ai/transcribe`, auf Kundeninstanzen `X-API-KEY` der Instanz. Vorher Monatstopf (`OPENAI_MONTHLY_BUDGET_EUR`, 429 `openai_monatsgrenze`), danach Buchung im Kostenbuch (`openai_tts`). `/health` → `tts.faehig` folgt `OPENAI_API_KEY`.
- **Sprachmodell seit #5474:** OpenAI schaltet `tts-1`, `tts-1-hd` und `gpt-4o-mini-tts` am 06.01.2027 ab. Der Nachfolger `gpt-realtime-2.1-mini` geht nicht über `/v1/audio/speech`, nur über die Realtime-Verbindung (`wss://api.openai.com/v1/realtime`, `ai/services/realtime_vorlesen.py`). Je Aufruf eine Sitzung mit reiner Audioausgabe und der Anweisung „wörtlich vorlesen“; das PCM macht ffmpeg zu MP3. Vorgabe, Stimmen und Preise stehen in `ai/services/sprachmodelle.py`. `model` darf fehlen; alte Namen werden auf die Vorgabe weitergeleitet. Die Stimmen nova, onyx und fable gibt es dort nicht, sie werden durch marin, cedar und ballad ersetzt. Die Antwort nennt `X-Sprachmodell`, `X-Weitergeleitet-Von`, `X-Stimme`, `X-Stimme-Ersetzt` und `X-Kosten-USD`. Weicht das Transkript des Modells vom Text ab (unter 90 % gleiche Wörter), kommt 502 `vorlesen_abweichung` statt Audio. Gebucht wird nach Token (rund 26 $ je 1 Mio. Zeichen; tts-1 kostete 15 $). `GET /ai/tts/sprechen/stand` zeigt Vorgabe, abgelöste Namen und Stimmen. `/ai/generate_speech` mit `provider: openai` nimmt denselben Weg, in Stücken bis 4000 Zeichen; Geschwindigkeiten außerhalb 0,25 bis 1,5 streckt ffmpeg nachträglich. `/health` → `tts.faehig` braucht `OPENAI_API_KEY` und ffmpeg.
- **Private Konten** (Projekt 39, 6701/I21): Ob ein Auftrag von einem privaten Konto kommt, liest api-ai aus dem geprüften JWT (Claim `privat`, Inhaberin `email` bzw. beim Agenten `owner_email`). Bei Dienst-JWT mit `X-Auftrag-Mensch` und bei Tokens ohne Claim fragt sie die auth-api (`GET /api/v1/auth/users/privat`, Recht `users:read-privat` für `service:api-ai-arkserver`, 60 s Zwischenspeicher). 404, Fehler oder ein gerade nicht prüfbares Token gelten als privat. Auskunft und fail-closed hängen am Schalter `ki.private_konten` (gleiche Regel wie `funktion.private_konten` der storage-api N1): nur ein ausdrückliches `aus` schaltet sie ab, ein Claim `privat: true` gilt immer. Folgen bei privat:
  - Ablage nur verschlüsselt im Namen der Inhaberin (`encrypted=true`, `X-On-Behalf-Of`) mit dem eigenen Storage-Schlüssel `ki-ablage`; Agenten-Bindung (`grant_scope`) nur an den Agenten der Inhaberin. Fehlt Schlüssel oder Inhaberin: 503, nie Klartext. Gilt für alle sechs Ablagewege (storage_client, flow, kling, hunyuan3d, narration_service; die Vision-Brücke legt dann gar nichts ab).
  - Auftragsdateien ohne Ergebnis und ohne Nebendateien, Wiederholung derselben `request_id` 410 `privat_ohne_wiederholung`.
  - Abschrift, Vorschläge, Fassung, Schnitt und Ton: 403 `privat_weg_nicht_verfuegbar` (sie legen Aufnahme und Wörter auf dem Rechner ab).
  - Sprachprotokoll `/ai/realtime/devlog` speichert nur für nachweislich nicht private Konten.
  - Journal: jede Zeile des Aufrufs nur als `[privat] <logger>.<funktion>`.
- **KI-Zuweisung je Kunden-Mandant am Kern** (#4135, #4858): `PUT /ai/mandanten/{m}/ki` mit `{"verarbeitung": "dienstweg"|"keine", "urteil": "openai"|"keine", "deckel": {"tag_usd", "monat_usd"}}`. Konto und Modell kommen aus dem Dienstweg der cloud-api, hier stehen nie ein Konto oder Verweis (`extra=forbid`, sonst 422). Mit KI sind die Deckel Pflicht (422 `deckel_pflicht`), außerdem gilt Monat ≥ Tag (422 `deckel_ungueltig`). `urteil: openai` mit `keine` gibt 422 `urteil_ohne_konto`. Setzen darf ein Menschen-JWT mit `ai:zuweisung:verwalten` in `mandant_rechte[<m>]`, ein Superadmin oder der Betreiberschlüssel. Lesen geht zusätzlich mit `ai:kosten:lesen`. Ablage `/var/lib/api-ai/mandanten/<m>.json`, jede Änderung in `protokoll.jsonl`. Kein 409, es gilt das letzte Schreiben.
- **Urteile von Kunden-Mandanten am Kern** (#4135, A1.4): `/ai/jev` und `/ai/decisions` laufen für einen Mandanten ungleich `BETREIBER_MANDANT` nie über TypeSafe oder den OpenAI-Schlüssel des Betreibers. Ohne Zuweisung 503 `urteil_nicht_zugewiesen`, mit `urteil: keine` 503 `urteil_keine`. Mit `urteil: openai` (Zuweisung `PUT /ai/mandanten/{m}/ki`) braucht der Aufruf ein Dienst-JWT und `X-Dienst` (z. B. `conversation`). Ohne `X-Dienst` kommt 422 `urteil_dienst_fehlt`, mit einem Agenten-JWT 403. Den Schlüssel liest api-ai dann aus dem Dienstweg dieses Dienstes (cloud-api, nur `weg: api`, openai) und aus dem Tresor (Zweck `urteil`). Ein Pool-Weg gibt 503 `urteil_pool_ohne_schluessel`. Gerechnet wird immer über die Decisions-Engine. Reserviert und gebucht wird in denselben Tages- und Monatszählern des Mandanten wie `/ai/verarbeitung`, das ist ein Budget. Im Kostenbuch steht es als `decisions_kunde`/`kunde_geld`. `/ai/urteil/stand?mandant=…` zeigt den Weg ohne Kosten.
- **Anbieter mit Schlüssel:** OpenAI (TTS, STT, Realtime, Bild), ElevenLabs, MiniMax, Kling, Tencent Hunyuan, TypeSafe/Jev, useapi (Flow), SubQ (`/ai/subq`, #5982). Auf oneal sind alle Anbieterschlüssel leer.

## Konfiguration

Quelle je Wert. Geheimnisse stehen hier nur mit Namen.

| Wert | Quelle |
|---|---|
| `ton.modus` und weitere gemeinsame Parameter | Config-API, Datei `<API_STATE_DIR>/config-fakten/schnappschuss-api-ai.json` (ohne `API_STATE_DIR`: `/var/lib/api-ai/...`; `AGENTOS_CONFIG_DATEI` geht vor). Fehlt sie, gilt die Umgebung. |
| Öffentliche Storage-Adresse der Instanz (`STORAGE_PUBLIC_URL`, nur https, z. B. `https://<instanz>/svc/storage`): Adressen darunter mit `/storage/` holt die api-ai direkt beim eigenen Storage (`STORAGE_API_URL`), Query und Signatur unverändert, ohne Schlüssel (#5109). Ohne Wert sperrt die Ziel-Sperre solche Adressen als eigenen Knoten. | Kundenlauf, derselbe Wert wie `STORAGE_PUBLIC_URL` der cloud-api; am Kern nicht gesetzt (dort `AI_REFERENZ_FREIGABE`) |
| KI-Wege (`KI_KETTE`, `KI_VERARBEITUNG`, `CLAUDE_ROUTE`) | systemd-Drop-ins am Kern (`ki-kette.conf`, `verarbeitung.conf`, `claude-route.conf`) |
| Rückfall innerhalb von agy bei erschöpfter Modellgruppe (`AGY_RUECKFALL`, JSON Gruppe → geordnete agy-Modelle, `{effort}` übernimmt die Stufe; ohne Wert kein Rückfall; `AGY_RUECKFALL_OHNE_BIS_S` Vorgabe 3600) | Drop-in `agy-rueckfall.conf` am Kern (#4990); Merker `VERBRAUCH_DIR/agy_gruppen.json` bis zum Reset aus der Meldung |
| Ziel `codex` bzw. `codex:<modell>` in `AGY_RUECKFALL`: Rückfall über das ChatGPT-Abo (`/ai/chatgpt` ohne Werkzeuge, ohne Modell die Vorgabe der Instanz) | Drop-in `agy-rueckfall.conf` am Kern (#5044) |
| Untergrenze je agy-Gruppe für Rückfallziele (`AGY_RUECKFALL_UNTERGRENZE`, JSON Gruppe → Anteil 0..1, z. B. `{"claude": 0.25}`; ohne Wert keine Grenze) | Drop-in `agy-rueckfall.conf` am Kern (#5044, Entscheidung Cloud 15bc6390) |
| Füllstand der agy-Gruppen (`AGY_FUELLSTAND_QUELLE` Pfad oder URL, gelesen mit dem Dienst-JWT der api-ai; `AGY_FUELLSTAND_TAKT_S` Vorgabe 300, `AGY_FUELLSTAND_HOECHSTENS_ALT_S` Vorgabe 7200) | Quelle von Login (retrieveUserQuotaSummary, Konto des agy-Wegs), am Kern seit 04.12. 10:29Z `https://cloud-api.arkserver.arkturian.com/api/agy/fuellstand` (Leser `service:api-ai-arkserver`), Drop-in `agy-rueckfall.conf` (#5044) |
| Modell der Vorlese-Aufbereitung (`NARRATE_PREP_MODEL`, `NARRATE_PREP_EFFORT` Vorgabe `medium`) | ohne Wert keins: `/ai/chatgpt` nimmt die Vorgabe der Instanz (Katalog bzw. config.toml), die Herkunft `chatgpt:<modell>` nennt das Modell, das lief; gesetzt nur per Drop-in (#4852) |
| Modell des Claude-Wegs der Verarbeitung (`KI_VERARBEITUNG=claude`) | Config-API `ki.verarbeitung_modell` im Schnappschuss (Wahl `haiku` oder `sonnet`), sonst `modell` in `KI_VERARBEITUNG` (JSON), sonst `haiku`. Ein anderer Wert im Schnappschuss gilt nicht: dann der nächste Schritt, mit einer Zeile im Journal. Der Kundenlauf schreibt `KI_VERARBEITUNG` nur als Wort, darum der Config-Weg (#5104). `GET /ai/verarbeitung/stand` zeigt `modell` und `modell_aus_config`. |
| Tagesdeckel des Claude-Wegs (gilt für Kette und `KI_VERARBEITUNG=claude`) | Config-API `ki.claude_tagesgrenze` im Schnappschuss (Text, ganze Zahl ab 1, etwa `"40"`), sonst `KETTE_CLAUDE_TAG_MAX`, sonst 100. Ein anderer Wert im Schnappschuss (auch 0) gilt nicht: Vorgabe 100 und eine Zeile im Journal. „Kein Deckel“ nur über `KETTE_CLAUDE_TAG_MAX=0` am Knoten. Das Abo teilt die Instanz mit ihren Agenten (#4783, config-api #4784) |
| Budgets und Deckel (`OPENAI_REALTIME_MONTHLY_BUDGET_EUR`, `GEMINI_MONTHLY_BUDGET_EUR`, `ELEVENLABS_MONTHLY_CHAR_CAP`, `REALTIME_SESSION_BUDGET_EUR*`) | Drop-ins (`shared_counter.conf`, `elevenlabs_cap.conf`, `realtime-session-budget.conf`) |
| Ausführbare Wege für Kunden-Mandanten (`GET /ai/wege/ausfuehrbar`) | abgeleitet aus `mandant_wege.DIENST_JE_PFAD`, `pool_deckel` und `verarbeitung.KUNDEN_ANBIETER`, keine eigene Liste; Leser: cloud-api `service:cloud-api` mit Recht `ai:wege:lesen` (#4571) |
| Sperre für Kunden-Mandanten (`MANDANT_WEGE` = aus / beobachten / an, Vorgabe beobachten) | Drop-in `mandant-wege.conf`; am Kern seit 01.12.2026 `an` (I5, Alex), auf den Kundeninstanzen nicht gesetzt, also `beobachten`. Pool-Deckel je Mandant und Dienst `MANDANT_POOL_TAG` (Vorgabe bild 50, video 10, sonst 200) |
| Pools mit Wegen des Betreibers (#6584) | Config-API `ki.betreiber_pools` (noch nicht im Soll), sonst Umgebung `MANDANT_POOL_BETREIBER` (Komma-Liste), sonst Vorgabe `alle`. Ein ungültiger Wert heißt: kein Pool. Ein anderer Pool (z. B. `martin`, nur das eigene Konto eines Menschen) oder ein Pool-Weg ohne Poolnamen bekommt in der Kunden-Sperre und in `/ai/verarbeitung` 403 `dienstweg_nicht_nutzbar`/`pool_ohne_betreiberweg` und zählt nicht auf den Pool-Deckel. `GET /ai/wege/ausfuehrbar` nennt die Liste im Pool-Eintrag als `pools` |
| Port, Arbeitsverzeichnis, Worker | Unit `api-ai.service` |
| Kostenzähler und Auftragsdateien | `COST_TRACKER_DATA_DIR`, Vorgabe `/var/lib/api-ai` |
| `VISION_LOKALE_WURZELN` | Umgebung des Knotens, siehe unten |
| `VISION_PDF_MAX_SEITEN` (Vorgabe 20, sonst 422 `pdf_zu_viele_seiten`), `VISION_PDF_DPI` (Vorgabe 150) | Umgebung des Knotens, dienstlokal |
| CLI-Homes (`CODEX_HOME`, `CLI_HOME`, `CLAUDE_CONFIG_DIR`, `HOME`) | Drop-ins `codex_home.conf`, `cli_home.conf`, `zzz-apiai.conf` |
| Dienstrechte je Route (`ai:transcribe`, `ai:chatgpt`, `ai:text`, …, seit #4912 `ai:bild:flow` für `POST /ai/genimage/flow`). Eine Route mit Dienst-Weg verlangt ihr Recht (sonst 403 `dienst_recht_fehlt`). An einer Route ohne Dienst-Weg (`/ai/translate`, `/ai/generate_speech`, `/ai/openai`, …) benennt das Dienst-JWT seit #5144 nur den Aufrufer, und der Schlüssel entscheidet; vorher 403 `dienst_route_nicht_freigegeben` | Code `ai/services/dienst_jwt.py`; eingetragen werden sie je Dienst bei der auth-api |
| Tagesgrenzen je Dienst (`DIENST_TAGESGRENZEN`, JSON je `sub`; Vorgaben im Code, etwa `flow_bilder` 5 Bilder am Tag, gezählt je Bild vor Flow) | dienstlokal, Drop-in |
| Zielgruppe der Dienst-JWTs (#5190): Ein Dienst-JWT mit `aud=service:api-ai` (auth-api `client_credentials` mit `audience=service:api-ai`) gilt. Jede andere `aud` ergibt 401 `aud_mismatch`. Ohne `aud` gilt es bis `DIENST_JWT_OHNE_AUD_BIS` (UTC, Vorgabe im Code 2027-03-01T00:00:00Z; ein kaputter Wert ergibt die Vorgabe), danach 401 `aud_fehlt`. Wer noch ohne Zielgruppe ruft, zeigt das Aufruferprotokoll im Feld `aud` (`ohne`). | dienstlokal; das Ende erst verschieben oder bestätigen, wenn das Protokoll keine Zeile `aud: ohne` mehr zeigt |
| Vorgabemodell der Flow-Bilder (`FLOW_IMAGE_DEFAULT_MODEL`, seit #5976 Vorgabe `nano-banana-3`; erlaubt `nano-banana-3`, `nano-banana-2-lite`, `nano-banana-2`, `nano-banana-pro`) | dienstlokal, Drop-in; am Kern nicht gesetzt |
| SubQ-Textweg (#5982): Schlüssel `SUBQ_API_KEY` (Geheimnis, nur mit Namen), Monatsdeckel aus der Config-API `subq.monatsgrenze_eur` (Schnappschuss, seit #6129: Kern 7, p3 3), sonst `SUBQ_MONTHLY_BUDGET_EUR`, sonst Vorgabe 10; ungültig oder ≤ 0 an der ersten vorhandenen Stelle = Weg aus (503); `GET /ai/subq/cost-status` nennt `deckel_herkunft`, `SUBQ_BASE_URL` (Vorgabe `https://api.subq.ai/v1`), `SUBQ_NAMENSRAUM_FLACH` (Vorgabe `an`, `aus` schaltet die Übersetzung der Werkzeug-Namensräume ab) | Schlüssel über die Eingabekarte der cloud-api (Ziel `api-ai:env:SUBQ_API_KEY`), Rest dienstlokal; Monatsstand `VERBRAUCH_DIR/subq_<JJJJ-MM>.json` |
| Obergrenze für `budget_s` in `/ai/kette` (`KETTE_BUDGET_HOECHSTENS_S`, seit #6035 Vorgabe 300 s = Budget des Planers der project-api; Werte außerhalb 30–600 s werden an den Rand gezogen, ungültige ergeben die Vorgabe) | dienstlokal, Vorgabe im Code (Config d9d4a663: kein gemeinsamer Parameter); ein Drop-in ist nur für Abweichungen nötig |
| Frist eines Anmeldevorgangs (`CLAUDE_ANMELDUNG_FRIST_S`, Vorgabe 600, 60 bis 3600) | dienstlokal |
| Claude-Token aus `setup-token` (Geheimnis, nur mit Namen) | `$CLAUDE_CONFIG_DIR/.agentos-oauth-token`, geschrieben von der api-ai selbst; keine Datei im Kundenlauf |
| Storage-Schlüssel `ki-ablage` (`STORAGE_KI_ABLAGE_SCHLUESSEL`) für private Konten | `/etc/api-ai/storage-ki-ablage.env` (0600), Drop-in `ki-ablage.conf` mit `EnvironmentFile=-`; ausgestellt von Storage (`scripts/service_keys.py`, Profil `ki-ablage`). Fehlt er, scheitern nur Ablagen privater Konten (503). |
| Schalter `ki.private_konten` (`an`/`aus`; Regel `dienst_aktiv(I, private_konten)` wie storage und comm) | Config-API, Schnappschuss `schnappschuss-api-ai.json`; fehlt der Wert, gilt „prüfen“ (fail-closed). Auf Kundeninstanzen ohne Dienstausweis mit `users:read-privat` muss er `aus` sein. |
| Auskunft „privat?“ (`AUTH_API_URL`, sonst Ursprung von `API_AI_DIENST_TOKEN_URL`) | Dienstausweis `/etc/api-ai/dienst-ausweis.env` |
| Akten privater Kling-/Hunyuan-Aufträge (`PRIVAT_AKTEN_DIR`, Vorgabe `/var/lib/api-ai/privat_auftraege`) | dienstlokal; Akten verfallen nach 7 Tagen |
| Aufräumen im Takt (`AUFRAEUMEN_TAKT`, Vorgabe an; `aus` nur für Tests) | dienstlokal |
| Geheimnisse | `/etc/api-ai/secrets.env` (`00-secrets.conf`), `/etc/api-ai/dienst-ausweis.env`, `/etc/api-ai/typesafe.env`, `/etc/api-ai/useapi.env`, `/etc/api-ai/api-ai.env` (`env-file.conf`; bis #5498 `.env` im Code-Ordner, nie mehr im Code) |

### `VISION_LOKALE_WURZELN`

api-ai nimmt lokale Dateipfade (`image_paths`) nur von 127.0.0.1 an, ohne `X-Real-IP` und ohne `X-Forwarded-For`, und nur unter diesen Wurzeln. Beide Seiten werden per `realpath` aufgelöst, Symlinks stören also nicht. Ein Pfad außerhalb ergibt 422 `local_path_rejected` / `path_outside_allowed_roots`.

- Die Vorgabe `/mnt/backup-disk/,/tmp/,/var/tmp/` entspricht dem Kern.
- **Jeder Knoten, dessen storage-api ihre Uploads oder Arbeitskopien anderswo ablegt, muss beide Ordner hier nennen.** Die storage-api übergibt für Safety und Vision oft eine Arbeitskopie (`tmp-ai/ai_images_<id>`, `tmp-ai/ai_thumbs_<id>`), nicht den Upload selbst. Sonst scheitert jede Safety- und Vision-Prüfung der storage-api. Das fällt nur auf, wenn jemand `ai_mode` setzt. Auf oneal war das vom 25.08. bis zum 30.11. so (#4439).

| Knoten | Wert | Ort |
|---|---|---|
| arkserver | `/mnt/backup-disk/,/tmp/,/var/tmp/,/var/lib/storage-api-ai/` | Drop-in `vision-wurzeln.conf` |
| oneal | `/var/lib/storage-api/uploads/,/var/lib/storage-api/tmp-ai/,/tmp/,/var/tmp/` | `/var/code/api-ai/.env` (seit 30.11., `tmp-ai` seit 01.12., OnealServ) |

`VISION_LOKAL_MAX_MB` (Vorgabe 500) begrenzt die Dateigröße.

## Einrichten

1. Den Code über den Deploy-Job ausrollen, nicht von Hand kopieren. Am Kern legt `deploy/install.sh` Code und venv an (siehe Knoten); auf Kundeninstanzen der Bootstrap.
2. Kundeninstanzen: venv anlegen und `pip install -r requirements.txt`. Überall: `ffmpeg` (mit `ffprobe`) und `poppler-utils` (pdftoppm) als Systempakete installieren.
3. Unit und Drop-ins anlegen, Geheimnisdateien mit 0600 ablegen.
4. `VISION_LOKALE_WURZELN` auf den Upload-Ordner der lokalen storage-api setzen.
5. CLI-Anmeldungen (codex, agy) für den Dienstbenutzer einrichten. Das macht ein Mensch, nie der Agent selbst.
6. Den Dienst starten und prüfen wie unten.

## Prüfen

```bash
# Dienst lebt (Kern 8000, oneal 8003)
curl -fsS http://127.0.0.1:8000/health
#   Felder: status, version, commit (aus BUILD_COMMIT, am Kern = main-Spitze; ohne Datei null),
#   clis (u. a. clis.codex), providers, realtime_auth, faehigkeiten,
#   transcribe {faehig, grund (ffmpeg_fehlt | anbieter_fehlt | nicht_pruefbar), fehlt}
#   pdf {faehig, max_seiten | grund (pdftoppm_fehlt | nicht_pruefbar)}
#   tts {faehig, modelle | grund (openai_nicht_konfiguriert | nicht_pruefbar)}

# Aufräumen im Takt (6701/I21): ein Durchgang kurz nach dem Start, danach alle 24 h
sudo journalctl -u api-ai --since "-1 day" -o cat | grep "aufraeumen:"
#   erwartet: aufraeumen: Takt gestartet … und aufraeumen: {'grabsteine': n, 'vision_kopien': n, …}

# Private Konten (6701/I21): Dienst-JWT mit X-Auftrag-Mensch einer unbekannten Adresse
#   -> gilt als privat -> 403 privat_weg_nicht_verfuegbar auf /ai/audio/abschrift

# Umgebung im LAUFENDEN Prozess, nicht in der Datei
PID=$(systemctl show -p MainPID --value api-ai)
sudo tr '\0' '\n' < /proc/$PID/environ | grep -E '^VISION_LOKALE_WURZELN='

# Wurzelprüfung ohne Modellaufruf: ein Pfad außerhalb muss 422 geben
curl -s -X POST http://127.0.0.1:8000/ai/chatgpt -H 'Content-Type: application/json' \
     -d '{"prompt":"x","image_paths":["/etc/hostname"]}'
#   erwartet: local_path_rejected

# Ausführbare Wege je Dienst für Kunden-Mandanten (#4571), ohne Ausweis 401
curl -s 'http://127.0.0.1:8000/ai/wege/ausfuehrbar?dienst=bild'
#   erwartet: operator_key_required; mit Dienst-JWT ai:wege:lesen (cloud-api) bzw.
#   Instanzschlüssel: {"dienst":"bild","wege":[{"weg":"pool","status":"ausfuehrbar","deckel_tag":50}, …]}

# Vorlesen (#4475) ohne Kosten: ohne Bestätigung 403 vor dem Anbieter
curl -s -X POST http://127.0.0.1:8000/ai/tts/sprechen -H 'Content-Type: application/json' \
  -d '{"text":"Test","voice":"marin"}'
#   erwartet: api_billing_confirmation_required (Kundeninstanz ohne X-API-KEY: api_key_required)
# Vorgabe und Stimmen (#5474), ohne Kosten
curl -s http://127.0.0.1:8000/ai/tts/sprechen/stand
#   erwartet: {"faehig":true,"vorgabe":"gpt-realtime-2.1-mini","abgeloest":["tts-1",…],…}
```

```bash
# Claude-Anmeldung (#4794): ohne Schlüssel 401; mit Schlüssel liefert der Start einen Link,
# ein falscher Code 422 code_abgelehnt, und es entsteht keine Tokendatei
curl -s -X POST http://127.0.0.1:8000/ai/wege/claude/anmeldung
#   erwartet: operator_key_required
```

Die Isolationsprobe für Kundeninstanzen steht in `TENANT.md`.

## Rückweg

- **Code am Kern seit #5498:** Der übliche Weg ist ein Revert-Commit über `./devops release`; `agentos-deploy` liefert nur die Spitze von main. Ist ein Stand nicht gesund, holt `install.sh` selbst `app.prev` zurück (bei geändertem Lock auch dessen Pakete), danach versucht `agentos-deploy` den vorigen Commit aus seinem Spiegel. Von Hand, als root und in einer Lücke ohne laufende CLI-Aufrufe und narrate-Jobs:

  ```bash
  cd /opt/api-ai && mv -T app app.zurueck && mv -T app.prev app && systemctl restart api-ai   # zurück
  cd /opt/api-ai && mv -T app app.prev && mv -T app.zurueck app && systemctl restart api-ai   # wieder vor
  curl -s http://127.0.0.1:8000/health | python3 -c 'import json,sys; print(json.load(sys.stdin)["commit"])'
  ```

  Jeder Stand trägt sein venv in `app/venv`, die Pakete wechseln also mit.
- **Erster Lauf nach /opt (#5498):** Dort gibt es kein `app.prev`. Vor dem Umschalten legt der Betrieb `/opt/api-ai/vorher` an, eine root-eigene Kopie des laufenden Baums ohne `.env`. Der Rückweg-Drop-in zeigt dorthin, nicht auf den Runner-Baum.
- **Code bis #5498 (alter Baum):** Rückweg über `/var/backups/api-ai-*` und `.devops/rollback.sh`. Seit #5543 (08.12.2026) entfernt: Den alten Baum gibt es nicht mehr, gesichert als tar bei Cloud-Operator.
- **Umgebung:** die geänderte Zeile bzw. den Drop-in zurücknehmen, `systemctl daemon-reload` bei Drop-ins, dann neu starten und Health prüfen.

Zuletzt geprobt:
- Umzug nach `/opt/api-ai` (#5498): am 08.12.2026 erster Lauf über `agentos-deploy` mit main 2533ed0. Gestartet 10:04:41Z, Health grün mit `commit` 2533ed0b…, Prozess `/opt/api-ai/app/venv/bin/python -m uvicorn …`, Baum root-eigen ohne schreibbare Einträge. `/ai/chatgpt` über codex antwortete mit der Anweisungsdatei unter /opt. Die Wrapper geben seit 10:07:15Z nur noch /opt frei. Rückweg über `app.prev` geprobt nach dem zweiten Lauf (479a0ed). Beide Schritte in einer Lücke ohne CLI-Aufrufe und narrate-Jobs:
  - zurück (`mv app app.zurueck; mv app.prev app; restart`) um 10:18:40Z, Health grün mit `commit` 2533ed0b… um 10:18:48Z, `/ai/tts/sprechen/stand` 200;
  - wieder vor um 10:18:54Z, Health grün mit 479a0ed3… um 10:19:01Z;
  - danach `/ai/chatgpt` über codex mit den Wrappern, die nur noch /opt freigeben: Antwort ok. Kein 502/503 und kein Traceback im Journal.
- Code-Rückweg am Kern für #5694 (492eb78), zuletzt geprobt am 09.12.2026 über `app.prev`:
  - zurück auf 479a0ed um 02:37:07Z, Health grün um 02:37:14Z, `/ai/kette` mit `openai_schluessel` 422;
  - wieder vor um 02:37:19Z, Health grün mit 492eb784… um 02:37:25Z, dieselbe Probe 403 `weg_nicht_freigegeben`.
- Code-Rückweg am Kern für #5976 und #5982 (a2390e8, mit 3773f60 und 59cd146), zuletzt geprobt am 10.12.2026 über `app.prev`:
  - zurück auf 492eb78 um 10:40:05Z, Health grün um 10:40:14Z, `GET /ai/subq/cost-status` 404;
  - wieder vor um 10:40:20Z, Health grün mit a2390e89… um 10:40:29Z, dieselbe Probe 200. Beide Schritte in einer Lücke ohne CLI-Aufrufe und narrate-Jobs.
- Code-Rückweg am Kern für #6129 (d18a69f und 4817707, Namensräume im SubQ-Durchreicher), Tagesprobe 11.12.2026 über `app.prev`:
  - zurück auf d18a69f um 18:10:01Z, Health grün mit d18a69fe… um 18:10:08Z;
  - wieder vor um 18:10:12Z, Health grün mit 48177076… um 18:10:18Z, `POST /ai/subq/v1/responses` ohne Anmeldung 401, kein Traceback im Journal. Beide Schritte in einer Lücke ohne CLI-Aufrufe und narrate-Jobs.
- Code-Rückweg am Kern für #6584 (c333e5e, Pool-Sperre), Tagesprobe 14.12.2026 über `app.prev`:
  - zurück auf 4817707 um 06:10:42Z, Health grün mit 48177076… um 06:10:49Z;
  - wieder vor um 06:10:57Z, Health grün mit c333e5e7… um 06:11:06Z. Danach `mandant_wege.pool_sperre` im ausgerollten Code: `alle` frei, `martin` und ohne Poolnamen 403 `pool_ohne_betreiberweg`. Beide Schritte in einer Lücke ohne CLI-Aufrufe und narrate-Jobs.
- `VISION_LOKALE_WURZELN` auf oneal: zuletzt am 01.12.2026 mit `tmp-ai`, zurück um 06:06:17Z und wieder vor um 06:06:21Z, Health 200 (OnealServ, #4439/#4440). Davor am 30.11.2026, 11:05:29Z zurück und 11:05:33Z vor.
- Code-Rückweg am Kern: am 30.11.2026 mit `rollback.sh` (#4441).
  - Zurück auf `api-ai-20261129-195200`, den Stand vor 326d587: Start 11:11:22Z, Health grün 11:11:57Z.
  - Wieder vor: Start 11:12:07Z, Health grün 11:12:15Z.
  - `.env` war danach unverändert (Hash und Rechte root 600).
- Code-Rückweg am Kern für #4468 (2b0d7c4): am 30.11.2026 zurück 14:46:52Z, Health grün 14:46:59Z (ohne `transcribe`); wieder vor 14:47:07Z, Health grün 14:47:14Z (`transcribe.faehig: true`).
- Code-Rückweg am Kern für #5190 (89feb72), Tagesprobe 06.12.2026: zurück auf `api-ai-20261206-082831` (388f4d7), Health grün 07:30:56Z; wieder vor auf `api-ai-pre-rollback-20261206-073049` (89feb72), Health grün 07:31:11Z. Beide Schritte in einer Lücke ohne `agy-als-dienst` bzw. `codex-als-alex text` und ohne laufende Vertonung.
- Code-Rückweg am Kern für #5440 (13828d3), Tagesprobe 07.12.2026: zurück auf `api-ai-20261207-213745` (89feb72), Health grün 20:39:58Z, Sonnet-Weg wieder 422; wieder vor auf `api-ai-pre-rollback-20261207-203950` (13828d3), Health grün 20:40:16Z. Beide Schritte in einer Lücke ohne laufende agy-, codex- und Sprechaufträge.
- Code-Rückweg am Kern für #5474 (d0c3aa1, Vorlesen über `gpt-realtime-2.1-mini`): am 08.12.2026 zurück auf `api-ai-20261208-024631` (13828d3), Health grün 01:47:49Z (`tts.modelle` wieder tts-1 & Co., `/ai/tts/sprechen/stand` 404); wieder vor, Health grün 01:48:03Z (`tts.vorgabe: gpt-realtime-2.1-mini`, `stand` 200). Kein 502/503 im Journal. Live-Probe davor 01:47:21Z: `model: tts-1`, `voice: nova`, 52 Zeichen → `X-Sprachmodell: gpt-realtime-2.1-mini`, `X-Weitergeleitet-Von: tts-1`, `X-Stimme: marin` (ersetzt nova), MP3 3,3 s, Kostenbuch `openai_tts` 0,00169 $, Text nicht im Journal.
- Code-Rückweg auf oneal: noch nicht geprobt.
- `MANDANT_WEGE` am Kern: an seit 01.12.2026 09:57:54Z. Rückweg geprobt am 01.12.2026: Drop-in entfernt, Neustart 10:22:38Z, Health 200 um 10:22:43Z (Prozess ohne `MANDANT_WEGE`, also `beobachten`); wieder vor 10:22:56Z, Health 200 um 10:23:01Z (`an`). Neustarts nur in einer Lücke ohne `agy-als-dienst` bzw. `codex-als-alex text`, dabei kein 502/503.
- Code-Rückweg am Kern für #4580 (117e9d1, PDF-Seiten): am 01.12.2026 zurück auf `api-ai-20261201-115513`, Health grün 11:02:09Z (`/health` ohne `pdf`); wieder vor, Health grün 11:02:27Z (`pdf.faehig: true`). Live-Probe davor: zweiseitige Test-PDF über `/ai/gemini` (hydrogen-low), beide Seiten gelesen, keine Seitenbilder zurückgeblieben.
- Code-Rückweg am Kern für #4475 (2305991, `/ai/tts/sprechen`): am 01.12.2026 zurück auf `api-ai-20261201-161441`, Health grün 15:16:14Z (`/health` ohne `tts`, Route 404); wieder vor, Health grün 15:16:25Z (`tts.faehig: true`, ohne Bestätigung 403). Kein 502/503 im Journal. Live-Probe davor 15:15:52Z: gpt-4o-mini-tts mit `instructions`, 36 Zeichen, MP3 61 KB, Kostenbuch `openai_tts` 0,00054 $, Text nicht im Journal.
- Code-Rückweg am Kern für 6701/I21 (31800c0, private Konten, Aufräumen im Takt): am 02.12.2026 zurück auf `api-ai-20261202-080329`, Health grün 07:06:12Z (ohne `privat_auftrag`); wieder vor, Health grün 07:06:27Z, Takt in beiden Workern gestartet, kein 502/503. Erster Durchgang davor um 07:05:45Z: 243 Grabsteine (nur Steuerfelder), 33 Nebendateien und 16 Vision-Kopien gelöscht. Live-Auskunft mit dem Dienstausweis: unbekannte Adresse privat (404), offene Adresse nicht privat (200), unbekannte user_id nicht „offen“.
- Code-Rückweg am Kern für #4135 A1.4 Teil 2 (e7d9f62) und damit für alle Änderungen vom 02./03.12. nachts: am 03.12.2026 zurück auf `api-ai-20261203-034652` (9f48e42), Health grün 02:49:01Z (ohne `urteil_kunde`); wieder vor, Health grün 02:49:11Z (`.deployed-commit` e7d9f62). Kein 502/503 im Journal, vorher keine laufenden CLIs und keine laufenden Sprechaufträge.
- Code-Rückweg am Kern für #4852 (ec35926) und damit für alle Änderungen vom 04.12.: am 04.12.2026 zurück auf `api-ai-20261204-070925` (a9d3de6), Health grün 06:10:58Z; `/ai/tts/narrate/preview` strikt gab dort 502 `preparation_failed` (422 `unsupported_model gpt-5.6-sol`). Wieder vor, Health grün 06:11:13Z (`.deployed-commit` ec35926), dieselbe Vorschau 200 mit `chatgpt:gpt-6.1-terra`. `.env` unverändert (Hash, root 600), `AGY_RUECKFALL` im Prozess.
- Code-Rückweg am Kern für #4571 (90ff1f9): am 01.12.2026 zurück auf `api-ai-20261201-112059`, Health grün 10:22:01Z (`/ai/wege/ausfuehrbar` 404); wieder vor, Health grün 10:22:21Z (401 ohne Ausweis). `.env` unverändert (root 600).
- Code-Rückweg am Kern für #5143 (9e1e8eb, mit 369dbed) und damit für alle Änderungen vom 05.12.: am 05.12.2026 zurück auf `api-ai-20261205-012256` (eb2a293), Health grün 00:24:24Z, `GET /ai/kosten?gruppe=aufrufer_modell` dort 422. Wieder vor (`api-ai-pre-rollback-20261205-002417`), Health grün 00:24:41Z (`.deployed-commit` 9e1e8eb), dieselbe Abfrage mit `anbieter=agy&takt=stunde` 200. Kein 502/503 im Journal.

## Bekannte Grenzen

- Die Knoten haben verschiedene Layouts (Code-Pfad, Port, Benutzer, Upload-Ordner). Eine Vorgabe im Code passt nur zum Kern.
- Text und Vision hängen an Abo-Anmeldungen der CLIs. Laufen sie ab, scheitern die Wege mit 502, bis ein Mensch neu anmeldet.
- Bildweg `route=auto` (#5127): Kleine gpt-image-Aufträge laufen über das ChatGPT-Abo (codex image_gen) nur, wenn `<CODEX_HOME>/auth.json` eine Abo-Anmeldung zeigt. Fehlt sie, ist sie kaputt oder ein API-Schlüssel, geht `route=auto` direkt über die API (`routed_via: api`, Kostentor `confirm_api_billing`). Kann der Dienst die Datei nicht lesen (Kern, codex als alex), gilt das Abo als vorhanden. Der Abo-Weg startet codex ohne `OPENAI_API_KEY`; ohne Anmeldung scheitert er laut, statt die API zu nutzen. Kein Schalter je Instanz.
- Claude-Anmeldung (#4794): Den Bildschirm von `setup-token` liest die api-ai aus dem pty (Link, „Paste code“, Token `sk-ant-oat…`, bei falschem Code „OAuth error … Press Enter to retry“). Der Test sichert das mit einer Attrappe nach dem Stand von 2.1.330 ab. Bei einer neuen Fassung in `deploy/apiai/claude-fassung` deshalb einmal am Kern einen Vorgang starten und prüfen, dass ein Link kommt. Läuft die api-ai als root (hafner), schützt die Tokendatei nur gegen andere Benutzer. Widerrufen im Konto geht nur auf claude.ai durch den Inhaber; `DELETE` löscht nur die Datei.
- agy-Rückfall (#4990): Meldet agy für eine Modellgruppe (gemini, claude, vorgabe) „Individual quota reached“, läuft das erste freie Rückfallmodell aus `AGY_RUECKFALL`, bis zum gemeldeten Reset gleich ohne neuen Versuch. Die Antwort trägt `modell_rueckfall {von, nach, grund, bis}` sowie `model_requested` und `model_fallback`, das Journal die Zeile `agy modell_rueckfall`. Alle 30 min (`AGY_RUECKFALL_PROBE_S`) versucht genau ein Aufrufer das angefragte Modell; läuft es, ist der Vermerk aufgehoben (Kontowechsel, frühere Rückkehr). Scheitert die Probe anders als am Kontingent (CLI-Fehler, Zeitüberschreitung), bleibt der Vermerk, der Aufrufer bekommt den Rückfall, das Journal schreibt `agy modell_rueckfall probe gescheitert`. Der Vermerk gilt höchstens 8 Tage (`AGY_RUECKFALL_HOECHSTENS_S`). `/ai/verarbeitung` gibt `modell_rueckfall` und `model_fallback` ebenfalls weiter. Die Kette (und damit `/ai/verarbeitung`) überspringt agy nur, wenn es für das Modell keinen Rückfall gibt. `/ai/wege` zeigt bei `agy` dann `rueckfall` und `gruppen_erschoepft`. Ein Rückfall auf einen bezahlten Weg ist ausgeschlossen; als anderer Anbieter ist nur codex im ChatGPT-Abo möglich, und nur, wenn `codex` in `AGY_RUECKFALL` steht (#5044). Stufe `xhigh` wird beim Rückfall `high`.
- Untergrenze (#5044): Steht für eine Gruppe ein Wert in `AGY_RUECKFALL_UNTERGRENZE`, läuft ein Rückfallziel dieser Gruppe nur, solange ihr Wochenrest aus `AGY_FUELLSTAND_QUELLE` bekannt, höchstens `AGY_FUELLSTAND_HOECHSTENS_ALT_S` alt und mindestens so hoch ist. Fehlt der Wert, ist die Quelle nicht lesbar oder zu alt, gilt er als unter der Grenze: kein Claude, weiter zum nächsten Ziel (codex). Übersprungene Ziele stehen in `modell_rueckfall.uebersprungen` (Grund `untergrenze` oder `kontingent`), im Journal als `agy modell_rueckfall ueberspringt`. Eine kaputte Grenze (kein JSON, Wert außerhalb 0..1) wirkt nicht und steht laut im Journal. `/ai/wege` zeigt bei `agy` zusätzlich `untergrenze` und `fuellstand` (zuletzt gelesener Stand, ohne neu zu lesen); der Stand gilt je Worker-Prozess, ein Worker, der noch keinen Rückfall hatte, zeigt `stand_at: null`.
- agy im Kostenbuch (#5143): Jeder agy-Versuch steht als Zeile `anbieter=agy`, `art=abo` mit `ergebnis` und `konto=login:<AGY_RUN_AS_USER>` (die Google-Adresse ordnet Login im Usage-Sammler zu, #4988). Gestartete Läufe: `ok`, `kontingent`, `fehler`, `zeitueberschreitung`, gebucht an ihrem einzigen Eingang (`_gemini_einmal`), auch abgelehnte, mit Tokens, sofern agy welche meldet. Abweisungen ohne Google-Aufruf tragen `vorab: true`: `tagesdeckel` (/ai/claude über hydrogen, Kette), `vermerkt` (Gruppe als leer vermerkt, Weg gesperrt), `untergrenze`. Ein Aufruf mit Rückfall hat eine Zeile je Versuch. Eingabefehler vor dem Start (4xx, belegter Slot) sind kein agy-Aufruf und stehen nur im Aufruferprotokoll. `tokens_ein` enthält Denk-Tokens und, was agy als Eingabe meldet, samt Cache; getrennte Cache-Zahlen liefert agy nicht. Aufrufer ohne Kennung (weder X-Agent-Name noch JWT) bucht das Kostenbuch als `aufrufer=unbekannt` mit `adresse` (X-Real-IP, sonst erste XFF-Adresse, sonst Client) und `ua`. `GET /ai/kosten` zeigt sie als `unbekannt@<adresse>` (früher `ANONYM`). `X-Dienst` steht als `dienst` in der Zeile, nur mit Dienst-JWT (6586/I5). Auf `/ai/verarbeitung` wählt `X-Dienst` bei Kunden-Mandanten den Dienstweg (`prompt_agent`, `conversation`, sonst 422 `dienst_ungueltig`); beim Betreiber ist er nur Etikett (Form `[a-z0-9_-]{1,40}`, etwa `sprechstile`, #5144). Aufrufe über `/ai/extern/*` stehen als `extern:<kennung>/<X-Extern-Aufrufer>` (Quelle `extern`), geprüft vom Extern-Tor, nicht als X-Agent-Name. Lesen: `GET /ai/kosten?anbieter=agy&gruppe=aufrufer_modell&takt=stunde`, Recht `ai:kosten:lesen`. Jede Zeile trägt `ergebnisse` und `vorab`, die Reihe `stunde` (Stundenbeginn UTC). `erfasst_bis_utc` ist die Grenze zum Nachholen: Jede Buchung davor steht in der Antwort (2 s Puffer für laufende Schreiber). `stueck` zählt Versuche, `ergebnisse.ok` die erfolgreichen.
- Kette (#5044): Folgt in `/ai/kette` nach agy noch ein eigener Weg, nimmt agy keinen Rückfall; die Kette geht in ihrer Reihenfolge weiter (Google → ChatGPT → Claude). Ist die Gruppe des agy-Modells als leer vermerkt, fragt die Kette agy dann gar nicht erst (`versucht` zeigt `uebersprungen`); die halbstündliche Probe machen die übrigen Aufrufer. Ist agy der einzige Weg (`/ai/verarbeitung` mit `hydrogen`), bleibt der Rückfall samt Untergrenze.
- Claude-Weg (#4783): Kontingent → 503 `claude_account_unavailable` mit `grund: limit` und `resets_at` (ISO, gelesen aus dem Wortlaut der CLI, etwa „resets 3pm (Europe/Vienna)“). Bis dahin überspringt die Kette den Weg; ohne lesbare Zeit 24 h. Ein unbekannter neuer Wortlaut der CLI wird so zu 24 h Sperre. Ohne Anmeldung 503 `claude_account_unavailable` (`kein_konto` bzw. `anmeldung_nicht_lesbar`). Kein Rückfall auf einen anderen Anbieter.
- Schlüsselweg in der Kette (#5694): Eine Instanz ohne Abo (oneal) nennt in `KI_KETTE` den Weg `openai_schluessel`. Er läuft über den OpenAI-Schlüssel der Instanz (`OPENAI_API_KEY`) mit ihrer Tagesgrenze `OPENAI_TEXT_DAILY_MAX_USD`, dieselbe wie bei `KI_VERARBEITUNG=openai`. Modell nur `gpt-6-luna`, Effort `none`, `low` (Vorgabe) oder `medium`, sonst 422. Ausgabe bis 8000 Tokens, ohne `max_tokens` gleich 8000, weil der Planer der project-api keins schickt. Eingabe bis zur Rumpfgrenze der Kette, Zeitgrenze der Rest des Kettenbudgets. `/ai/openai` und `/ai/verarbeitung` bleiben bei 4000 Tokens und 40 000 Zeichen. Nennt ein Rumpf den Weg, ohne dass `KI_KETTE` ihn führt, kommt 403 `weg_nicht_freigegeben`, ohne Modellaufruf und ohne Rückfall. So bleibt er am Kern aus. Fehlen Schlüssel oder Tagesgrenze, zählt der Weg als `fehlt`, die Tagesgrenze gibt 429 `kontingent` mit `resets_at`. Gebucht wird im Kostenbuch als `openai_text`, `art=geld`.
- Aufräumen (6701/I21, ersetzt #4410): Nach 30 Tagen bleibt vom Auftrag nur ein Grabstein mit Steuerfeldern; Nebendateien (Alignment, Abschrift, Aufnahme) fallen weg. Bildkopien für CLI-Vision verfallen nach 1 h.
- Private Konten: Das Modell selbst sieht den Inhalt weiter (Anbieter des Abos bzw. Schlüssels). Ein privates Konto, das die storage-api nicht kennt, bekommt keine Ablage (403 `unknown_principal` → 503). Ohne Ablage-Schlüssel `ki-ablage` gibt es für private Konten keine Ablage.
- Uvicorn-Zugriffszeilen nennen Pfad und Status, keinen Inhalt; `print`-Ausgaben gehen am Journal-Filter vorbei, darum tragen sie keine Inhalte mehr.
- Der Deploy-Job entpackt nur und löscht nichts. Dateien, die im Repo längst fehlen, bleiben im Serving-Ordner liegen, etwa `ai/routes/cost_routes.py` und `ai/services/cost_service.py` am Kern (Stand 30.11.).
- Die Sperre für Kunden-Mandanten sieht nur Aufrufe mit geprüftem JWT eines Mandanten. Aufrufe nur mit `X-Agent-Name` oder ganz ohne Anmeldung erfasst sie nicht, das schließt erst das Kern-Tor (#1184, zurückgestellt).
- Ohne Eintrag im Zugangsregister weist die Sperre einen Kunden-Mandanten mit 403 `kein_dienstweg` ab. Für edera fehlt am 01.12. noch die Bilder-Vorgabe (`weg: pool`), die nur der Owner von edera setzen kann.
- Flow-Bilder (#5976): `resolution` (`1k`/`2k`) und `thinking_level` (`low`/`medium`/`high`) gibt es nur für `nano-banana-3`, bei anderen Modellen 422 `option_only_for_model` vor jedem Aufruf. `nano-banana-3` nimmt 14 Referenzbilder, die übrigen 10. `upscale: 8k` geht nur aus `nano-banana-3` mit `resolution: 2k` (sonst 422 `upscale_8k_requires`). Google Flow nimmt `nano-banana-pro` am 22.12.2026 vom Netz, danach rechnet useapi unter diesem Namen `nano-banana-3`. Die Antwort trägt dazu einen `hinweis`, und je Bild steht `model_name_type` als Rohwert von Flow. Welcher Wert zu welchem Modell gehört, dokumentiert useapi nicht. Das MCP-Werkzeug `genimage_flow` (mcp-server) reicht `resolution` und `thinking_level` noch nicht durch.
- SubQ (#5982): `POST /ai/subq` ist bezahlt (`confirm_api_billing`), nicht in `KI_KETTE`, für Kunden-Mandanten gesperrt wie `/ai/deepseek`. Gerechnet wird mit dem Preis der Drittlisten (0,10/0,50 $ je 1 M Token), weil SubQ die Preview als „Free“ führt; das Kostenbuch bucht `anbieter=subq` als `geschaetzt`. `temperature` ist bei SubQ fest 1 (sonst 422), `effort` geht als `reasoning_effort` (`low`, `high`, `max`), ohne `max_tokens` gelten 16000 (höchstens 64000, Reasoning zählt mit). Bilder, `tools`, Persona und `request_id` gibt der Weg nicht (422). Ein abgelehnter Aufruf (4xx, 402, 429) wird storniert, 5xx und Zeitüberschreitung behalten den Höchstbetrag. Kein MCP-Werkzeug (mcp-server).
- SubQ für Agenten (#6129): `…/ai/subq/v1` ist ein OpenAI-kompatibler Durchreicher für codex als `model_provider` (`wire_api = "responses"`). Es gibt `POST /responses` und `POST /chat/completions`, je mit Strom (SSE unverändert) und `tools`, dazu `GET /models`. Anmeldung (Cloud-Security 8b068356, Cloud-worker ac3cf0eb): Ein gültiges JWT entscheidet allein, auch wenn ein Schlüssel mitkommt. Es gilt nur `type=agent` mit dem Recht `ai:subq` (Geldrecht, vergibt AuthAPI mit Karte an Alex); Menschen- und Dienst-JWTs bekommen 403. Ohne JWT gilt der Schlüssel des Betreibers bzw. der Instanz. Dasselbe gilt für `POST /ai/subq`; `GET /ai/subq/cost-status` nur mit Schlüssel. `/ai/subq` steht in `_BEZAHLPFADE`, `/ai/subq/v1/` prüft selbst. `GET /models` nennt `context_window` und `max_output_tokens`. Pflichtkopf `X-Confirm-Api-Billing: true`, Fehler in OpenAI-Form. Der SubQ-Schlüssel bleibt in der api-ai. Es gelten derselbe Monatsdeckel und dieselbe Reservierung wie bei `/ai/subq`, die Kosten kommen aus `usage` bzw. `response.completed`. Endet ein Strom ohne Nutzungsangabe, bleibt der Höchstbetrag gebucht. Ohne `max_tokens` bzw. `max_output_tokens` setzt der Dienst 16000 (höchstens 64000), bei Chat-Strom `stream_options.include_usage`. **Namensräume (#6129, Cloud-worker d27cbe61):** codex ab 0.177 schickt MCP-Werkzeuge als `{"type":"namespace","name":"mcp__<server>","tools":[…]}`, SubQ übergeht solche Einträge still. Bei `/responses` macht der Dienst sie flach (`<ns>__<name>`, Beschreibung und `parameters` bleiben; über 64 Zeichen, ungültige Zeichen oder Dopplung: Kurzname mit Hash), ebenso Aufrufe mit `namespace` in `input` und ein `tool_choice` mit Namensraum. In der Antwort (ohne Strom `output[]`, im Strom `item` und `response.output[]`) bekommt jeder Aufruf, dessen Name in der Zuordnung dieser Anfrage steht, wieder `namespace` und `name`. Ohne Zustand, die Zuordnung entsteht je Anfrage aus `tools`; andere Stromereignisse bleiben Byte für Byte gleich. Das Journal zählt nur `N Werkzeuge aus Namensraeumen flach`. Schalter `SUBQ_NAMENSRAUM_FLACH`, Vorgabe an (Modul `ai/services/subq_namensraum.py`).
- Auf arkturian wird seit 14.11. nicht mehr ausgerollt. Ein Dienst dort hat einen alten Stand.
