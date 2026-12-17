"""Monatsdatei eines Kostenzaehlers prozessuebergreifend fortschreiben (#7228, ReviewCodex 36001 M1).

api-ai laeuft mit zwei uvicorn-Prozessen. Jeder haelt den Zaehler als Singleton im
Speicher. Ohne gemeinsame Sperre schrieb der eine Prozess seinen alten Stand ueber die
Buchung des anderen. Darum gilt fuer jeden Schreiber der Monatsdatei:

    with self._data_lock, self._datei_sperre():
        self._frisch_laden()      # verbindlich, nicht nur bei neuerer mtime
        ... aendern ...
        ok = self._save_data()    # atomar (tmp + replace), meldet Erfolg

`_save_data` verschluckt einen Schreibfehler nicht mehr still, sondern gibt False zurueck
(und protokolliert). Die bisherigen Aufrufer bleiben ohne Ausnahme; wer den Erfolg braucht
(der Durchreicher fuer seine Reservierung), liest den Rueckgabewert.

Vorausgesetzt am Zaehler: `data_dir`, `data_file`, `_usage_data`, `_alerts_sent`, `_data_lock`,
`_reset_monthly_data()`.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)


class DateiZaehler:
    """Mixin fuer DeepSeekCostTracker und MinimaxCostTracker."""

    @contextlib.contextmanager
    def _datei_sperre(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        pfad = self.data_dir / f".{self.data_file.name}.lock"
        fd = os.open(pfad, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _frisch_laden(self) -> None:
        """Liest die Monatsdatei, falls vorhanden. Unlesbar: Stand im Speicher behalten
        (nie auf 0 zuruecksetzen, das oeffnete den Deckel)."""
        f = self.data_file
        if not f.exists():
            if self._usage_data.get("month") != datetime.now().strftime("%Y-%m"):
                self._reset_monthly_data()
            return
        try:
            with open(f, "r") as fh:
                frisch = json.load(fh)
        except (OSError, ValueError) as e:
            logger.error("%s: Monatsdatei unlesbar (%s), Stand im Speicher bleibt",
                         type(self).__name__, type(e).__name__)
            return
        if isinstance(frisch, dict):
            frisch["_file_mtime"] = f.stat().st_mtime
            self._usage_data = frisch
            self._alerts_sent = set(frisch.get("alerts_sent", []))

    def _save_data(self) -> bool:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self._usage_data["alerts_sent"] = list(self._alerts_sent)
            self._usage_data["last_updated"] = datetime.now().isoformat()
            ziel = self.data_file
            tmp = ziel.with_name(f".{ziel.name}.{os.getpid()}.tmp")
            with open(tmp, "w") as f:
                json.dump(self._usage_data, f, indent=2)
            os.replace(tmp, ziel)
            self._usage_data["_file_mtime"] = ziel.stat().st_mtime
            return True
        except Exception as e:                                       # noqa: BLE001
            logger.error("%s: Monatsdatei nicht gespeichert (%s)", type(self).__name__, e)
            return False

    def stand_eur(self) -> float:
        """Gebuchte Kosten des Monats, verbindlich aus der Datei."""
        with self._data_lock, self._datei_sperre():
            self._frisch_laden()
            if self._usage_data.get("month") != datetime.now().strftime("%Y-%m"):
                return 0.0
            return float(self._usage_data.get("total_cost_eur", 0) or 0)
