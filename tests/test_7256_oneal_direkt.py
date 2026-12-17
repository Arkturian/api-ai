"""#7256: api-ai rollt direkt vom Kern nach oneal aus, ohne Sprung ueber den Hub.

Der Waechter oneal-job-start.sh (#7257) laesst nur Arkturian/api-ai
deploy.yml@main mit dem Job deploy-aiserver durch. Diese Tests halten fest,
dass der Job so heisst, auf dem oneal-Runner laeuft und weder appleboy noch
die Hub-Geheimnisse noch den alten Schluessel oneal_aiserver benutzt.
"""
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "deploy.yml"


def _job():
    daten = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return daten["jobs"]["deploy-aiserver"]


def test_job_heisst_wie_im_waechter():
    daten = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert "deploy-aiserver" in daten["jobs"]


def test_laeuft_auf_dem_oneal_runner():
    assert _job()["runs-on"] == ["self-hosted", "oneal"]


def test_kein_appleboy_kein_hub():
    job = _job()
    text = yaml.safe_dump(job["steps"])
    for schritt in job["steps"]:
        assert "appleboy" not in str(schritt.get("uses", ""))
    for verboten in ("DEPLOY_HOST", "DEPLOY_SSH_KEY", "DEPLOY_USER", "oneal_aiserver", "@aiserver.oneal.eu", "~/.ssh/"):
        assert verboten not in text, verboten


def test_ssh_oneal_direkt_mit_festem_commit():
    lauf = "\n".join(s.get("run", "") for s in _job()["steps"])
    assert "ssh oneal " in lauf
    assert "set -euo pipefail" in lauf
    assert "^[0-9a-f]{40}$" in lauf
    assert "StrictHostKeyChecking=no" not in lauf
