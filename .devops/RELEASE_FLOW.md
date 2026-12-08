# 🚀 Release Flow Overview

## Branches
- **`dev`** – Integration branch for day-to-day work.
- **`main`** – Production branch; pushing here triggers the deployment workflow.

## Typical Release Steps
1. Develop features on short-lived branches branched off `dev`.
2. Merge into `dev` via pull request. CI (`dev.yml`) runs automatically.
3. When ready to ship, ensure `dev` is green and run `.devops/scripts/release.sh`.
4. The script fast-forwards `main`, pushes to GitHub, and GitHub Actions (`deploy.yml`) handles build + deploy.
5. Monitor the workflow run with `gh run watch` or via the Actions tab.
6. Validate `/health` on the Kern: `commit` must equal the main tip (since #5498 the Kern runs from `/opt/api-ai/app`, installed by `agentos-deploy` + `deploy/install.sh`).

## Rollback Strategy
- Kern: revert the offending commit on `main` and release (agentos-deploy only installs the tip of main). Manual way back via `/opt/api-ai/app.prev`: see `docs/INSTANZ.md`, section Rückweg.
- `.devops/rollback.sh` (restore of `/var/www/api-ai.arkturian.com` from `/var/backups`) was removed with #5543; that tree no longer exists.
