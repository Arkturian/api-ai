# #6832: dienstbenutzer.py mit echten Benutzern, sudo und codex, aber ohne systemd (systemctl ist eine Attrappe).
#   docker build -f tools/probe_6832/Dockerfile -t api-ai-6832-probe .
#   docker run --rm --cap-add SYS_PTRACE api-ai-6832-probe
# SYS_PTRACE: root liest sonst im Container /proc/<pid>/environ fremder Benutzer nicht, auf einer Box schon.
FROM debian:12-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends sudo nodejs npm python3 ca-certificates procps >/dev/null && npm install -g --no-fund --no-audit @openai/codex@0.177.4 >/dev/null
COPY deploy/apiai /src/deploy/apiai
COPY ai/data/codex_text_anweisung.md /opt/agentos/api-ai/ai/data/codex_text_anweisung.md
COPY tools/probe_6832/dienst.py tools/probe_6832/probe.py /src/
CMD ["python3", "-u", "/src/probe.py"]
