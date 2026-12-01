FROM python:3.12-slim

# BackgroundCodeExecToolProvider needs tmux and procps (pgrep, ps) in the sandbox
RUN apt-get update && \
    apt-get install -y --no-install-recommends bash tmux procps && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
