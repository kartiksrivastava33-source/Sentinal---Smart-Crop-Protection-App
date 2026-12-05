#!/bin/bash
# Run this script on the Jetson from the project root with sudo.
set -e
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="${SUDO_USER:-$USER}"
cat > /etc/systemd/system/sentinel.service <<EOF
[Unit]
Description=Sentinel Smart Crop Protection
After=network-online.target sound.target
Wants=network-online.target

[Service]
Type=simple
User=${USER_NAME}
WorkingDirectory=${PROJECT_DIR}
Environment=SENTINEL_AUDIO_DEVICE=plughw:2,0
ExecStart=/usr/bin/python3 -u -m src.combined_runner
Restart=on-failure
RestartSec=5
KillSignal=SIGINT
TimeoutStopSec=15

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable sentinel.service
systemctl restart sentinel.service
systemctl --no-pager --full status sentinel.service
