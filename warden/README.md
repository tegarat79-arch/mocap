# Warden EDR for Scavenger

Warden is the Endpoint Detection and Response (EDR) component bundled with Scavenger.
It monitors the sandbox/host environment, blocks unauthorized access, logs events,
and protects the Scavenger process and its campaign artifacts.

## Features
- Process monitoring and blocking
- File integrity checks for campaign directories
- Network egress control (aligned with Obscura safeguards)
- State persistence across restarts (resume capability)
- Integration with Scavenger's `/bug-hunt` campaign lifecycle

## Installation
Integrated via `install.sh` into `/home/user/.local/share/zimzilla/warden`.

## Usage
- Starts automatically with Scavenger launcher (`/home/user/.local/bin/scavenger`).
- Logs stored in `/home/user/.local/share/zimzilla/warden/logs`.
- Configurable via `warden.yaml` in the campaign directory.
