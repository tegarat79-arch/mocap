# Hiddify VPN + Tor Integration Architecture

## 1. Integration Points for Scavenger Launcher

### 1.1 Hiddify VPN CLI/API Trigger
Hiddify App (`https://github.com/hiddify/hiddify-app`) provides a multi-platform auto-proxy client supporting Sing-box, X-ray, TUIC, Hysteria, Reality, Trojan, SSH.
- **Trigger Mechanism**: Scavenger launcher (`/home/user/.local/bin/scavenger`) will invoke Hiddify CLI/API before starting the ZimZilla harness.
- **Command Pattern**:
  - Linux: `hiddify-cli connect --profile <profile_name>` or API `POST /api/v1/connect`
  - macOS: `hiddify connect --profile <profile_name>`
  - Windows: `hiddify.exe connect --profile <profile_name>`
- **Profile Configuration**: A dedicated `scavenger-tor` profile will be created in Hiddify that routes traffic through Tor network (via Sing-box or X-ray SOCKS5/HTTP proxy to Tor).
- **Pre-execution Check**: Launcher verifies Hiddify connection status before proceeding with `/bug-hunt`.

### 1.2 Tor Routing Integration
- **Target Files**: `zimzilla/tools.py`, `zimzilla/browser.py`
- **Implementation**:
  - Modify `zimzilla/tools.py` to route network requests (web_fetch, suite_repeater, etc.) through Tor SOCKS5 proxy (default 127.0.0.1:9050 or Hiddify-provided port).
  - Modify `zimzilla/browser.py` to configure Obscura/Chromium with Tor proxy settings.
  - Environment Variable: `SCAVENGER_BROWSER_PROXY="socks5://127.0.0.1:9050"` (or Hiddify dynamic port).

## 2. Warden EDR Kill Switch & Tor IP Leakage Prevention

### 2.1 Kill Switch Logic Extension (`warden/warden.py`)
- **Mechanism**: Monitor network interface state and Hiddify connection status.
- **Implementation**:
  - Add `check_vpn_connection()` method: Verifies Hiddify API `/api/v1/status` returns `connected`.
  - Add `check_tor_routing()` method: Verifies traffic routes through Tor exit nodes (via external check or local SOCKS5 handshake).
  - **Kill Switch Trigger**: If VPN disconnects OR Tor routing fails, immediately terminate Scavenger process (`os.kill(pid, signal.SIGTERM)`) and block network interfaces (via iptables/firewall rules or local route deletion).
  - **State Persistence**: Save `kill_switch_triggered: true` and `last_known_ip` in `warden/state.json`.

### 2.2 Tor-Specific IP Leakage Prevention
- **Browser Layer (`zimzilla/browser.py`)**:
  - Disable WebRTC (prevents local IP leak).
  - Enforce SOCKS5 proxy only (no direct DNS resolution).
  - Verify proxy binding before page navigation.
- **Network Layer (`zimzilla/tools.py`)**:
  - Override `_tool_web_fetch` and `_tool_suite_repeater` to enforce proxy and reject non-Tor exits.
  - Add `_verify_tor_exit()` check before any outbound request.

## 3. Internet/Power Interruption Resume Logic

### 3.1 Warden EDR Integration
- **State Tracking**: Warden tracks `campaign_progress` in `state.json`.
- **Resume Trigger**: When internet/power returns (detected by Warden), trigger Scavenger resume via `warden.resume_process()`.
- **Scavenger Integration**: `zimzilla/hunt.py` `run_hunt` will accept `resume_state` parameter to continue from last wave/finding.
- **Power Interruption**: Warden monitors battery/AC status (via `psutil` or system calls) and triggers Kill Switch + State Save before shutdown.

### 3.2 Implementation Steps
1. Extend `warden/warden.py` with VPN/Tor monitoring and Kill Switch.
2. Update `zimzilla/browser.py` with Tor proxy enforcement and WebRTC disable.
3. Update `zimzilla/tools.py` with network routing and IP leakage checks.
4. Update Scavenger launcher to trigger Hiddify connection.
5. Validate with health checks (Warden state, Tor exit verification, VPN status).

## 4. Health Check Validation
- **Warden Test**: `tests/test_warden.py` extended with Kill Switch and Tor routing tests.
- **Browser Test**: Verify Obscura/Chromium uses Tor proxy and WebRTC is disabled.
- **Network Test**: Confirm all Scavenger traffic routes through Tor (via `curl -x socks5://127.0.0.1:9050 https://check.torproject.org` equivalent).
- **Launcher Test**: Verify Hiddify connection trigger and Kill Switch activation on disconnection.

## 5. Repository Update Plan
1. Commit architecture design and implementation changes to `arena/e43001d5-mocap`.
2. Run local Scavenger health checks (`/home/user/.local/bin/scavenger health`).
3. Push changes and open PR to private `main`.
4. Merge after validation.

## References
- Hiddify App: https://github.com/hiddify/hiddify-app (commit 52eae01 fixes Kill Switch alignment)
- Tor Project: https://www.torproject.org (routing specification)
- Scavenger: `/home/user/mocap` (current branch `arena/e43001d5-mocap`)
