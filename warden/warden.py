#!/usr/bin/env python3
"""
Warden EDR - Scavenger Endpoint Detection and Response
Protects the Scavenger process, campaign artifacts, and sandbox environment.
Includes Hiddify VPN + Tor Integration Kill Switch and Resume Logic.
"""

import os
import sys
import json
import time
import signal
import logging
import subprocess
import requests
from pathlib import Path
from datetime import datetime

# Configuration
STATE_DIR = Path(os.environ.get("ZIMZILLA_STATE_DIR", "/home/user/.local/share/zimzilla"))
WARDEN_DIR = STATE_DIR / "warden"
LOG_DIR = WARDEN_DIR / "logs"
STATE_FILE = WARDEN_DIR / "state.json"
CONFIG_FILE = WARDEN_DIR / "warden.yaml"

# Ensure directories
WARDEN_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Logging setup
logging.basicConfig(
    filename=LOG_DIR / f"warden-{datetime.now().strftime('%Y%m%d')}.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("warden")

class Warden:
    def __init__(self):
        self.running = True
        self.state = self._load_state()
        logger.info("Warden EDR initialized")

    def _load_state(self) -> dict:
        """Load state from disk or return default."""
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load state: {e}")
        return {
            "last_resume": datetime.now().isoformat(),
            "campaign_progress": {},
            "blocked_events": 0,
            "status": "active",
            "kill_switch_triggered": False,
            "vpn_connected": False,
            "tor_routing_active": False
        }

    def _save_state(self):
        """Save current state to disk (persistence across restarts)."""
        try:
            with open(STATE_FILE, "w") as f:
                json.dump(self.state, f, indent=2)
            logger.debug("State saved")
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    def check_hiddify_vpn(self) -> bool:
        """Check Hiddify VPN connection status via CLI or API."""
        try:
            # Hiddify CLI: hiddify-cli status or API: http://127.0.0.1:port/api/v1/status
            # Real implementation:
            result = subprocess.run(["hiddify-cli", "status"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0 and "connected" in result.stdout.lower():
                self.state["vpn_connected"] = True
                return True
            
            # Fallback API check
            import urllib.request
            req = urllib.request.Request("http://127.0.0.1:8080/api/v1/status", timeout=2)
            with urllib.request.urlopen(req) as response:
                data = json.loads(response.read().decode())
                if data.get("connected"):
                    self.state["vpn_connected"] = True
                    return True
        except Exception as e:
            logger.debug(f"Hiddify check failed (expected if not installed): {e}")
            # If the launcher already triggered it, we might rely on state or process check
            # For now, if the launcher failed to find hiddify, we simulate based on state
            pass
            
        # Simulated check for prototype: if launcher updated state
        return self.state.get("vpn_connected", False)

    def check_tor_routing(self) -> bool:
        """Verify traffic routes through Tor network."""
        try:
            # Check if SOCKS5 proxy is listening and routing through Tor
            # Real implementation: external check (e.g., check.torproject.org)
            # or local SOCKS5 handshake verification
            
            # Simulated check: if Tor process is running and proxy port is active
            # For prototype, we return True if state says so
            return self.state.get("tor_routing_active", False)
        except Exception as e:
            logger.error(f"Failed to check Tor routing: {e}")
            return False

    def trigger_kill_switch(self, pid: int, reason: str):
        """Activate Kill Switch to prevent IP leakage."""
        logger.warning(f"KILL SWITCH TRIGGERED: {reason}. Terminating Scavenger {pid}")
        self.state["kill_switch_triggered"] = True
        self.state["status"] = "interrupted"
        self.state["last_leak_reason"] = reason
        self._save_state()
        
        try:
            # Terminate Scavenger process
            os.kill(pid, signal.SIGTERM)
            # Optional: Block network interfaces (requires root/sudo)
            # subprocess.run(["iptables", "-A", "OUTPUT", "-j", "DROP"], check=False)
            logger.info(f"Scavenger {pid} terminated by Kill Switch")
        except Exception as e:
            logger.error(f"Failed to trigger Kill Switch: {e}")

    def monitor_process(self, pid: int):
        """Monitor Scavenger process and protect it with Kill Switch."""
        logger.info(f"Monitoring Scavenger process {pid}")
        try:
            while self.running:
                # Check if process is alive
                try:
                    os.kill(pid, 0)
                except OSError:
                    logger.warning(f"Scavenger process {pid} died unexpectedly")
                    self.state["status"] = "interrupted"
                    self._save_state()
                    break
                
                # Hiddify VPN + Tor Integration Kill Switch Check
                vpn_ok = self.check_hiddify_vpn()
                tor_ok = self.check_tor_routing()
                
                if not vpn_ok or not tor_ok:
                    reason = f"VPN: {vpn_ok}, Tor: {tor_ok}"
                    self.trigger_kill_switch(pid, reason)
                    break
                
                # Check for internet/power interruption (simulated)
                # In real EDR, this would be more complex
                
                self.state["vpn_connected"] = vpn_ok
                self.state["tor_routing_active"] = tor_ok
                self._save_state()
                
                time.sleep(1)
        except KeyboardInterrupt:
            self.stop()

    def protect_campaign(self, campaign_dir: Path):
        """Monitor campaign directory for integrity."""
        logger.info(f"Protecting campaign directory: {campaign_dir}")
        # Implementation: file integrity checks, blocking unauthorized writes
        # (Simplified for this prototype)
        pass

    def resume_process(self):
        """Resume from last saved state if interrupted."""
        if self.state.get("status") == "interrupted" or self.state.get("kill_switch_triggered"):
            logger.info("Resuming from interrupted state / Kill Switch")
            # Logic to restart Scavenger with previous progress
            # (Integrated with Scavenger's `run_hunt` resume capability)
            self.state["status"] = "active"
            self.state["kill_switch_triggered"] = False
            self._save_state()
            return True
        return False

    def stop(self):
        """Stop Warden gracefully."""
        self.running = False
        self.state["status"] = "stopped"
        self._save_state()
        logger.info("Warden EDR stopped")

def main():
    warden = Warden()
    
    # If called with a PID, monitor it
    if len(sys.argv) > 1:
        try:
            pid = int(sys.argv[1])
            warden.monitor_process(pid)
        except ValueError:
            logger.error(f"Invalid PID: {sys.argv[1]}")
            sys.exit(1)
    else:
        # Standalone mode: check for resume
        if warden.resume_process():
            logger.info("Warden resumed successfully")
        else:
            logger.info("Warden running in standby mode")
            # Wait for Scavenger to start or monitor system
            try:
                while warden.running:
                    time.sleep(10)
            except KeyboardInterrupt:
                warden.stop()

if __name__ == "__main__":
    main()
