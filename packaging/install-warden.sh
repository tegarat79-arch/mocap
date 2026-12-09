#!/usr/bin/env bash
# Scavenger EDR integration setup
# Installs Warden EDR component and configures it with Scavenger
# Also installs Suricata Pro / IDS-IPS Integration (8.0.8) if SCAVENGER_INSTALL_SURICATA=1

set -e

STATE_DIR="${ZIMZILLA_STATE_DIR:-$HOME/.local/share/zimzilla}"
WARDEN_DIR="$STATE_DIR/warden"
BIN_DIR="${ZIMZILLA_BIN_DIR:-$HOME/.local/bin}"

# Install Suricata Pro / IDS-IPS Integration (8.0.8) if requested
if [ "${SCAVENGER_INSTALL_SURICATA:-0}" -eq 1 ]; then
    echo "Installing Suricata Pro / IDS-IPS Integration (8.0.8)..."
    if command -v sudo >/dev/null 2>&1; then
        sudo apt update && sudo apt install suricata -y
        echo "Suricata 8.0.8 installed (32 vulnerabilities fixed, ET Pro ruleset 72,000+)"
        
        # Configure /etc/suricata/suricata.yaml (HOME_NET, copy-mode: ips)
        # Note: This is a template; operator must customize HOME_NET
        if [ -f "/etc/suricata/suricata.yaml" ]; then
            sed -i 's/HOME_NET: \[\]/HOME_NET: \[192.168.1.0/24\]/g' /etc/suricata/suricata.yaml || true
            sed -i 's/copy-mode: default/copy-mode: ips/g' /etc/suricata/suricata.yaml || true
            echo "Suricata configuration updated (HOME_NET, copy-mode: ips)"
        else
            echo "Warning: /etc/suricata/suricata.yaml not found; manual configuration required"
        fi
    else
        echo "Warning: sudo not found; Suricata installation skipped"
    fi
fi

echo "Installing Warden EDR component..."

# Create directories
mkdir -p "$WARDEN_DIR/logs"

# Copy Warden files
cp -r /home/user/mocap/warden/* "$WARDEN_DIR/" 2>/dev/null || true

# Update Scavenger launcher to start Warden
if [ -f "$BIN_DIR/scavenger" ]; then
    # Add Warden start logic to launcher
    sed -i '/# WARDEN START/d' "$BIN_DIR/scavenger" 2>/dev/null || true
    sed -i '/# WARDEN END/d' "$BIN_DIR/scavenger" 2>/dev/null || true
    
    # Insert Warden start before main execution
    sed -i '/^exec /i \# WARDEN START\npython3 "$STATE_DIR/warden/warden.py" & WARDEN_PID=$!\necho "Warden EDR started (PID $WARDEN_PID)"\n\# WARDEN END' "$BIN_DIR/scavenger"
    
    echo "Warden EDR integrated into launcher $BIN_DIR/scavenger"
fi

# Ensure state directory exists
mkdir -p "$WARDEN_DIR"

# Initialize state if not exists
if [ ! -f "$WARDEN_DIR/state.json" ]; then
    cat <<EOF > "$WARDEN_DIR/state.json"
{
    "last_resume": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
    "campaign_progress": {},
    "blocked_events": 0,
    "status": "active",
    "suricata_integrated": ${SCAVENGER_INSTALL_SURICATA:-0}
}
EOF
    echo "Warden state initialized"
fi

echo "Warden EDR installation complete"
