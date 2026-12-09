#!/usr/bin/env bash
# Scavenger EDR integration setup
# Installs Warden EDR component and configures it with Scavenger

set -e

STATE_DIR="${ZIMZILLA_STATE_DIR:-$HOME/.local/share/zimzilla}"
WARDEN_DIR="$STATE_DIR/warden"
BIN_DIR="${ZIMZILLA_BIN_DIR:-$HOME/.local/bin}"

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
    "status": "active"
}
EOF
    echo "Warden state initialized"
fi

echo "Warden EDR installation complete"
