#!/usr/bin/env python3
"""
Test Warden EDR component
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path

# Add mocap to path
sys.path.insert(0, "/home/user/mocap")

from warden.warden import Warden

def test_warden_initialization():
    """Test Warden initialization and state loading."""
    print("Testing Warden initialization...")
    warden = Warden()
    assert warden.state["status"] == "active"
    assert "last_resume" in warden.state
    print("✓ Warden initialization passed")

def test_warden_state_persistence():
    """Test Warden state saving and loading."""
    print("Testing Warden state persistence...")
    warden = Warden()
    original_status = warden.state["status"]
    warden.state["status"] = "test_status"
    warden._save_state()
    
    # Load new instance
    new_warden = Warden()
    assert new_warden.state["status"] == "test_status"
    
    # Restore original
    new_warden.state["status"] = original_status
    new_warden._save_state()
    print("✓ Warden state persistence passed")

def test_warden_resume():
    """Test Warden resume capability."""
    print("Testing Warden resume capability...")
    warden = Warden()
    warden.state["status"] = "interrupted"
    warden._save_state()
    
    resumed = warden.resume_process()
    assert resumed is True
    assert warden.state["status"] == "active"
    print("✓ Warden resume capability passed")

def test_warden_integration():
    """Test Warden integration with Scavenger launcher."""
    print("Testing Warden integration...")
    launcher_path = "/home/user/.local/bin/scavenger"
    if os.path.exists(launcher_path):
        with open(launcher_path, "r") as f:
            content = f.read()
        assert "WARDEN START" in content
        assert "WARDEN END" in content
        print("✓ Warden integration in launcher passed")
    else:
        print("⚠ Launcher not found, skipping integration test")

def main():
    print("Running Warden EDR tests...\n")
    
    try:
        test_warden_initialization()
        test_warden_state_persistence()
        test_warden_resume()
        test_warden_integration()
        
        print("\n✓ All Warden EDR tests passed")
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ Warden EDR test failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
