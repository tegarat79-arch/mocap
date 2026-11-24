#!/usr/bin/env python3
"""Unit checks for the guard classifier (fast, no video needed)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mocap_katana.guards import classify_guard

# (name, tip_h, hilt_h, tip_dx, hilt_dx, angle_deg, expected)
CASES = [
    ("chudan",      0.75,  0.70,  0.85,  0.05,  -5,  "chudan"),
    ("chudan low",  0.45,  0.35,  0.80,  0.00,   8,  "chudan"),
    ("jodan",       2.10,  1.55,  0.30, -0.10,  80,  "jodan"),
    ("gedan",      -1.20, -0.60,  0.60,  0.05, -120, "gedan"),
    ("hasso R",     1.60,  1.05,  0.10,  0.45,  85,  "hasso"),
    ("waki",       -0.30,  0.02, -0.90,  0.30,  170, "waki"),
    ("side_high",   1.60,  0.55,  0.10,  0.00,  55,  "side_high"),
    ("side_right",  1.45,  0.50,  1.20,  0.10,  40,  "side_right"),
    ("side_left",   1.45,  0.50, -1.20, -0.10, 140,  "side_left"),
    ("kasumi",      1.10,  0.60,  1.40, -0.10,  60,  "kasumi"),
]
bad = 0
for name, th, hh, tdx, hdx, ang, exp in CASES:
    got, conf = classify_guard(th, hh, tdx, hdx, ang)
    ok = got == exp
    bad += not ok
    print(f"{'ok ' if ok else 'FAIL'} {name:12s} -> {got:10s} (expected {exp:10s}) conf={conf:.2f}")
print(f"\n{len(CASES)-bad}/{len(CASES)} passed")
sys.exit(1 if bad else 0)
