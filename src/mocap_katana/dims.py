"""Canonical katana dimensions - single source of truth for the whole project.

The mocap sword tracker needs the total length (kashira -> kissaki) as a prior,
the asset generator needs every detail, and the animation layer needs the
sheath mouth / koiguchi position.  They must agree, so they live here.

Reference: a dō-standard samurai katana (shinogi-zukuri, torii-zori):

    nagasa (blade)              70.0 cm   = 2 shaku 3 sun 1 bu
    tsuka  (hilt)               26.0 cm
    total kashira -> kissaki    96.0 cm
    sori   (curvature)           1.8 cm
    motohaba (width at habaki)   3.0 cm
    sakihaba (width near tip)    2.2 cm
    kasane  (spine thickness)    0.70 cm
    kissaki length               4.0 cm
    tsuba diameter               7.5 cm
"""
from __future__ import annotations

NAGASA = 0.700          # blade, habaki -> kissaki
TSUKA = 0.260           # hilt, fuchi -> kashira
TOTAL_LEN_M = NAGASA + TSUKA            # 0.96 m, kashira -> kissaki
TSUKA_FRAC = TSUKA / TOTAL_LEN_M        # 0.2708
TSUBA_FRAC = TSUKA_FRAC                 # tsuba sits at the end of the hilt
BLADE_LEN_M = NAGASA

SORI = 0.018
MOTOHABA = 0.030
SAKIHABA = 0.022
KASANE = 0.0070
KISSAKI_LEN = 0.040
TSUBA_DIAMETER = 0.075
TSUBA_THICKNESS = 0.005

# the point on the hilt where the right hand grips (fraction from kashira)
GRIP_RIGHT_FRAC = 0.10
# the point where the left hand grips (fraction from kashira)
GRIP_LEFT_FRAC = 0.24

# sheath: the scabbard mouth (koiguchi) sits just below the tsuba
SAYA_CLEARANCE = 0.0012
SAYA_KOIGUCHI_FRAC = TSUKA_FRAC        # where the blade disappears into the saya


def as_dict() -> dict:
    return {k: v for k, v in globals().items()
            if k.isupper() and isinstance(v, (int, float))}
