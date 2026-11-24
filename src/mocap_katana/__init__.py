"""Markerless katana mo-cap: body + sword rigging from video, frame by frame.

Typical use
-----------
    from mocap_katana.pipeline import run_video

    run_video("videos/strike_01.mp4", "out/strike_01", mode="full")
"""

__version__ = "0.1.0"

from .pipeline import run_video, RunConfig  # noqa: F401

__all__ = ["run_video", "RunConfig", "__version__"]
