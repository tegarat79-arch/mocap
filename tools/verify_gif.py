#!/usr/bin/env python3
"""Check a GIF's real per-frame delays by walking its blocks directly.

PIL's ImageSequence reports frame 0's delay for every frame, which hides
timing bugs, so we parse the Graphic Control Extensions ourselves.
"""
import struct
import sys


def _skip_subblocks(d, pos):
    """Skip a chain of length-prefixed sub-blocks, return the position after."""
    while True:
        n = d[pos]
        if n == 0:
            return pos + 1
        pos += 1 + n


def gif_timing(path):
    d = open(path, "rb").read()
    if d[:6] not in (b"GIF89a", b"GIF87a"):
        raise ValueError(f"{path}: not a GIF")
    w, h = struct.unpack("<HH", d[6:10])
    flags = d[10]
    pos = 13
    if flags & 0x80:
        pos += 3 * (2 ** ((flags & 0x07) + 1))
    delays, loops, frames = [], None, 0
    while pos < len(d):
        b = d[pos]
        if b == 0x3B:                      # trailer
            break
        if b == 0x21:                      # extension introducer
            label = d[pos + 1]
            pos += 2
            if label == 0xF9:              # graphic control
                size = d[pos]
                delays.append(struct.unpack("<H", d[pos + 2:pos + 4])[0])
                pos = _skip_subblocks(d, pos) if size == 0 else pos + 1 + size
                # the block is: size, payload..., terminator
                pos = _skip_subblocks(d, pos - 1) if d[pos - 1] == size else pos
                # simpler: after payload there is a 0 terminator
                if d[pos] == 0:
                    pos += 1
                else:
                    pos = _skip_subblocks(d, pos)
            elif label == 0xFF:            # application extension
                size = d[pos]
                ident = d[pos + 1:pos + 1 + size]
                p = pos + 1 + size
                first = True
                while True:
                    n = d[p]
                    if n == 0:
                        p += 1
                        break
                    if first and ident.startswith(b"NETSCAPE") and n >= 3:
                        loops = struct.unpack("<H", d[p + 2:p + 4])[0]
                    first = False
                    p += 1 + n
                pos = p
            else:                          # comment / plain text
                pos = _skip_subblocks(d, pos)
        elif b == 0x2C:                    # image descriptor
            frames += 1
            pos += 10
            lf = d[pos - 9]
            if lf & 0x80:                  # local colour table
                pos += 3 * (2 ** ((lf & 0x07) + 1))
            pos += 1                       # LZW minimum code size
            pos = _skip_subblocks(d, pos)
        else:
            raise ValueError(f"{path}: unexpected block 0x{b:02x} at {pos}")
    # GIF delays are centiseconds, so total seconds = sum(delays) / 100
    return dict(size=(w, h), frames=frames, gce=len(delays), delays=delays,
                seconds=sum(delays) / 100.0, loop=loops)


def main(argv):
    bad = 0
    for p in argv:
        r = gif_timing(p)
        ok = (r["frames"] == r["gce"] and r["frames"] > 0)
        bad += 0 if ok else 1
        print(f"{p}\n  {r['size'][0]}x{r['size'][1]}  {r['frames']} frames  "
              f"{r['seconds']:.3f}s  loop={r['loop']}  "
              f"delays={sorted(set(r['delays']))}cs  {'ok' if ok else 'FRAME MISMATCH'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
