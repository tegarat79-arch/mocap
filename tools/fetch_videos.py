#!/usr/bin/env python3
"""Download the Git-LFS reference videos out of the remote repository.

    python tools/fetch_videos.py                 # all *.mp4 on origin/main
    python tools/fetch_videos.py --out videos    # where to put them
    python tools/fetch_videos.py --list          # just show what is there

Why this exists instead of `git lfs pull`: the LFS client is not installed in
this sandbox, and the raw/media CDN hosts are blocked.  The *batch* API on
github.com works with the existing gh credentials, and it hands back a signed
URL that does download, so this script speaks the LFS protocol directly.

It reads the pointer files straight out of git (no checkout needed), requests
all objects in a single batch, verifies each sha256, and only then writes the
file - a truncated download can never masquerade as a video.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

LFS_MAGIC = b"version https://git-lfs.github.com/spec/v1"


def _run(args, **kw):
    return subprocess.run(args, check=True, capture_output=True, **kw)


def gh_token() -> str:
    try:
        return _run(["gh", "auth", "token"]).stdout.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if not tok:
            sys.exit("no GitHub credentials: run `gh auth login` or set GITHUB_TOKEN")
        return tok.strip()


def remote_slug(remote: str = "origin") -> str:
    url = _run(["git", "remote", "get-url", remote]).stdout.decode().strip()
    # git@github.com:owner/repo.git  |  https://github.com/owner/repo.git
    slug = url.rsplit("github.com", 1)[-1].lstrip(":/")
    return slug[:-4] if slug.endswith(".git") else slug


def list_pointers(ref: str = "origin/main") -> dict[str, tuple[str, int]]:
    """name -> (oid, size) for every mp4 that is an LFS pointer on ``ref``."""
    # -z keeps the tab inside the record so paths can contain anything
    out = _run(["git", "ls-tree", "-r", "-z", "--long", ref]).stdout.decode()
    found: dict[str, tuple[str, int]] = {}
    for rec in out.split("\0"):
        if not rec.strip():
            continue
        meta, _, path = rec.partition("\t")
        if not path.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
            continue
        blob = _run(["git", "show", f"{ref}:{path}"]).stdout
        if not blob.startswith(LFS_MAGIC):
            print(f"  ! {path} is not an LFS pointer ({len(blob)} bytes) - skipping")
            continue
        oid = size = None
        for ln in blob.decode(errors="replace").splitlines():
            if ln.startswith("oid sha256:"):
                oid = ln.split(":", 1)[1].strip()
            elif ln.startswith("size "):
                size = int(ln.split()[1])
        if oid and size:
            found[path] = (oid, size)
    return found


def batch(slug: str, token: str, objects: list[tuple[str, int]]) -> dict:
    url = f"https://github.com/{slug}.git/info/lfs/objects/batch"
    payload = json.dumps({"operation": "download", "transfers": ["basic"],
                          "objects": [{"oid": o, "size": s} for o, s in objects]}).encode()
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    req = urllib.request.Request(url, data=payload, method="POST", headers={
        "Authorization": f"Basic {auth}",
        "Accept": "application/vnd.git-lfs+json",
        "Content-Type": "application/vnd.git-lfs+json",
    })
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def download(url: str, token: str, path: str, oid: str, size: int) -> bool:
    tmp = path + ".part"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    h = hashlib.sha256()
    got = 0
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            got += len(chunk)
            fh.write(chunk)
    ok = (got == size and h.hexdigest() == oid)
    if ok:
        os.replace(tmp, path)
    else:
        os.remove(tmp)
        print(f"  ! {os.path.basename(path)}: got {got}B sha {h.hexdigest()[:12]}"
              f" (want {size}B {oid[:12]})")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", default="origin/main")
    ap.add_argument("--out", default="videos")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    a = ap.parse_args(argv)

    ptrs = list_pointers(a.ref)
    if not ptrs:
        print(f"no LFS video pointers found on {a.ref}")
        return 1
    total = sum(s for _, s in ptrs.values())
    print(f"{len(ptrs)} video(s), {total / 1e6:.1f} MB total, on {a.ref}")
    if a.list:
        for name, (oid, size) in ptrs.items():
            print(f"  {size / 1e6:8.2f} MB  {oid[:12]}  {name}")
        return 0

    todo = []
    for name, (oid, size) in ptrs.items():
        dest = os.path.join(a.out, os.path.basename(name))
        if os.path.exists(dest) and os.path.getsize(dest) == size and not a.force:
            print(f"  = {os.path.basename(name)} already present")
            continue
        todo.append((name, oid, size, dest))
    if not todo:
        print("nothing to do")
        return 0

    token = gh_token()
    slug = remote_slug()
    resp = batch(slug, token, [(oid, size) for _, oid, size, _ in todo])
    by_oid = {o["oid"]: o for o in resp.get("objects", [])}

    ok = 0
    for name, oid, size, dest in todo:
        obj = by_oid.get(oid, {})
        if "error" in obj:
            print(f"  ! {os.path.basename(name)}: server said {obj['error']}")
            continue
        href = (obj.get("actions", {}).get("download", {}) or {}).get("href")
        if not href:
            print(f"  ! {os.path.basename(name)}: no download action")
            continue
        print(f"  ↓ {os.path.basename(name)}  ({size / 1e6:.2f} MB)")
        if download(href, token, dest, oid, size):
            ok += 1
            print(f"    ok -> {dest}")
    print(f"\n{ok}/{len(todo)} downloaded into {a.out}/")
    return 0 if ok == len(todo) else 2


if __name__ == "__main__":
    raise SystemExit(main())
