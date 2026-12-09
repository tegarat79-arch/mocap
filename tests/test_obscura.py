"""Regression tests for Scavenger's Obscura browser integration."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from zimzilla import browser


class _Process:
    def __init__(self, code=None, stderr=""):
        self.code = code
        self.stderr = io.StringIO(stderr)
        self.terminated = False

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated = True
        self.code = 0

    def kill(self):
        self.code = -9

    def wait(self, timeout=None):
        return self.code


def _executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_obscura_binary_prefers_explicit_path(monkeypatch, tmp_path: Path) -> None:
    binary = _executable(tmp_path / "obscura")
    monkeypatch.setenv("SCAVENGER_OBSCURA", str(binary))
    monkeypatch.setenv("ZIMZILLA_HOME", str(tmp_path / "elsewhere"))
    assert browser.obscura_binary() == str(binary)
    assert browser.browser_engine() == "Obscura (CDP, stealth)"


def test_obscura_command_is_loopback_stealth_and_bounded(
        monkeypatch, tmp_path: Path) -> None:
    for name in ("SCAVENGER_OBSCURA_STEALTH", "SCAVENGER_BROWSER_PROXY",
                 "SCAVENGER_BROWSER_USER_AGENT",
                 "SCAVENGER_OBSCURA_ALLOW_PRIVATE"):
        monkeypatch.delenv(name, raising=False)
    ready = tmp_path / "ready.json"
    cmd = browser._obscura_command("/opt/obscura", ready)
    assert cmd[0] == "/opt/obscura"
    assert "--stealth" in cmd
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "0"
    assert cmd[cmd.index("--workers") + 1] == "1"
    assert cmd[cmd.index("--max-connections") + 1] == "1"
    assert cmd[cmd.index("--ready-file") + 1] == str(ready)
    assert "--allow-private-network" not in cmd
    assert "--user-agent" not in cmd


def test_private_network_proxy_and_user_agent_are_explicit_opt_ins(
        monkeypatch, tmp_path: Path) -> None:
    proxy = "socks5://operator:secret@127.0.0.1:9050"
    monkeypatch.setenv("SCAVENGER_OBSCURA_ALLOW_PRIVATE", "1")
    monkeypatch.setenv("SCAVENGER_BROWSER_PROXY", proxy)
    monkeypatch.setenv("SCAVENGER_BROWSER_USER_AGENT", "Assessment Browser/1")
    cmd = browser._obscura_command("obscura", tmp_path / "ready.json")
    env = browser._obscura_environment()
    assert "--allow-private-network" in cmd
    assert cmd[cmd.index("--user-agent") + 1] == "Assessment Browser/1"
    assert proxy not in cmd
    assert env["OBSCURA_PROXY"] == proxy


def test_ready_file_accepts_only_loopback(tmp_path: Path) -> None:
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({
        "pid": 12, "host": "127.0.0.1", "port": 43123,
        "websocket_path": "/devtools/browser",
    }), encoding="utf-8")
    assert browser._wait_obscura_ready(_Process(), ready, timeout=0.2) == \
        "ws://127.0.0.1:43123/devtools/browser"

    ready.write_text(json.dumps({
        "pid": 12, "host": "0.0.0.0", "port": 43123,
        "websocket_path": "/devtools/browser",
    }), encoding="utf-8")
    with pytest.raises(browser.BrowserError, match="unexpected CDP address"):
        browser._wait_obscura_ready(_Process(), ready, timeout=0.2)


def test_browser_session_connects_to_obscura_over_cdp(
        monkeypatch, tmp_path: Path) -> None:
    binary = _executable(tmp_path / "obscura")
    fake_process = _Process()
    fake_browser = SimpleNamespace(close=mock.Mock(), contexts=[])
    connect = mock.Mock(return_value=fake_browser)
    playwright = SimpleNamespace(chromium=SimpleNamespace(connect_over_cdp=connect))
    monkeypatch.setenv("SCAVENGER_OBSCURA", str(binary))

    with mock.patch.object(browser.subprocess, "Popen", return_value=fake_process), \
         mock.patch.object(browser, "_wait_obscura_ready",
                           return_value="ws://127.0.0.1:43123/devtools/browser"):
        with browser._browser_session(playwright) as (opened, engine):
            assert opened is fake_browser
            assert engine == "Obscura"

    connect.assert_called_once_with(
        "ws://127.0.0.1:43123/devtools/browser",
        timeout=int(browser.OBSCURA_START_TIMEOUT * 1000),
    )
    fake_browser.close.assert_called_once()
    assert fake_process.terminated


def test_explicit_obscura_mode_fails_closed_when_missing(monkeypatch) -> None:
    monkeypatch.setenv("SCAVENGER_BROWSER", "obscura")
    monkeypatch.delenv("SCAVENGER_OBSCURA", raising=False)
    with mock.patch.object(browser, "obscura_binary", return_value=None):
        with pytest.raises(browser.BrowserError, match="not installed"):
            with browser._browser_session(SimpleNamespace()):
                pass


def test_capture_report_names_its_browser() -> None:
    cap = browser.Capture(url="https://example.com", title="Example", engine="Obscura")
    assert "BROWSER: Obscura" in cap.report()


def test_installer_selects_the_release_asset_matrix(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent.parent / "packaging" / "install-obscura"
    env = dict(os.environ)
    env.update(SCAVENGER_OBSCURA_OS="linux", SCAVENGER_OBSCURA_ARCH="x86_64")
    proc = subprocess.run([str(script), "--print-asset"], env=env,
                          capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "obscura-x86_64-linux-stealth.tar.gz"

    env.update(SCAVENGER_OBSCURA_OS="macos", SCAVENGER_OBSCURA_ARCH="aarch64")
    proc = subprocess.run([str(script), "--print-asset"], env=env,
                          capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "obscura-aarch64-macos-stealth.tar.gz"


def _offline_installer_fixture(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Build a tiny release and a curl shim so installer tests need no network."""
    asset = "obscura-x86_64-linux-stealth.tar.gz"
    release = tmp_path / "release"
    payload = tmp_path / "payload"
    fake_bin = tmp_path / "fake-bin"
    destination = tmp_path / "installed"
    for directory in (release, payload, fake_bin):
        directory.mkdir()
    for name in ("obscura", "obscura-worker"):
        executable = payload / name
        executable.write_text(
            "#!/bin/sh\nprintf 'obscura test build\\n'\n", encoding="utf-8")
        executable.chmod(0o755)
    archive = release / asset
    subprocess.run(
        ["tar", "-czf", str(archive), "-C", str(payload),
         "obscura", "obscura-worker"], check=True)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (release / "SHA256SUMS").write_text(
        f"{digest}  {asset}\n", encoding="utf-8")

    curl = fake_bin / "curl"
    curl.write_text("""#!/bin/sh
out=
url=
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--output" ]; then
    shift
    out=$1
  fi
  url=$1
  shift
done
case "$url" in
  */SHA256SUMS) cp "$OBSCURA_TEST_RELEASE/SHA256SUMS" "$out" ;;
  *) cp "$OBSCURA_TEST_RELEASE/obscura-x86_64-linux-stealth.tar.gz" "$out" ;;
esac
""", encoding="utf-8")
    curl.chmod(0o755)

    env = dict(os.environ)
    env.update(
        PATH=f"{fake_bin}:{os.environ.get('PATH', '')}",
        OBSCURA_TEST_RELEASE=str(release),
        SCAVENGER_OBSCURA_OS="linux",
        SCAVENGER_OBSCURA_ARCH="x86_64",
        SCAVENGER_OBSCURA_INSTALL_DIR=str(destination),
    )
    return destination, env


def test_installer_verifies_and_installs_both_binaries(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent.parent / "packaging" / "install-obscura"
    destination, env = _offline_installer_fixture(tmp_path)
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (destination / "obscura").stat().st_mode & 0o111
    assert (destination / "obscura-worker").stat().st_mode & 0o111
    assert (destination / ".scavenger-obscura-version").read_text() == "v0.2.8"


def test_installer_rejects_a_checksum_mismatch(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent.parent / "packaging" / "install-obscura"
    destination, env = _offline_installer_fixture(tmp_path)
    release = Path(env["OBSCURA_TEST_RELEASE"])
    (release / "SHA256SUMS").write_text(
        f"{'0' * 64}  obscura-x86_64-linux-stealth.tar.gz\n",
        encoding="utf-8")
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "SHA-256 mismatch" in proc.stderr
    assert not (destination / "obscura").exists()


def test_installer_rejects_unexpected_archive_members(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent.parent / "packaging" / "install-obscura"
    destination, env = _offline_installer_fixture(tmp_path)
    release = Path(env["OBSCURA_TEST_RELEASE"])
    payload = tmp_path / "payload"
    (payload / "surprise").write_text("not part of the release", encoding="utf-8")
    archive = release / "obscura-x86_64-linux-stealth.tar.gz"
    subprocess.run(
        ["tar", "-czf", str(archive), "-C", str(payload),
         "obscura", "obscura-worker", "surprise"], check=True)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (release / "SHA256SUMS").write_text(
        f"{digest}  {archive.name}\n", encoding="utf-8")
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "unexpected archive member" in proc.stderr
    assert not (destination / "obscura").exists()
