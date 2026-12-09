# Upstream provenance

Scavenger is a private project that imports and adapts:

- **ZimZilla** — <https://github.com/Mr-Destroyer/ZimZilla>
  - Imported commit: `0f690df9b10168121cc16f5df143755eb5bfac69`
  - The imported upstream did not include a license file at that commit. No new
    license is asserted over its code here; upstream copyright and permissions
    remain with their respective owner(s).
- **OpenKilo** — <https://github.com/AnganSamadder/openkilo>
  - Integration reference commit: `c665a59cdd57bab0187a5093484ae35ed5849912`
  - License: MIT (as declared by the OpenKilo repository).
- **Obscura** — <https://github.com/h4ckf0r0day/obscura>
  - Integration reference commit: `051fed8194e5f20339dac4258c8c14ec66122119`
  - Installed binary release: `v0.2.8` at commit
    `2a79d28c6cca58949a96f54c859be32d075ee3e2` (render + stealth archive).
  - License: Apache-2.0.

OpenKilo is an OpenCode TypeScript plugin and is not copied into the Python
runtime. `zimzilla/openkilo.py` implements a native provider using the same
public Kilo Gateway model registry, OpenRouter-compatible chat route and
`anonymous` free-access convention documented by that project.

Obscura source is not vendored. `packaging/install-obscura` downloads the pinned
release from GitHub and verifies the release SHA-256 manifest. Scavenger starts
it on loopback with an ephemeral CDP port for each browser capture and uses
Playwright only as the Python CDP client.
