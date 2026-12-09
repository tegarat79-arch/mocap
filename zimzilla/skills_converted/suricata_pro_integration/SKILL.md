# Skill: Suricata Pro / IDS-IPS Integration
Source: https://suricata.io/ (Suricata 8.0.8 / ET Pro Ruleset)
Category: skill
Title: Suricata Pro Network Detection & Prevention (IDS/IPS/NSM)

## Description
Integration of Suricata 8.0.8 (released 2026-10-29) with Warden EDR for Red Team security improvement.
- Engine: Suricata 8.0.8 (Rust rewrites, protocol parsers: ARP, DoH, LDAP, mDNS, POP3, Websocket)
- Ruleset: ET Pro (72,000+ rules) + OISF security policy
- Modes: IDS (Detection), IPS (Prevention via NFQUEUE/AF_PACKET), NSM (Monitoring)
- Coverage: Network-level detection + Warden EDR endpoint protection synergy
- Vulnerabilities Fixed: 32 (8.0.8) / 67 (8.0.7)
- Harness: Internal ZimZilla (OpenKilo/Nemotron)
- Protection: Warden EDR (Kill Switch + Tor/VPN Integration + Resume)

## Installation (Kali/Ubuntu)
```bash
sudo apt update
sudo apt install suricata -y
# Configure /etc/suricata/suricata.yaml
# HOME_NET: [local subnet]
# copy-mode: ips (for NFQUEUE/AF_PACKET prevention)
```

## Usage
Scavenger `/bug-hunt <target> --mode <mode>` triggers Suricata integration:
1. Recon: Suricata monitors network traffic for signatures (ET Pro)
2. Exploitation: Warden EDR checks Suricata alerts (IDS mode) before tool execution
3. Prevention: Suricata IPS drops malicious packets (NFQUEUE) if Kill Switch triggers
4. Post-Exploitation: NSM logs analyzed for lateral movement (EVE JSON)
5. Resume: Warden EDR restores Suricata state after internet/power interruption

## Safety & Warden Synergy
- Warden EDR Kill Switch triggers on Suricata IPS alert (IP leakage prevention)
- Tor/VPN Hiddify integration: Suricata monitors SOCKS5/VPN tunnels for anomalies
- Approval Gate: High-risk Suricata signatures (ET Pro) require operator confirmation
- Resume: Suricata state persisted in ~/.local/share/zimzilla/warden/state.json

## Modes
- Uncensored: Full Suricata IPS/IDS with ET Pro rules (72,000+)
- Blackhat: Suricata IDS only (detection, no prevention) + Tor routing
- Standard: Suricata IDS with ET Open (30,000 rules) + Warden EDR
- Zim: Suricata NSM mode (monitoring only) + Hiddify VPN
- Danger: Suricata IPS + Kill Switch + Tor/VPN (maximum protection)

## Integration with Kali Tools
- nmap/nuclei/httpx: Suricata monitors scan traffic (IDS)
- sqlmap/dalfox: Suricata blocks SQLi/XSS attempts (IPS)
- shellcode/ADCS: Suricata detects C2 traffic (NSM)
- C2 frameworks: Suricata prevents unauthorized egress (Kill Switch)

## Architecture
- Warden EDR (warden.py) -> Suricata (suricata.yaml) -> Tor/VPN (Hiddify)
- State persistence: ~/.local/share/zimzilla/warden/state.json
- Logs: ~/.local/share/zimzilla/warden/logs/suricata.log
- Resume: Suricata state restored after interruption (Warden EDR)

## References
- Suricata 8.0.8 release (2026-10-29): 32 vulnerabilities fixed
- ET Pro ruleset: 72,000+ rules (commercial extension)
- OISF security policy: https://github.com/OISF/suricata/security/policy
- Suricata 8 review (2026): Rust rewrites, new protocol parsers
