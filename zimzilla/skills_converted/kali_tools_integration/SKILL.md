# Skill Set: Kali Linux Tools Integration
Source: https://www.kali.org/tools/
Category: skill
Title: Kali Linux Tools Execution & Orchestration

## Description
Integration of 269+ Kali Linux tools into Scavenger's Autonomous CampaignKind.
- Coverage Matrix: Mapping tools to ATT&CK/NIST CSF 2.0
- Approval Gate: Risk-based execution control (Warden EDR Kill Switch)
- Execution: SSH/Docker connection via x-glacier/kali-pentest integration
- Modes: Uncensored, Blackhat, Standard, Zim, Danger (preserved)
- Harness: Internal ZimZilla (OpenKilo/Nemotron)
- Provider: 12errh/zen-proxy, bigdata2211it-web/opencode-free-proxy, jcleng/opencode-free-provider
- Protection: Warden EDR (Kill Switch + Tor/VPN Integration)

## Usage
Scavenger `/bug-hunt <target> --mode <mode>` will map Kali tools to the Autonomous CampaignKind.
- Recon: nmap, nuclei, httpx, katana, ffuf, dalfox, sqlmap
- Exploitation: shellcode, ADCS abuse, SQLi (via Claude-Red integration)
- Post-Exploitation: C2 frameworks (via Awesome-Command-Control reference)
- Defense: EDR testing (via CrimsonEDR/Maldev-for-Dummies)

## Safety
- Warden EDR Kill Switch triggers on unauthorized tool execution or IP leakage (Tor/VPN check).
- Approval Gate for high-risk tools (Kali-Pentest coverage matrix).
