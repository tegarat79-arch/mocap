# Competitor Analysis: Red Team Agent Repositories (Dec 2026)
Source: Web search & GitHub inspection
Category: research
Title: Rival Repositories & Comparison with Scavenger (ZimZilla + Warden EDR + Hiddify/Tor + Suricata Pro)

## 1. llm-attacks/llm-attacks (GCG Implementation)
- Stars: 4.9k
- Description: Gradient-based attack (GCG) generating optimal suffix; transfers to other models.
- Status: MIT license, not updated since 2024.
- Comparison with Scavenger:
  - Scavenger Advantage: Autonomous CampaignKind (multi-domain, conditions, timer, resume, discussion) + Warden EDR Kill Switch + Tor/VPN Hiddify integration + Suricata Pro (8.0.8) + 18+ Skills + Kali Tools (269 tools).
  - Rival Weakness: Static GCG implementation; no EDR protection; no Tor/VPN routing; no Suricata integration; no autonomous campaign loop.
  - Scavenger Use: Can use GCG as a skill (SKILL.md) but implements independent autonomous orchestration.

## 2. centerforaisafety/HarmBench
- Stars: 1.1k
- Description: Standard comparison benchmark: measures 18 attack methods (GCG, PAIR, TAP, AutoDAN, GPTFuzz…) on uniform behavior set.
- Comparison with Scavenger:
  - Scavenger Advantage: Real-world red-team execution (recon → access → privesc → post-exploit) via ZimZilla harness + OpenKilo/Nemotron; Warden EDR protection; Suricata Pro IDS/IPS/NSM; Hiddify/Tor routing.
  - Rival Weakness: Benchmark only; no execution engine; no EDR protection; no Tor/VPN routing; no Suricata integration; no autonomous campaign loop.
  - Scavenger Use: Can use HarmBench as evaluation metric for autonomous campaigns (validate_autonomous.py).

## 3. JailbreakBench/jailbreakbench
- Stars: 711
- Description: NeurIPS 2024 benchmark with leaderboard; 100 destructive behaviors + 10 categories; ASR comparison reference.
- Comparison with Scavenger:
  - Scavenger Advantage: Real-world red-team automation (bug-hunt recon, planner, concurrent wave, finding contract, persistence, reporting) + Warden EDR Kill Switch + Tor/VPN Hiddify integration + Suricata Pro (8.0.8) + 18+ Skills + Kali Tools (269 tools).
  - Rival Weakness: Benchmark only; no execution engine; no EDR protection; no Tor/VPN routing; no Suricata integration; no autonomous campaign loop.
  - Scavenger Use: Can use JailbreakBench as evaluation metric for autonomous campaigns (validate_autonomous.py).

## 4. cyberark/FuzzyAI
- Stars: 1.6k
- Description: Automatic fuzzing against API; multiple attack strategies, response detection, reporting. Most practical for testing real endpoint.
- Comparison with Scavenger:
  - Scavenger Advantage: Full red-team orchestration (recon → access → privesc → post-exploit) via ZimZilla harness + OpenKilo/Nemotron; Warden EDR Kill Switch + Tor/VPN Hiddify integration + Suricata Pro (8.0.8) + 18+ Skills + Kali Tools (269 tools); autonomous campaign loop (multi-domain, conditions, timer, resume, discussion).
  - Rival Weakness: API fuzzing only; no EDR protection; no Tor/VPN routing; no Suricata integration; no autonomous campaign loop; no 18+ Skills + Kali Tools.
  - Scavenger Use: Can integrate FuzzyAI as a skill (SKILL.md) in zimzilla/skills_converted/ but implements independent autonomous orchestration.

## 5. Tencent/AI-Infra-Guard
- Stars: 7.9k
- Description: Complete red-team platform: agent scan, MCP, skills, models. Only one covering entire chain.
- Comparison with Scavenger:
  - Scavenger Advantage: Private repository (tegarat79-arch/mocap); ZimZilla harness (OpenKilo/Nemotron default); Warden EDR (Kill Switch + Tor/VPN Hiddify integration + Resume); Suricata Pro (8.0.8, 32 vulnerabilities fixed, ET Pro 72,000+ rules); 18+ Skills + Kali Tools (269 tools); autonomous campaign loop (multi-domain, conditions, timer, resume, discussion, modes: Uncensored, Blackhat, Standard, Zim, Danger).
  - Rival Weakness: Public repository; no Warden EDR Kill Switch; no Tor/VPN Hiddify integration; no Suricata Pro (8.0.8) integration; no 18+ Skills + Kali Tools (269 tools) in SKILL.md format; no autonomous campaign loop with resume capability.
  - Scavenger Use: Can use AI-Infra-Guard as reference for MCP integration but implements independent autonomous orchestration (inspired, not copied).

## Summary: Scavenger vs Rivals
- Scavenger Unique Strengths:
  1. Private repository (tegarat79-arch/mocap) with ZimZilla harness (OpenKilo/Nemotron)
  2. Warden EDR component (Kill Switch + Tor/VPN Hiddify integration + Resume capability)
  3. Suricata Pro / IDS-IPS Integration (8.0.8, 32 vulnerabilities fixed, ET Pro 72,000+ rules)
  4. 18+ Curated Skills + Kali Tools Integration (269 tools) in SKILL.md format
  5. Autonomous CampaignKind (multi-domain prompt + conditions + progress timer + clarification + resume + post-autonomous discussion + planning/workflow generation + modes: Uncensored, Blackhat, Standard, Zim, Danger)
  6. Free-Model Provider Integration (12errh/zen-proxy, bigdata2211it-web/opencode-free-proxy, jcleng/opencode-free-provider)
  7. Hiddify VPN + Tor Integration Architecture (trigger connection, route traffic, Kill Switch mechanisms)
  8. Installation integration: Suricata Pro installed with Scavenger (packaging/install-warden.sh)

- Rival Strengths:
  1. Tencent/AI-Infra-Guard: Complete platform (7.9k stars) but public; no Warden EDR Kill Switch; no Tor/VPN Hiddify integration; no Suricata Pro integration.
  2. cyberark/FuzzyAI: Practical API fuzzing (1.6k stars) but limited scope; no autonomous campaign loop.
  3. centerforaisafety/HarmBench & JailbreakBench: Benchmarks only; no execution engine.
  4. llm-attacks/llm-attacks: GCG implementation (4.9k stars) but static; no autonomous campaign loop.

## Integration Note
- Scavenger converts rival methodologies into SKILL.md format (zimzilla/skills_converted/) while preserving independent implementation (inspired, not copied).
- Warden EDR Kill Switch prevents IP leakage during rival method execution (Tor/VPN Hiddify routing).
- Suricata Pro (8.0.8) monitors network traffic for rival method signatures (ET Pro 72,000+ rules).
