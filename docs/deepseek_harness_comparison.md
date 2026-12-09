# DeepSeek Harness vs Other Backends

## DeepSeek Harness (ZimZilla's internal harness)
- **Definition**: ZimZilla, ZIM's harness (see `zimzilla/agent.py:292`)
- **Role**: Manages agent loop, tool permissions, scope guards, credential profiles, state directory, and environment layout
- **Integration**: Built into Scavenger (`/home/user/.local/share/zimzilla`)
- **Features**:
  - Async generator `Agent.run_turn` streaming model replies
  - Tool execution with permission gate
  - Scope guard (allow.yaml / out-of-scope.yaml)
  - Credential profiles (OpenKilo, Logfare, etc.)
  - State directory management (`~/.zimzilla`)
  - Environment layout exposure to model
  - Event streaming (text_delta, tool_call, tool_result, blocked, etc.)
  - Mode switching (read-only, full send, etc.)
  - Provider routing (OpenKilo default, Nemotron 3.5 Super VL)
- **Pros**:
  - Integrated with Scavenger's existing codebase
  - Supports OpenKilo default provider
  - Compatible with Obscura browser integration
  - Handles Warden EDR integration (process monitoring, state persistence)
  - Supports autonomous campaign planning (CampaignKind.autonomous)
  - Modes: uncensored, blackhat, standard (AGENTS.md doctrine)
  - Resume capability after internet/power interruption
  - Post-autonomous discussion phase
- **Cons**:
  - Specific to ZimZilla/Scavenger architecture
  - Not a generic backend harness

## Other Backend Harnesses (External)
- **ARTEX Harness** (https://github.com/BaaRai/ARTEX)
  - Self-hosted autonomous pentest platform harness
  - Planner/worker closed loop, dual graphs, evidence-bound findings
  - Traffic recording, retesting, coverage, budgets, isolated task workers
  - Approval/scope gates, persistent traces, bundled scanner toolchain
  - AGPL-3.0 license (copying would create source-disclosure obligations)
  - **Not recommended for Scavenger** due to license and architectural differences
  - Inspiration only (coverage accounting, goal closure, budget tracking)

- **Generic Backend Harnesses** (e.g., OpenAI, Anthropic, etc.)
  - External API providers
  - Not integrated with Scavenger's internal state/EDR
  - Would require separate credential management
  - Less suitable for autonomous campaign planning with Warden EDR
  - **Not recommended** for Scavenger's specific needs (Warden integration, resume capability, modes)

## Recommendation
**Use ZimZilla's internal harness (DeepSeek Harness equivalent in Scavenger context)**
- Already integrated with Scavenger
- Supports Warden EDR integration
- Handles autonomous campaign planning (CampaignKind.autonomous)
- Supports resume capability after internet/power interruption
- Supports modes: uncensored, blackhat, standard
- Compatible with OpenKilo default provider and Nemotron 3.5 Super VL
- Inspiration from ARTEX (coverage accounting, goal closure, budget tracking) but independent implementation

**Why not external harnesses?**
- ARTEX harness: AGPL-3.0 license, architectural differences, not integrated with Warden EDR
- Generic backend harnesses: No Warden integration, no resume capability, no mode support, no autonomous campaign planning with Scavenger's specific workflow

## Implementation Plan
1. Extend `CampaignKind` in `zimzilla/hunt.py` to support `autonomous` mode
2. Add `Warden` integration in `zimzilla/agent.py` and `zimzilla/hunt.py`
3. Implement resume capability in `warden/warden.py`
4. Add mode support (uncensored, blackhat, standard) in `AGENTS.md` doctrine
5. Test integration with `tests/test_warden.py`
6. Validate autonomous campaign planning with multi-domain prompt + conditions + progress timer
7. Ensure post-autonomous discussion phase works
8. Verify EDR protection (process monitoring, file integrity, network guard)
