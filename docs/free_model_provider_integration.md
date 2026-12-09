# Free-Model Provider Integration Candidates for Scavenger

## Overview
Scavenger integrates free-model proxies that provide anonymous public access without authentication or API keys. These proxies translate OpenAI/Anthropic-compatible formats to upstream free-model lanes (OpenCode Zen, Kilo AI, etc.) while injecting required client fingerprints.

## Primary Candidates (Selected)

### 1. 12errh/zen-proxy (Bun-based)
- **Repository**: https://github.com/12errh/zen-proxy
- **Type**: Zero-dependency proxy (Bun preferred, Node.js v18+ supported)
- **Access**: Anonymous public access via `Bearer public` (no account/key required)
- **Compatibility**: OpenAI API (/v1/chat/completions, /v1/responses, /v1/models) and Anthropic Messages API (/v1/messages)
- **Key Features**:
  - Mimics OpenCode CLI traffic patterns and identity
  - Smart model fallback (retries with next available free model on 429/5xx errors)
  - Model aliases (e.g., gpt-4o alias routes to free models)
  - Dashboard at port 8787
  - Supports 11 free models (December 2026 update): Big Pickle, DeepSeek V4.1 Flash Free, Nemotron 3.5 Super VL Free, etc.
- **Integration for Scavenger**: Primary candidate for provider list
- **Status**: Selected (optimal candidate)

### 2. bigdata2211it-web/opencode-free-proxy (Node-based)
- **Repository**: https://github.com/bigdata2211it-web/opencode-free-proxy
- **Type**: Node server on port 6446
- **Access**: Auto-generated API keys in `api-keys.json` (placeholder keys work for local use)
- **Compatibility**: OpenAI/Anthropic formats
- **Key Features**:
  - Supports Cursor/Cline/Claude Code/aider
  - Models: deepseek-v4-flash-free, big-pickle, minimax-m2.5-free, nemotron-3-super-free, qwen3.6-plus-free
  - Fingerprint injection (User-Agent, x-opencode-session, streaming, tool declarations)
  - Responses-API models (muse-spark-*) on /v1/responses
  - Chat models on /v1/chat/completions
- **Integration for Scavenger**: Secondary candidate for provider list
- **Status**: Selected (optimal candidate)

### 3. jcleng/opencode-free-provider (Bun fingerprint injection)
- **Repository**: https://github.com/jcleng/opencode-free-provider
- **Type**: Local OpenAI-compatible proxy (Bun preferred, pure JS session generation)
- **Access**: Anonymous public access (`Authorization: Bearer public`)
- **Compatibility**: OpenAI-compatible (any OpenAI client works)
- **Key Features**:
  - Injects required client fingerprint (User-Agent opencode/1.18+, x-opencode-session, streaming, tool declarations)
  - Supports big-pickle and other free models
  - Port 8791 (default)
  - Sticky or per-request session mode
  - Debug endpoint at http://127.0.0.1:8791/v1/_session
- **Integration for Scavenger**: Tertiary candidate for provider list
- **Status**: Selected (optimal candidate)

## Similar Projects (OpenKilo-like, No Authentication)

### 4. codecraft-57/opencode-free-proxy (Python-based)
- **Repository**: https://github.com/codecraft-57/opencode-free-proxy
- **Type**: Single-file Python gateway (stdlib-only, Python 3.9+)
- **Access**: Keyless Kilo lane (optional) + anonymous OpenCode free-model lane
- **Compatibility**: OpenAI, Anthropic, Gemini v1beta
- **Key Features**:
  - No signup, no dependencies beyond Python
  - Fingerprint shim (User-Agent, session headers, decoy tool declarations)
  - Kilo lane fallback (`--kilo-fallback`)
  - Excludes specific models (`--exclude-model`)
  - Port 18901 (default, loopback)
- **Integration for Scavenger**: Alternative candidate (Python-based, no Bun/Node requirement)
- **Status**: Evaluated (similar to primary candidates)

### 5. anupamme/zen-proxy (Fork of 12errh/zen-proxy)
- **Repository**: https://github.com/anupamme/zen-proxy
- **Type**: Fork of 12errh/zen-proxy
- **Access**: Anonymous public access (no accounts/keys)
- **Compatibility**: OpenAI-compatible
- **Key Features**:
  - Same functionality as 12errh/zen-proxy
  - Unlocks opencode's anonymous free tier for any agent
  - Models: mimo-v2.5-free, big-pickle, nemotron, etc.
- **Integration for Scavenger**: Duplicate/fork (12errh/zen-proxy is primary source)
- **Status**: Not selected (duplicate)

### 6. dinhkarate/opencode-zen-free-proxy (Node-based)
- **Repository**: https://github.com/dinhkarate/opencode-zen-free-proxy
- **Type**: Node server (tested end-to-end)
- **Access**: API key from api-keys.json (placeholder works)
- **Compatibility**: OpenAI, Anthropic, OpenAI Responses
- **Key Features**:
  - Reverse-engineered client checks (User-Agent, session IDs, streaming, tools)
  - Tested with Claude Code (2026-09-19)
  - Base URL: http://YOUR_HOST:6446/v1
- **Integration for Scavenger**: Alternative candidate (similar to bigdata2211it-web/opencode-free-proxy)
- **Status**: Evaluated (similar to primary candidates)

## Excluded Candidates (Unstable/Account-Dependent)

### 7. xtekky/gpt4free
- **Status**: Excluded
- **Reason**: Highly unstable, blocked by providers/anti-virus, reverse-engineered providers often fail

### 8. Parithosh-Varma/zcode-opencode-bridge
- **Status**: Excluded
- **Reason**: Requires ZCode account/plan (no account/no API key requirement preferred)

### 9. Parithosh-Varma/zen-proxy
- **Status**: Excluded
- **Reason**: Duplicate/fork of 12errh/zen-proxy (12errh/zen-proxy is primary source)

## Integration Strategy for Scavenger

1. **Primary Provider List** (in `zimzilla/openkilo.py` or provider configuration):
   - 12errh/zen-proxy (Bun-based, dashboard 8787, 11 free models)
   - bigdata2211it-web/opencode-free-proxy (Node 6446, api-keys.json)
   - jcleng/opencode-free-provider (Bun fingerprint, port 8791)

2. **Fallback Strategy**:
   - Use 12errh/zen-proxy as primary (smart fallback, model aliases)
   - Use bigdata2211it-web/opencode-free-proxy as secondary (Node-based, multiple models)
   - Use jcleng/opencode-free-provider as tertiary (Bun fingerprint, per-request session)

3. **Configuration**:
   - Anonymous public access (`Bearer public`) for all candidates
   - No API key requirement (placeholder keys work for local use)
   - Model mapping: Nemotron 3.5 Super VL Free, Big Pickle, DeepSeek V4.1 Flash Free, etc.

4. **Validation**:
   - Test each proxy with Scavenger's `/bug-hunt` command
   - Verify model list accessibility (`--list-models`)
   - Confirm anonymous access works without authentication
   - Validate health checks after integration

## Implementation Notes
- Scavenger's default model remains `nvidia/nemotron-3.5-super-vl:free` (OpenKilo)
- Free-model proxies provide additional options for uncensored/blackhat/standard modes
- Integration must maintain compatibility with ZimZilla harness (OpenKilo/Nemotron base)
- External backends (DeepSeek, etc.) remain excluded (documented in harness comparison)

## Last Updated
2026-12-09 (Current session date)
Branch: arena/e43001d5-mocap
Commit: 6086987 (merged into main)
