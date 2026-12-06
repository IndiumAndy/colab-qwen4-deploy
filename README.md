# colab-qwen4-deploy

An Agent Skill and helper toolkit for deploying **`Qwen/Qwen4-35B-A3B-FP8`** on **Google Colab GPUs** (RTX PRO 6000 Blackwell `G4` 96GB / `H100` / `A100`) via `google-colab-cli`, exposing a public OpenAI-compatible API over **Cloudflare Quick Tunnel**, syncing the endpoint automatically to **CC Switch (Pi)** and **`~/.pi/agent/models.json`**, and keeping the runtime alive against idle timeout and macOS sleep.

一个开箱即用的 Agent Skill 与脚本套件，用于通过 `google-colab-cli` 在 Google Colab 高显存 GPU（首选 `G4` RTX PRO 6000 96GB，支持回退 `H100` / `A100`）上一键部署 **`Qwen/Qwen4-35B-A3B-FP8`**，暴露公网 OpenAI 兼容接口，自动同步 Base URL 与 512K/`xhigh` 配置到 **CC Switch（Pi）** 及 `models.json`，并提供防空闲保活与零残留计费释放。

---

## Highlights / 核心特性

- **Zero-Detour G4 Blackwell (SM120) vLLM Stack**
  - Automatically installs `cuda-compat-13-2` and exports `LD_LIBRARY_PATH` to resolve `cudaErrorUnsupportedPtxVersion` between Colab Driver 580 (CUDA 13.0) and `vLLM` nightly (CUDA 13.2).
  - Configures `--kv-cache-dtype fp8` + `--attention-config.indexer_kv_dtype fp8` for SM120 (`nvfp4` QSA kernels are not supported on `DeviceCapability(12, 0)`), enabling **512K (`524288`) context** (~3.17M KV cache tokens, ~6x concurrency on 96GB G4).
  - Enables native **MTP 3-token speculative decoding** (~200–230+ tokens/s single-stream decode on G4), Qwen4 reasoning & tool-calling parsers, and automatic CPU offload for the 20B Engram N-gram table.
- **Browser-to-CLI Runtime Adoption (`scripts/colab_attach.py`)**
  - Works around upstream `POST /tun/m/assign` HTTP 503 issues (`googlecolab/google-colab-cli` `#273`, `#282`, `#292`): connect a GPU once in the Colab Web UI, then run `colab_attach.py` to hand it directly to `colab ssh` / `colab exec`.
- **Automatic CC Switch + Pi Config Sync (`scripts/sync_pi_qwen4.py`)**
  - Atomically updates both `~/.cc-switch/cc-switch.db` (`app_type='pi'`) and `~/.pi/agent/models.json` with the latest `trycloudflare.com/v1` Base URL.
  - Injects Qwen4's native `thinkingLevelMap` (`off:"none"`, `low`, `high`, `xhigh`) so **`xhigh` thinking** and clean thinking-off work immediately in `pi`.
  - Gracefully skips CC Switch if not installed.
- **Anti-Idle + Anti-Sleep Keepalive (`scripts/colab_keepalive.py`)**
  - Runs a 60-second foreground Jupyter kernel heartbeat (monitoring vLLM `/v1/models` and VRAM, auto-restarting `cloudflared` on drop) wrapped with macOS `caffeinate -i`.
- **Clean Zero-Billing Teardown**
  - Includes a single-command teardown checklist that stops local keepalive, releases the Colab VM, and confirms `Usage rate: 0.00/hr` and `Active assignments: 0`.

---

## Repository Layout

```text
colab-qwen4-deploy/
├── SKILL.md                     # Agent Skill SOP (Claude Code, Codex, Antigravity, Pi, etc.)
├── scripts/
│   ├── colab_attach.py          # Adopt a browser-allocated Colab runtime into colab-cli
│   ├── colab_keepalive.py       # Remote foreground Jupyter kernel watchdog (60s heartbeat)
│   └── sync_pi_qwen4.py         # Sync Base URL, 512K context & xhigh map to CC Switch + Pi
├── README.md
└── LICENSE                      # MIT
```

---

## Installation / 安装方式

Clone or symlink this repository into your agent's skills directory:

```bash
git clone https://github.com/IndiumAndy/colab-qwen4-deploy.git ~/.agents/skills/colab-qwen4-deploy
```

Or link it into specific tools as needed:
- **Claude Code**: `~/.claude/skills/colab-qwen4-deploy`
- **Codex**: `~/.codex/skills/colab-qwen4-deploy`
- **Antigravity / Gemini**: `~/.gemini/config/skills/colab-qwen4-deploy`
- **Pi**: `~/.pi/agent/skills/colab-qwen4-deploy`

---

## Prerequisites / 前置准备

1. **Google Colab Pro / Pro+ / Ultra account** (for `G4` / `H100` / `A100` access).
2. **Install `google-colab-cli`**:
   ```bash
   uv tool install google-colab-cli
   # or: pip install google-colab-cli
   ```
3. **Authenticate once** with the Google account holding your Colab subscription:
   - **Interactive OAuth2 (default)**:
     ```bash
     colab usage   # opens OAuth URL on first run; paste back the authorization code
     ```
   - **Google Cloud ADC (recommended for headless/agent automation)**:
     ```bash
     gcloud auth application-default login \
       --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
     colab --auth adc whoami
     colab --auth adc usage
     ```
   > **Tip:** If your Colab Pro+/Ultra subscription is brand new, open `https://colab.research.google.com/` once in a browser and accept the Terms of Service before running CLI GPU allocations.

---

## Quick Usage / 使用示例

Once installed as a skill, prompt your coding agent directly:
- *"Use `colab-qwen4-deploy` to deploy Qwen4-35B-A3B-FP8 on a Colab G4 GPU, verify with curl, sync the Base URL to Pi/CC Switch, and start keepalive."*
- *"I connected a G4 runtime in the Colab web UI — use `colab-qwen4-deploy` to attach to it and deploy Qwen4."*
- *"Stop my Colab Qwen4 session and confirm billing rate is 0.00/hr."*

### Standalone Helper Scripts

```bash
# 1. Adopt an already-connected browser G4 runtime into colab-cli
python3 scripts/colab_attach.py --session qwen4 --accelerator G4
# (Add --auth adc if authenticated via gcloud ADC)

# 2. Sync a new Cloudflare tunnel URL + 512K + xhigh config to CC Switch (Pi) & ~/.pi/agent/models.json
python3 scripts/sync_pi_qwen4.py \
  --base-url "https://<subdomain>.trycloudflare.com/v1" \
  --provider-id qwen4-colab \
  --context-window 524288 \
  --max-tokens 32768
```

---

## License

[MIT](./LICENSE)
