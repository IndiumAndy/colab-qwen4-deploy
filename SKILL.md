---
name: colab-qwen4-deploy
description: >-
  Deploy Qwen/Qwen4-35B-A3B-FP8 on a remote Google Colab GPU (G4 RTX PRO 6000 / H100 / A100)
  via google-colab-cli, expose an OpenAI-compatible API through Cloudflare Quick Tunnel,
  sync the Base URL and 512K/xhigh config into CC Switch (Pi) and ~/.pi/agent/models.json,
  run anti-idle/anti-sleep keepalive, and verify zero-billing teardown.
  Use when deploying Qwen4 on Colab, resizing context length, attaching a browser-allocated
  GPU runtime, setting up keepalive, or stopping Colab and verifying zero billing.
---

# Colab Qwen4-35B-A3B-FP8 Deployment SOP

Deploy `Qwen/Qwen4-35B-A3B-FP8` on a Google Colab GPU with vLLM, expose a public OpenAI-compatible endpoint via Cloudflare Quick Tunnel, auto-sync the Base URL into **CC Switch (Pi)** and **`~/.pi/agent/models.json`**, and optionally keep the runtime alive against idle timeout and local sleep.

*(All bundled scripts below live in `scripts/` alongside this `SKILL.md`.)*

---

## 0. Prerequisites & Google Account Login

Before provisioning, confirm which **Google account (email)** holds the user's Colab Pro / Pro+ / Ultra subscription and verify CLI authentication.

1. **Install `google-colab-cli`** (if `colab` is not installed):
   ```bash
   uv tool install google-colab-cli   # or: pip install google-colab-cli
   ```
2. **Authenticate with the user's Colab Google account** (pick one):
   - **Option A — Default OAuth2 (`colab`, simplest for interactive use)**:
     Run `colab usage` (or `colab sessions`). On first run, the CLI prints a Google OAuth URL — ask the user to open it in a browser signed into their Colab Google account, approve access, and paste the authorization code back.
   - **Option B — Google Cloud ADC (`colab --auth adc`, best for headless/agent workflows)**:
     Ask the user to authorize once in a terminal with all four required scopes:
     ```bash
     gcloud auth application-default login \
       --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
     ```
     When using ADC, prepend `--auth adc` to every `colab` command (`COLAB="colab --auth adc"` instead of `COLAB="colab"`).
3. **Verify identity & balance**:
   ```bash
   $COLAB whoami   # confirm the logged-in email matches the user's Colab account
   $COLAB usage    # confirm positive compute-unit balance
   ```
4. **First-time TOS check**: On a newly entitled Pro+/Ultra account, open `https://colab.research.google.com/` once in a browser with that Google account and accept the Colab Terms of Service; otherwise GPU allocation silently fails with a 30s HTTP 503.

---

## 1. Provision or Attach GPU (`qwen4`)

Priority: **`G4` (RTX PRO 6000 96GB) → `H100` → `A100`** (avoid L4 unless the user asks for 24GB/GGUF).
- **Never** use `colab run` (auto-destroys the VM on exit) and **never** run `colab stop` after deployment unless asked.

1. Check existing sessions: `$COLAB sessions`.
2. If no active GPU session exists, allocate one:
   ```bash
   COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_REQUEST_TIMEOUT=120 $COLAB new -s qwen4 --gpu G4
   ```
   *(If G4 returns 503 / no capacity, fall back to `--gpu H100`, then `--gpu A100`.)*
3. **Workaround if CLI returns ~30s HTTP 503 while Colab Web UI works** (`googlecolab/google-colab-cli` #273 / #282 / #292):
   - Have the user open `https://colab.research.google.com/` with the same Google account, select **G4** (or target GPU), and click **Connect**.
   - Once connected in the browser, adopt that live runtime into `colab-cli` without re-allocating:
     ```bash
     python3 scripts/colab_attach.py --session qwen4 --accelerator G4   # add --auth adc if using ADC
     ```
4. Inspect remote hardware:
   ```bash
   $COLAB ssh -s qwen4 -- "nvidia-smi && free -h && df -h /"
   ```

---

## 2. Install vLLM Nightly, CUDA Compat & `cloudflared`

Do **not** mount Google Drive; cache model weights (~62 GB) on Colab local disk (`/`, ~113 GB). Set `UV_NO_CACHE=1` to preserve disk headroom.

```bash
$COLAB ssh -s qwen4 -- bash -s <<'REMOTE_EOF'
set -euo pipefail
export UV_NO_CACHE=1

# 1) Python 3.12 venv + latest vLLM nightly + Qwen4 tokenizer deps
uv venv --python /usr/bin/python3.12 --seed /opt/vllm-venv
uv pip install --python /opt/vllm-venv/bin/python \
  --prerelease=allow \
  --index-strategy unsafe-best-match \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly \
  vllm hf_transfer tiktoken

# 2) CUDA 13.2 forward compatibility (fixes cudaErrorUnsupportedPtxVersion on Colab Driver 580 / CUDA 13.0)
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-compat-13-2

# 3) cloudflared binary
if ! command -v cloudflared >/dev/null 2>&1; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi
REMOTE_EOF
```

---

## 3. Launch vLLM & Cloudflare Quick Tunnel (Detached)

### GPU-Specific Flags
- **G4 (RTX PRO 6000 Blackwell, 96 GB, SM120)**:
  - Use `--kv-cache-dtype fp8` + `--attention-config.indexer_kv_dtype fp8` (`nvfp4` QSA kernel raises `NotImplementedError` on SM120 / `DeviceCapability(12, 0)`).
  - Use `--max-model-len 524288` (512K fits comfortably with ~3.17M KV cache tokens / ~6x concurrency).
- **H100 (80 GB, SM90)**: Try `--kv-cache-dtype nvfp4` first (fall back to `fp8` on error), `--max-model-len 131072`.
- **A100 (80 GB, SM80)**: Use `--kv-cache-dtype fp8` (or omit for default `auto` if unsupported), `--max-model-len 131072`.
- **MTP Speculative Decoding**: Enable `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`; drop only if a kernel error occurs.
- **Engram 20B N-gram table**: Automatically offloaded to host RAM (`cpu_offload=True`, ~20.5 GiB).

### Launch Script (Detached so SSH Returns Immediately)

```bash
$COLAB ssh -s qwen4 -- bash -s <<'REMOTE_EOF'
set -euo pipefail
cat > /tmp/start_qwen4.sh <<'SCRIPT'
#!/usr/bin/env bash
export PATH="/opt/vllm-venv/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME="/usr/local/cuda"
export LD_LIBRARY_PATH="/usr/local/cuda-13.2/compat:${LD_LIBRARY_PATH:-}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1

exec /opt/vllm-venv/bin/vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 524288 \
  --disable-flashinfer-autotune \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
SCRIPT
chmod +x /tmp/start_qwen4.sh
rm -f /tmp/qwen4_server.log
nohup setsid /tmp/start_qwen4.sh > /tmp/qwen4_server.log 2>&1 < /dev/null &

# Start cloudflared once; keep it running across vLLM-only restarts so the public URL stays unchanged
if ! pgrep -f "cloudflared tunnel --url http://localhost:8000" >/dev/null 2>&1; then
  rm -f /tmp/cloudflared.log
  nohup setsid cloudflared tunnel --url http://localhost:8000 > /tmp/cloudflared.log 2>&1 < /dev/null &
fi
for i in $(seq 1 15); do
  URL=$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' /tmp/cloudflared.log | head -n 1 || true)
  [ -n "$URL" ] && echo "TUNNEL_URL=$URL" && break
  sleep 1
done
REMOTE_EOF
```

- Poll remote `http://localhost:8000/v1/models` and `/tmp/qwen4_server.log` until `Application startup complete.` (~3–4 min cold start with download + FlashInfer JIT; ~60s warm restart).
- **Changing vLLM flags without rotating the public URL**: kill only `/opt/vllm-venv/bin/vllm serve`, leave `cloudflared` running, edit `/tmp/start_qwen4.sh`, and relaunch.

---

## 4. Auto-Sync CC Switch (Pi) & `~/.pi/agent/models.json`

Run immediately after obtaining the new `trycloudflare.com` URL (and again if the tunnel URL ever rotates):

```bash
python3 scripts/sync_pi_qwen4.py \
  --base-url "https://<subdomain>.trycloudflare.com/v1" \
  --provider-id qwen4-colab \
  --context-window 524288 \
  --max-tokens 32768
```

What this handles automatically:
- Updates **`~/.cc-switch/cc-switch.db`** (`providers` table, `app_type='pi'`, `id=<provider-id>`) with WAL-safe `busy_timeout=5000` (skipped gracefully if CC Switch is not installed).
- Atomically updates **`~/.pi/agent/models.json`** with the identical provider config so Pi picks up the new URL immediately without being overwritten on the next CC Switch sync.
- Preserves any existing `apiKey`, enforces `maxTokens >= 32768`, and writes Qwen4's native `thinkingLevelMap` (`off:"none"`, `low:"low"`, `high:"high"`, `xhigh:"xhigh"`) + `compat` so **`xhigh` thinking** and clean thinking-off work in Pi.

---

## 5. Local `curl` Verification

Run from the local machine against `https://<subdomain>.trycloudflare.com/v1`:
1. **`GET /v1/models`**: confirm `Qwen/Qwen4-35B-A3B-FP8` and expected `max_model_len`.
2. **Thinking Mode + Decode Speed**: streaming `POST /v1/chat/completions` with `reasoning_effort: "xhigh"` (or `"high"`) and `stream_options: {"include_usage": true}`; compute pure decode speed `(completion_tokens - 1) / (t_end - t_first_token)`.
   - *Note*: vLLM 0.35 outputs reasoning in `message.reasoning` / `delta.reasoning` (with `usage.completion_tokens_details.reasoning_tokens`).
3. **Tool Calling**: minimal `get_weather` function test verifying `finish_reason == "tool_calls"`.
4. **KV Cache Metrics**:
   ```bash
   $COLAB ssh -s qwen4 -- 'grep -iE "GPU KV cache size|Extended KV cache|Maximum concurrency" /tmp/qwen4_server.log'
   ```

---

## 6. Anti-Idle & Anti-Sleep Keepalive (Optional)

Keeps Colab's Jupyter kernel in foreground `BUSY` state (60s heartbeat printing vLLM health + VRAM, auto-restarting `cloudflared` if it exits) while `caffeinate -i` prevents macOS idle sleep:

```bash
python3 - <<'PY'
import os, shlex, subprocess
colab_cmd = shlex.split(os.environ.get("COLAB_CMD", "colab"))  # e.g. "colab --auth adc"
script = os.path.abspath("scripts/colab_keepalive.py")
cmd = ["caffeinate", "-i", *colab_cmd, "exec", "-s", "qwen4", "--timeout", "86400", "-f", script]
env = dict(os.environ, PYTHONUNBUFFERED="1", PATH=os.path.expanduser("~/.local/bin") + ":" + os.environ.get("PATH", ""))
with open("/tmp/local_colab_keepalive.log", "wb") as log_f, open(os.devnull, "rb") as devnull:
    p = subprocess.Popen(cmd, stdin=devnull, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True, close_fds=True)
open("/tmp/local_colab_keepalive.pid", "w").write(f"{p.pid}\n")
print("Keepalive PID:", p.pid)
PY
```

- Live logs: `tail -f /tmp/local_colab_keepalive.log`
- Stop keepalive only (keep GPU running): `$COLAB ssh -s qwen4 -- "touch /tmp/stop_keepalive"`

---

## 7. Teardown & Zero-Billing Verification

When the user asks to shut down, stop keepalive, release the VM, and verify `Usage rate: 0.00/hr` and `Active assignments: 0`:

```bash
pkill -f "colab_keepalive.py" || true
rm -f /tmp/local_colab_keepalive.pid
$COLAB stop -s qwen4
$COLAB sessions && $COLAB usage
```

---

## 8. Final Report Checklist

Always return a concise summary after deployment:
- Session name (`qwen4`), GPU model, VRAM/RAM usage, KV cache size & max concurrency
- OpenAI-compatible `Base URL` (`/v1`), `Model ID`, `API Key`
- Effective flags (KV cache dtype, MTP status, `max_model_len`)
- Local measured decode speed (tokens/s) & tool calling status
- Confirmation that CC Switch (Pi) and `~/.pi/agent/models.json` were synced
- Keepalive log command (if enabled) & exact stop command
