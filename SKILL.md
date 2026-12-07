---
name: colab-qwen4-deploy
description: >-
  Deploy full-precision BF16 Qwen/Qwen4-35B-A3B (standard) or OpenUncensored/Qwen4-35B-A3B-Uncensored
  (uncensored) on a remote Google Colab GPU (G4 RTX PRO 6000 96GB; FP8 fallback on H100 / A100) via
  google-colab-cli, expose an OpenAI-compatible API through Cloudflare Quick Tunnel, sync the Base URL
  and dual-model 512K/xhigh config into CC Switch (Pi), ~/.pi/agent/models.json, and ~/.pi/agent/settings.json,
  run anti-idle/anti-sleep keepalive, and verify zero-billing teardown.
  Use when deploying Qwen4 (standard or uncensored) on Colab, resizing context length, attaching a
  browser-allocated GPU runtime, setting up keepalive, or stopping Colab and verifying zero billing.
---

# Colab Qwen4-35B-A3B (Full BF16) Deployment SOP

Deploy full-precision BF16 `Qwen/Qwen4-35B-A3B` (standard) or `OpenUncensored/Qwen4-35B-A3B-Uncensored` (uncensored) on a Google Colab G4 (96GB Blackwell) GPU with vLLM (with `Qwen/Qwen4-35B-A3B-FP8` fallback on 80GB H100/A100), expose a public OpenAI-compatible endpoint via Cloudflare Quick Tunnel, auto-sync the Base URL and dual-model config into **CC Switch (Pi)**, **`~/.pi/agent/models.json`**, and **`~/.pi/agent/settings.json`**, and optionally keep the runtime alive against idle timeout and local sleep.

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

## 2. Install vLLM Nightly, Precompiled FlashInfer Kernels, CUDA Compat & `cloudflared`

Do **not** mount Google Drive; cache full BF16 model weights (~113.6 GB) on Colab local disk (`/`, ~236 GB overlay on G4). Set `UV_NO_CACHE=1` to preserve disk headroom (~110 GB free after download).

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

# 2) Precompiled FlashInfer cubin + SM120f JIT cache (prevents 24-thread nvcc host-RAM OOM kill on BF16)
/opt/vllm-venv/bin/vllm download-kernels

# 3) CUDA 13.2 forward compatibility (fixes cudaErrorUnsupportedPtxVersion on Colab Driver 580 / CUDA 13.0)
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-compat-13-2

# 4) cloudflared binary
if ! command -v cloudflared >/dev/null 2>&1; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi
REMOTE_EOF
```

---

## 3. Launch vLLM & Cloudflare Quick Tunnel (Detached)

### Model Variant Selection (Standard vs Uncensored — Full BF16 Default on G4)

| Request Type | Hugging Face Model ID | Precision / Size | Recommended Flags & Perf |
| :--- | :--- | :--- | :--- |
| **Standard (default on G4)** | `Qwen/Qwen4-35B-A3B` | **Full BF16 lossless** (~113.6 GB disk, ~70 GB weights + 16.9 GB NVFP4 KV ≈ 92 GB VRAM; 20B PLE ~40 GB in 176 GB host RAM) | `--gpu-memory-utilization 0.96 --max-model-len 524288 --max-num-seqs 128 --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8` → **~2.34M KV tokens (4.47x @ 512K)**, **~165–300 tok/s** (`xhigh` + MTP) |
| **Uncensored (on G4)** | `OpenUncensored/Qwen4-35B-A3B-Uncensored` | **Full BF16 lossless** (~113.6 GB disk, ~70 GB weights + 16.9 GB NVFP4 KV ≈ 92 GB VRAM; 20B PLE ~40 GB in 176 GB host RAM) | `--gpu-memory-utilization 0.96 --max-model-len 524288 --max-num-seqs 128 --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8` → **~2.34M KV tokens (4.47x @ 512K)**, **~165–300 tok/s** (`xhigh` + MTP) |
| **80GB GPU Fallback (`H100` / `A100`)** | `Qwen/Qwen4-35B-A3B-FP8` | Official FP8 (~60 GB disk, ~38 GB VRAM) | `--gpu-memory-utilization 0.90 --max-model-len 131072` (or `262144` if headroom allows); pass `--model-id Qwen/Qwen4-35B-A3B-FP8` to `sync_pi_qwen4.py` |

- **Why `OpenUncensored/Qwen4-35B-A3B-Uncensored`**: preserves **all 31 `mtp.*` tensors**, 333 Vision tensors, and 137 PLE tensors in lossless BF16. Do **not** use `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` with MTP (its `model.safetensors.index.json` has `mtp_keys=0`).
- **BF16 G4 Safeguards (Mandatory for both `Qwen/Qwen4-35B-A3B` and `OpenUncensored/Qwen4-35B-A3B-Uncensored`)**:
  1. Run `/opt/vllm-venv/bin/vllm download-kernels` before launch (otherwise `flashinfer` spawns 24 parallel `nvcc/cicc` jobs while `EngineCore` holds 77 GiB pinned host RAM for the BF16 PLE table, triggering the Linux OOM killer).
  2. Export `VLLM_ENGINE_READY_TIMEOUT_S=1800` and `MAX_JOBS=4` (113.6 GB cold download + overlayfs shard loading exceeds vLLM's default 600s startup timeout).
  3. Pass `--gpu-memory-utilization 0.96 --max-num-seqs 128` (default `1024` exceeds the ~508 available Mamba cache blocks in BF16 on 96GB G4).
  4. When switching models on an existing VM, delete the previous model cache under `/root/.cache/huggingface/hub/models--*` first to keep disk headroom safe within Colab's 236 GB overlay.

### GPU-Specific Flags
- **G4 (RTX PRO 6000 Blackwell, 96 GB, SM120)**:
  - Use **`--kv-cache-dtype nvfp4` + `--attention-config.indexer_kv_dtype fp8`** (`vLLM 0.35.0rc1.dev411+` enables Qwen4 native QAT NVFP4 KV cache on SM120 via `qsa_nvfp4_triton`, nearly doubling KV capacity over `fp8`; fall back to `--kv-cache-dtype fp8` only on older vLLM builds that reject `major == 12`).
  - Use `--max-model-len 524288 --max-num-seqs 128 --gpu-memory-utilization 0.96` (512K fits full BF16 with **~2.34M KV cache tokens / ~4.47x concurrency**).
- **H100 (80 GB, SM90)**: Fall back to `Qwen/Qwen4-35B-A3B-FP8`; try `--kv-cache-dtype nvfp4` first (fall back to `fp8` on error), `--max-model-len 131072`.
- **A100 (80 GB, SM80)**: Fall back to `Qwen/Qwen4-35B-A3B-FP8`; use `--kv-cache-dtype fp8` (or omit for default `auto` if unsupported), `--max-model-len 131072`.
- **MTP Speculative Decoding**: Enable `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`; drop only if a kernel error occurs.
- **Engram 20B N-gram table**: Automatically offloaded to host RAM (`cpu_offload=True`, ~40 GiB in BF16 / ~20.5 GiB in FP8).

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
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export MAX_JOBS=4

# Standard (default): Qwen/Qwen4-35B-A3B
# Uncensored:         OpenUncensored/Qwen4-35B-A3B-Uncensored
MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B}"

exec /opt/vllm-venv/bin/vllm serve "${MODEL_ID}" \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.96 \
  --max-model-len 524288 \
  --max-num-seqs 128 \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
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

## 4. Auto-Sync CC Switch (Pi), `~/.pi/agent/models.json` & `settings.json`

Run immediately after obtaining the new `trycloudflare.com` URL (and again if the tunnel URL ever rotates):

```bash
python3 scripts/sync_pi_qwen4.py \
  --base-url "https://<subdomain>.trycloudflare.com/v1" \
  --provider-id qwen4-colab \
  --context-window 524288 \
  --max-tokens 32768
```

### Dual-Model Sync Rule (Prevent `Provider error` in Pi / T3 Code)
- **Always keep BOTH full BF16 models registered** under `qwen4-colab` (standard `Qwen/Qwen4-35B-A3B` AND uncensored `OpenUncensored/Qwen4-35B-A3B-Uncensored`), sharing the same live `baseUrl`. Never delete one model entry when deploying the other — removing a model ID that `~/.pi/agent/settings.json` or T3 Code's cached catalog still references triggers an immediate client-side `Provider error` before any request reaches vLLM.
- Deploy **standard** → select `Qwen/Qwen4-35B-A3B`; deploy **uncensored** → select `OpenUncensored/Qwen4-35B-A3B-Uncensored`.
- When adding a brand-new model ID for the first time, refresh Pi's provider catalog in T3 Code (Settings → Providers → Pi, or reload T3 Code) so the dropdown displays the new model.

What this handles automatically:
- Updates **`~/.cc-switch/cc-switch.db`** (`providers` table, `app_type='pi'`, `id=<provider-id>`) with both managed models and WAL-safe `busy_timeout=5000` (skipped gracefully if CC Switch is not installed).
- Atomically updates **`~/.pi/agent/models.json`** with the identical dual-model provider config so Pi picks up the new URL immediately without being overwritten on the next CC Switch sync.
- Atomically updates **`~/.pi/agent/settings.json`** (`enabledModels`) to ensure both `qwen4-colab/Qwen/Qwen4-35B-A3B` and `qwen4-colab/OpenUncensored/Qwen4-35B-A3B-Uncensored` are enabled.
- Preserves any existing `apiKey`, enforces `maxTokens >= 32768`, and writes Qwen4's native `thinkingLevelMap` (`off:"none"`, `low:"low"`, `high:"high"`, `xhigh:"xhigh"`) + `compat` on every managed model so **`xhigh` thinking** and clean thinking-off work in Pi.

---

## 5. Local `curl` Verification

Run from the local machine against `https://<subdomain>.trycloudflare.com/v1`:
1. **`GET /v1/models`**: confirm `id` matches the deployed model (`Qwen/Qwen4-35B-A3B` or `OpenUncensored/Qwen4-35B-A3B-Uncensored`) and expected `max_model_len`.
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
