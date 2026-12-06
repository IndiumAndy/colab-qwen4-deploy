#!/usr/bin/env python3
"""Atomically sync Qwen4 Colab Base URL & model settings to CC Switch (Pi) and ~/.pi/agent/models.json."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

CC_SWITCH_DB = Path.home() / ".cc-switch" / "cc-switch.db"
PI_MODELS_JSON = Path.home() / ".pi" / "agent" / "models.json"
DEFAULT_PROVIDER_ID = "qwen4-colab"
APP_TYPE = "pi"
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"

QWEN4_THINKING_MAP = {
    "off": "none",
    "minimal": None,
    "low": "low",
    "medium": None,
    "high": "high",
    "xhigh": "xhigh",
    "max": None,
}

QWEN4_COMPAT = {
    "supportsReasoningEffort": True,
    "supportsStore": False,
}


def normalize_base_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def build_provider_config(
    existing: dict | None,
    base_url: str,
    context_window: int,
    max_tokens: int,
    api_key: str | None,
) -> dict:
    existing = existing or {}
    resolved_key = api_key or existing.get("apiKey") or "EMPTY"

    existing_models = existing.get("models") if isinstance(existing.get("models"), list) else []
    target_model = None
    other_models = []
    for m in existing_models:
        if isinstance(m, dict) and m.get("id") == MODEL_ID:
            target_model = dict(m)
        else:
            other_models.append(m)

    if target_model is None:
        target_model = {
            "id": MODEL_ID,
            "name": MODEL_ID,
            "reasoning": True,
            "input": ["text", "image"],
        }

    target_model["reasoning"] = True
    target_model["thinkingLevelMap"] = QWEN4_THINKING_MAP
    target_model["compat"] = {**(target_model.get("compat") or {}), **QWEN4_COMPAT}
    target_model["input"] = target_model.get("input") or ["text", "image"]
    target_model["contextWindow"] = context_window
    target_model["maxTokens"] = max(max_tokens, int(target_model.get("maxTokens") or 0))

    return {
        "name": existing.get("name") or "Qwen4",
        "baseUrl": base_url,
        "api": existing.get("api") or "openai-completions",
        "apiKey": resolved_key,
        "models": [target_model, *other_models],
    }


def sync_cc_switch(
    provider_id: str,
    base_url: str,
    context_window: int,
    max_tokens: int,
    api_key: str | None,
    dry_run: bool,
) -> tuple[dict | None, str]:
    if not CC_SWITCH_DB.exists():
        return None, ""

    con = sqlite3.connect(str(CC_SWITCH_DB), timeout=10.0)
    try:
        con.execute("PRAGMA busy_timeout = 5000")
        row = con.execute(
            "SELECT settings_config, website_url FROM providers WHERE id = ? AND app_type = ?",
            (provider_id, APP_TYPE),
        ).fetchone()
        if row is None:
            print(
                f"[WARN] Provider id={provider_id!r} (app_type={APP_TYPE!r}) not found in {CC_SWITCH_DB}; skipping CC Switch.",
                file=sys.stderr,
            )
            return None, ""

        old_cfg = json.loads(row[0]) if row[0] else {}
        old_url = old_cfg.get("baseUrl") or row[1] or ""
        new_cfg = build_provider_config(old_cfg, base_url, context_window, max_tokens, api_key)

        if not dry_run:
            with con:
                con.execute(
                    "UPDATE providers SET settings_config = ?, website_url = ? WHERE id = ? AND app_type = ?",
                    (json.dumps(new_cfg, ensure_ascii=False, separators=(",", ":")), base_url, provider_id, APP_TYPE),
                )
        return new_cfg, old_url
    finally:
        con.close()


def sync_pi_models_json(
    provider_id: str,
    base_url: str,
    context_window: int,
    max_tokens: int,
    api_key: str | None,
    preferred_cfg: dict | None,
    dry_run: bool,
) -> tuple[dict | None, str]:
    if not PI_MODELS_JSON.exists():
        return None, ""

    data = json.loads(PI_MODELS_JSON.read_text(encoding="utf-8"))
    providers = data.setdefault("providers", {})
    existing = providers.get(provider_id) if isinstance(providers.get(provider_id), dict) else None
    old_url = (existing or {}).get("baseUrl", "")
    provider_cfg = preferred_cfg or build_provider_config(existing, base_url, context_window, max_tokens, api_key)
    providers[provider_id] = provider_cfg

    if not dry_run:
        fd, tmp_path = tempfile.mkstemp(dir=str(PI_MODELS_JSON.parent), prefix=".models.json.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write("\n")
            shutil.copymode(PI_MODELS_JSON, tmp_path)
            os.replace(tmp_path, PI_MODELS_JSON)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
    return provider_cfg, old_url


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Qwen4 Colab URL to CC Switch (Pi) and ~/.pi/agent/models.json")
    parser.add_argument("--base-url", required=True, help="Cloudflare tunnel URL (with or without /v1)")
    parser.add_argument("--provider-id", default=DEFAULT_PROVIDER_ID, help=f"Provider ID (default: {DEFAULT_PROVIDER_ID})")
    parser.add_argument("--context-window", type=int, default=524288, help="Context window (default: 524288)")
    parser.add_argument("--max-tokens", type=int, default=32768, help="Minimum maxTokens (default: 32768)")
    parser.add_argument("--api-key", default=None, help="Optional API key override (default: preserve existing)")
    parser.add_argument("--skip-cc-switch", action="store_true", help="Skip updating ~/.cc-switch/cc-switch.db")
    parser.add_argument("--skip-pi", action="store_true", help="Skip updating ~/.pi/agent/models.json")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    args = parser.parse_args()

    base_url = normalize_base_url(args.base_url)
    mode = "[DRY-RUN]" if args.dry_run else "[SYNCED]"

    cc_cfg = None
    if not args.skip_cc_switch:
        cc_cfg, old_cc_url = sync_cc_switch(
            provider_id=args.provider_id,
            base_url=base_url,
            context_window=args.context_window,
            max_tokens=args.max_tokens,
            api_key=args.api_key,
            dry_run=args.dry_run,
        )
        if cc_cfg is not None:
            print(f"{mode} CC Switch ({APP_TYPE}/{args.provider_id}): {old_cc_url} -> {base_url}")
        else:
            print(f"[SKIP] CC Switch DB not updated (missing DB or provider '{args.provider_id}')")

    pi_cfg = None
    if not args.skip_pi:
        pi_cfg, old_pi_url = sync_pi_models_json(
            provider_id=args.provider_id,
            base_url=base_url,
            context_window=args.context_window,
            max_tokens=args.max_tokens,
            api_key=args.api_key,
            preferred_cfg=cc_cfg,
            dry_run=args.dry_run,
        )
        if pi_cfg is not None:
            print(f"{mode} Pi models.json ({args.provider_id}): {old_pi_url} -> {base_url}")
        else:
            print(f"[SKIP] Pi models.json not found at {PI_MODELS_JSON}")

    final_cfg = pi_cfg or cc_cfg
    if final_cfg:
        m = final_cfg["models"][0]
        print(
            f"{mode} Model {m['id']}: contextWindow={m['contextWindow']}, maxTokens={m['maxTokens']}, "
            f"xhigh={'enabled' if m.get('thinkingLevelMap', {}).get('xhigh') else 'disabled'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
