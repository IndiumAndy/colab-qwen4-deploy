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
PI_SETTINGS_JSON = Path.home() / ".pi" / "agent" / "settings.json"
DEFAULT_PROVIDER_ID = "qwen4-colab"
APP_TYPE = "pi"
STANDARD_MODEL_ID = "Qwen/Qwen4-35B-A3B"
UNCENSORED_MODEL_ID = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
DEFAULT_MODEL_IDS = [STANDARD_MODEL_ID, UNCENSORED_MODEL_ID]
LEGACY_MODEL_IDS = {"Qwen/Qwen4-35B-A3B-FP8"}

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


def _upsert_model_entry(
    existing_model: dict | None,
    model_id: str,
    context_window: int,
    max_tokens: int,
) -> dict:
    m = dict(existing_model) if isinstance(existing_model, dict) else {
        "id": model_id,
        "name": model_id,
        "reasoning": True,
        "input": ["text", "image"],
    }
    m["id"] = model_id
    m["name"] = m.get("name") or model_id
    m["reasoning"] = True
    m["thinkingLevelMap"] = QWEN4_THINKING_MAP
    m["compat"] = {**(m.get("compat") or {}), **QWEN4_COMPAT}
    m["input"] = m.get("input") or ["text", "image"]
    m["contextWindow"] = context_window
    m["maxTokens"] = max(max_tokens, int(m.get("maxTokens") or 0))
    return m


def build_provider_config(
    existing: dict | None,
    base_url: str,
    context_window: int,
    max_tokens: int,
    api_key: str | None,
    managed_model_ids: list[str] | None = None,
) -> dict:
    existing = existing or {}
    resolved_key = api_key or existing.get("apiKey") or "EMPTY"
    model_ids = list(dict.fromkeys(managed_model_ids or DEFAULT_MODEL_IDS))

    existing_models = existing.get("models") if isinstance(existing.get("models"), list) else []
    by_id: dict[str, dict] = {}
    other_models: list[dict] = []
    for m in existing_models:
        if isinstance(m, dict) and isinstance(m.get("id"), str):
            if m["id"] in model_ids:
                by_id[m["id"]] = m
            elif m["id"] in LEGACY_MODEL_IDS and m["id"] not in model_ids:
                # Replace legacy FP8 default with full BF16 unless explicitly requested via --model-id
                continue
            else:
                other_models.append(m)
        else:
            other_models.append(m)

    managed_entries = [
        _upsert_model_entry(by_id.get(mid), mid, context_window, max_tokens)
        for mid in model_ids
    ]

    return {
        "name": existing.get("name") or "Qwen4",
        "baseUrl": base_url,
        "api": existing.get("api") or "openai-completions",
        "apiKey": resolved_key,
        "models": [*managed_entries, *other_models],
    }


def _atomic_write_json(path: Path, data: dict) -> None:
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def sync_cc_switch(
    provider_id: str,
    base_url: str,
    context_window: int,
    max_tokens: int,
    api_key: str | None,
    managed_model_ids: list[str],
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
        new_cfg = build_provider_config(
            old_cfg, base_url, context_window, max_tokens, api_key, managed_model_ids
        )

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
    managed_model_ids: list[str],
    preferred_cfg: dict | None,
    dry_run: bool,
) -> tuple[dict | None, str]:
    if not PI_MODELS_JSON.exists():
        return None, ""

    data = json.loads(PI_MODELS_JSON.read_text(encoding="utf-8"))
    providers = data.setdefault("providers", {})
    existing = providers.get(provider_id) if isinstance(providers.get(provider_id), dict) else None
    old_url = (existing or {}).get("baseUrl", "")
    provider_cfg = preferred_cfg or build_provider_config(
        existing, base_url, context_window, max_tokens, api_key, managed_model_ids
    )
    providers[provider_id] = provider_cfg

    if not dry_run:
        _atomic_write_json(PI_MODELS_JSON, data)
    return provider_cfg, old_url


def sync_pi_settings_json(
    provider_id: str,
    managed_model_ids: list[str],
    dry_run: bool,
) -> list[str] | None:
    if not PI_SETTINGS_JSON.exists():
        return None

    data = json.loads(PI_SETTINGS_JSON.read_text(encoding="utf-8"))
    enabled = data.get("enabledModels")
    if not isinstance(enabled, list):
        return None

    changed = False
    added = []
    removed = []
    legacy_full_ids = {f"{provider_id}/{mid}" for mid in LEGACY_MODEL_IDS if mid not in managed_model_ids}
    if any(x in legacy_full_ids for x in enabled):
        removed = [x for x in enabled if x in legacy_full_ids]
        enabled = [x for x in enabled if x not in legacy_full_ids]
        changed = True
    for mid in managed_model_ids:
        full_id = f"{provider_id}/{mid}"
        if full_id not in enabled:
            enabled.append(full_id)
            added.append(full_id)
            changed = True

    if changed and not dry_run:
        data["enabledModels"] = enabled
        _atomic_write_json(PI_SETTINGS_JSON, data)
    return added if (added or removed) else []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync Qwen4 Colab URL & dual-model config to CC Switch (Pi), ~/.pi/agent/models.json, and settings.json"
    )
    parser.add_argument("--base-url", required=True, help="Cloudflare tunnel URL (with or without /v1)")
    parser.add_argument("--provider-id", default=DEFAULT_PROVIDER_ID, help=f"Provider ID (default: {DEFAULT_PROVIDER_ID})")
    parser.add_argument(
        "--model-id",
        action="append",
        default=None,
        help="Additional model ID to ensure is registered alongside standard & uncensored Qwen4 models",
    )
    parser.add_argument("--context-window", type=int, default=524288, help="Context window (default: 524288)")
    parser.add_argument("--max-tokens", type=int, default=32768, help="Minimum maxTokens (default: 32768)")
    parser.add_argument("--api-key", default=None, help="Optional API key override (default: preserve existing)")
    parser.add_argument("--skip-cc-switch", action="store_true", help="Skip updating ~/.cc-switch/cc-switch.db")
    parser.add_argument("--skip-pi", action="store_true", help="Skip updating ~/.pi/agent/models.json and settings.json")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    args = parser.parse_args()

    base_url = normalize_base_url(args.base_url)
    managed_model_ids = list(dict.fromkeys([*DEFAULT_MODEL_IDS, *(args.model_id or [])]))
    mode = "[DRY-RUN]" if args.dry_run else "[SYNCED]"

    cc_cfg = None
    if not args.skip_cc_switch:
        cc_cfg, old_cc_url = sync_cc_switch(
            provider_id=args.provider_id,
            base_url=base_url,
            context_window=args.context_window,
            max_tokens=args.max_tokens,
            api_key=args.api_key,
            managed_model_ids=managed_model_ids,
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
            managed_model_ids=managed_model_ids,
            preferred_cfg=cc_cfg,
            dry_run=args.dry_run,
        )
        if pi_cfg is not None:
            print(f"{mode} Pi models.json ({args.provider_id}): {old_pi_url} -> {base_url}")
        else:
            print(f"[SKIP] Pi models.json not found at {PI_MODELS_JSON}")

        added_enabled = sync_pi_settings_json(
            provider_id=args.provider_id,
            managed_model_ids=managed_model_ids,
            dry_run=args.dry_run,
        )
        if added_enabled:
            print(f"{mode} Pi settings.json enabledModels added: {', '.join(added_enabled)}")

    final_cfg = pi_cfg or cc_cfg
    if final_cfg:
        for m in final_cfg["models"]:
            print(
                f"{mode} Model {m['id']}: contextWindow={m['contextWindow']}, maxTokens={m['maxTokens']}, "
                f"xhigh={'enabled' if m.get('thinkingLevelMap', {}).get('xhigh') else 'disabled'}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
