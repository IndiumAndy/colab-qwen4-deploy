#!/usr/bin/env python3
"""Adopt an active browser-allocated Colab runtime into colab-cli's local sessions.json.

Useful when Colab's CLI POST /tun/m/assign endpoint returns HTTP 503 while the Colab Web UI
connects normally (see googlecolab/google-colab-cli issues #273, #282, #292).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def find_colab_python() -> str:
    """Locate the Python interpreter that has colab_cli installed."""
    colab_bin = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")
    if os.path.exists(colab_bin):
        try:
            first_line = Path(colab_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            if first_line.startswith("#!"):
                interp = first_line[2:].strip().split()[0]
                if os.path.exists(interp):
                    return interp
        except OSError:
            pass
    uv_py = Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python"
    if uv_py.exists():
        return str(uv_py)
    return sys.executable


def attach_runtime(auth: str, session_name: str, accelerator: str, config_path: str) -> int:
    from colab_cli.common import AuthProvider, Client, Prod, SessionState, StateStore, get_credentials

    provider = AuthProvider.ADC if auth == "adc" else AuthProvider.OAUTH2
    creds = get_credentials(None, provider)
    client = Client(Prod, creds)
    assignments = client.list_assignments()

    if not assignments:
        print("[colab-attach] No active Colab runtime found on the logged-in account.", file=sys.stderr)
        print(
            "[colab-attach] Open https://colab.research.google.com/ in your browser, connect a GPU runtime, then re-run.",
            file=sys.stderr,
        )
        return 1

    target_acc = accelerator.upper().strip()
    selected = None
    if target_acc:
        for item in assignments:
            if item.accelerator.value.upper() == target_acc:
                selected = item
                break
        if selected is None:
            avail = [f"{a.endpoint} ({a.accelerator.value})" for a in assignments]
            print(f"[colab-attach] No active {target_acc} runtime found. Active: {avail}", file=sys.stderr)
            return 1
    else:
        priority = {"G4": 0, "H100": 1, "A100": 2, "L4": 3, "T4": 4}
        selected = sorted(assignments, key=lambda a: priority.get(a.accelerator.value.upper(), 99))[0]

    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=selected.runtime_proxy_info.token_expires_in_seconds
    )
    store = StateStore(os.path.expanduser(config_path))
    store.add(
        SessionState(
            name=session_name,
            token=selected.runtime_proxy_info.token,
            url=selected.runtime_proxy_info.url,
            endpoint=selected.endpoint,
            token_expires_at=expires_at,
            variant=selected.variant.name if hasattr(selected.variant, "name") else str(selected.variant),
            accelerator=selected.accelerator.value if hasattr(selected.accelerator, "value") else str(selected.accelerator),
            machine_shape=selected.machine_shape.name if hasattr(selected.machine_shape, "name") else str(selected.machine_shape),
        )
    )
    print(
        f"[colab-attach] Attached [{session_name}] -> {selected.endpoint} "
        f"({selected.accelerator.value}, {selected.machine_shape.name})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Attach an active browser-allocated Colab runtime to colab-cli.")
    parser.add_argument("--session", "-s", default="qwen4", help="Local session name (default: qwen4)")
    parser.add_argument("--accelerator", "-a", default="", help="Filter by accelerator, e.g. G4, H100, A100")
    parser.add_argument("--auth", choices=["oauth2", "adc"], default="oauth2", help="Auth provider (default: oauth2)")
    parser.add_argument(
        "--config",
        default="~/.config/colab-cli/sessions.json",
        help="Path to colab-cli sessions.json (default: ~/.config/colab-cli/sessions.json)",
    )
    parser.add_argument("--_in-venv", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        import colab_cli  # noqa: F401
    except ImportError:
        if args._in_venv:
            print("[colab-attach] colab_cli is not installed. Run: uv tool install google-colab-cli", file=sys.stderr)
            return 1
        colab_py = find_colab_python()
        return subprocess.call([colab_py, __file__, "--_in-venv", *sys.argv[1:]])

    return attach_runtime(args.auth, args.session, args.accelerator, args.config)


if __name__ == "__main__":
    sys.exit(main())
