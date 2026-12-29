#!/usr/bin/env python3
"""Render a gateway registry for services running as host processes.

model-gateway/registry.yaml addresses services by Docker compose hostname
(http://vision-ocr:8120/..., http://host.docker.internal:8126/...). Without
Docker every service listens on one host, so this keeps only the models of the
named services and points their URLs at --host, keeping each port and path.

  render-host-registry.py --services vision-ocr,vision-detection SRC DEST
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import yaml


def rehost(url: str, host: str) -> str:
    parts = urlsplit(url)
    if parts.port is None:
        raise ValueError(f"URL has no port: {url}")
    return urlunsplit(parts._replace(netloc=f"{host}:{parts.port}"))


def render(registry: dict, services: list[str], host: str) -> dict:
    known = registry.get("services") or {}
    missing = [name for name in services if name not in known]
    if missing:
        raise ValueError(f"services not in registry: {missing}")
    out = {key: value for key, value in registry.items() if key not in ("models", "services")}
    out["services"] = {
        name: {**known[name], "base_url": rehost(known[name]["base_url"], host)}
        for name in services
    }
    out["models"] = {
        model_id: {**entry, "endpoint": rehost(entry["endpoint"], host)}
        for model_id, entry in (registry.get("models") or {}).items()
        if entry.get("service") in services
    }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--services", required=True, help="comma-separated service names")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args(argv)
    services = [name for name in args.services.split(",") if name]
    try:
        rendered = render(yaml.safe_load(args.src.read_text(encoding="utf-8")), services, args.host)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(yaml.safe_dump(rendered, sort_keys=False), encoding="utf-8")
    print(f"wrote {len(rendered['models'])} models to {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
