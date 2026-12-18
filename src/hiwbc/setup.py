"""Check and fill in what a profile or a ``wbc`` robot config needs: ``python -m hiwbc.setup``.

Usage::

    python -m hiwbc.setup sonic/unitree_g1            # install / download what is missing
    python -m hiwbc.setup g1_sonic --check            # only report (exit 1 if anything is missing)
    python -m hiwbc.setup g1_unitree_loco --dry-run   # list the pip commands and downloads
    python -m hiwbc.setup --all --check --json        # every profile and variant, as JSON

A target is a profile (``<controller>/<robot>``) or a hiRobot config with a ``wbc`` layer
(a name from :func:`hiwbc.robot_configs` or a YAML path). For each it checks:

* ``python``: the runtime each checkpoint needs (``.onnx``: onnxruntime, ``.pt``: torch),
  and mujoco for a config that runs in simulation. Fixed with ``pip install``.
* ``file``: the checkpoint files the profile opens. Downloaded from the upstream's own
  URL, pinned and sha256-checked (``hiwbc/configs/_sources.py``); hiWBC re-hosts nothing.
  Files with no direct download (license, Google Drive, train-your-own) get instructions.
* ``model``: the robot's MJCF, and a tracker's ``mjcf`` option. hiRobot owns these:
  setup prints hiRobot's hint (``hirobot assets fetch ...``) and does not download them.
* ``hirobot``: robot SDKs and system permissions are ``hirobot setup``'s job; a config
  target names the command.

Before installing, the CLI lists the pip commands and downloads and asks; ``--yes``
skips the question. With no terminal to ask on (stdin not a tty) and no ``--yes`` it
only checks, and the report's ``mode`` says ``check``. :func:`run` never asks.

Without ``--json`` the report is text. Exit status: 0 ready, 1 something required is
still missing (with ``--dry-run``: would still be missing after the run), 2 bad arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Runtime per checkpoint suffix: import name -> pip requirement. The minimums are the
#: ``onnx`` / ``torch`` extras in pyproject.toml and hiRobot's ``sim`` extra (mujoco).
RUNTIMES = {".onnx": ("onnxruntime", "onnxruntime>=1.16"), ".pt": ("torch", "torch>=2.0")}
MUJOCO = ("mujoco", "mujoco>=3.16")

MODES = ("apply", "check", "dry_run")

#: The report's ``tool`` and ``schema``: the JSON fields shared with ``hirobot setup``.
TOOL = "hiwbc.setup"
SCHEMA = 1


@dataclass
class Item:
    """One thing a target needs, and how to get it."""

    kind: str          # python | file | model | hirobot
    name: str
    required: bool = True
    status: str = "ok"  # ok | missing | installed | downloaded | failed | external
    fix: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.kind, self.name

    def ready(self, mode: str) -> bool:
        if not self.required or self.status in ("ok", "installed", "downloaded", "external"):
            return True
        return mode == "dry_run" and self.status == "missing" and bool(self.fix.get("auto"))


@dataclass
class Target:
    target: str
    kind: str          # profile | config
    items: list[Item] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)


# ----- probes (patched in tests) ------------------------------------------------------------
def _module_found(module: str) -> bool:
    """Whether ``module`` is importable, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _pip_install(requirement: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pip", "install", requirement],
                          capture_output=True, text=True, check=False)


def _urlopen(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "hiwbc"}),
                                  timeout=60)


def _hirobot_has_setup() -> bool:
    """Whether the installed hiRobot CLI has a ``setup`` command yet."""
    try:
        from hirobot.cli import build_parser
    except ImportError:
        return False
    parser = build_parser()
    for action in parser._actions:  # argparse keeps subcommands here
        if isinstance(action, argparse._SubParsersAction):
            return "setup" in action.choices
    return False


# ----- what a target needs -------------------------------------------------------------------
def _source(profile: str, options: dict, path: Path):
    """The ``Source`` of ``path`` under the profile's ``checkpoint_dir``, or ``None``."""
    from .configs._sources import SOURCES

    table = SOURCES.get(profile)
    if not table or "checkpoint_dir" not in options:
        return None
    try:
        rel = path.relative_to(Path(options["checkpoint_dir"]).expanduser()).as_posix()
    except ValueError:
        return None
    return table.get(rel)


def _file_item(profile: str, options: dict, path: Path) -> Item:
    from .configs._sources import MANUAL

    item = Item("file", str(path), status="ok" if path.is_file() else "missing")
    src = _source(profile, options, path)
    if src is not None:
        item.fix = {"url": src.url, "sha256": src.sha256, "size": src.size,
                    "license": src.license, "auto": src.auto and src.url is not None}
        if src.origin:
            item.fix["origin"] = src.origin
        if src.note:
            item.fix["note"] = src.note
        if not src.auto and src.url and src.url.rsplit("/", 1)[-1] != path.name:
            # The URL is an archive holding the file: MANUAL says how to unpack it.
            item.fix["how"] = MANUAL.get(profile, "download and unpack it by hand").replace(
                "<url>", src.url)
        elif not src.auto:
            item.fix["how"] = (f"{MANUAL.get(profile, 'download it by hand')}; e.g. "
                               f"curl -fL --create-dirs -o {path} {src.url}")
    else:
        item.fix = {"auto": False, "how": MANUAL.get(
            profile, f"no known source; see the {profile.split('/')[0]} section of docs/guides")}
    return item


def _runtime_items(files: list[Path]) -> list[Item]:
    out = []
    for suffix in sorted({f.suffix for f in files}):
        if suffix in RUNTIMES:
            module, req = RUNTIMES[suffix]
            out.append(Item("python", module, status="ok" if _module_found(module) else "missing",
                            fix={"pip": req, "auto": True}))
    return out


def _profile_items(profile: str, options: dict) -> tuple[list[Item], dict]:
    """Items for one profile with layer ``options`` (unknown keys ignored)."""
    from .registry import get_profile, profile_info

    p = get_profile(profile)
    info = profile_info(profile, options)
    opts = {**p.default_options, **{k: v for k, v in options.items() if k in p.default_options}}
    files: list[Path] = []
    if p.info is not None:
        files = [Path(f) for f in
                 (p.info(p.variants[info["variant"]], opts).get("files") or [])]
    items = _runtime_items(files) + [_file_item(profile, opts, f) for f in files]
    if opts.get("mjcf"):  # a tracker's FK model: read only when tracking a clip
        items.append(_model_item(Path(str(opts["mjcf"])).expanduser(), required=False,
                                 why="only to track motion clips (body FK)"))
    return items, {"profile": profile, "variant": info["variant"],
                   "description": info["description"]}


def _model_item(path: Path, *, required: bool = True, why: str = "") -> Item:
    item = Item("model", str(path), required=required,
                status="ok" if path.is_file() else "missing")
    if item.status == "missing":
        try:
            from hirobot.assets import fetch_hint
            how = fetch_hint(path)
        except ImportError:
            how = "install hirobot, then see `hirobot assets list`"
        item.fix = {"auto": False, "how": how}
    if why:
        item.fix["why"] = why
    return item


def _config_path(target: str) -> Path | None:
    from .configs import robot_configs

    configs = robot_configs()
    if target in configs:
        return configs[target]
    path = Path(target).expanduser()
    return path if path.suffix in (".yaml", ".yml") and path.is_file() else None


def _body_model_name(cfg: dict) -> tuple[str, str]:
    """The body's model path as the config writes it, for an item whose model did not load.

    Returns ``(name, note)``: the one ``mjcf`` / ``model_path`` set under the
    assembly's parts, or ``("body", why)`` when there is not exactly one.
    """
    found = []
    parts = ((cfg.get("assembly") or {}).get("parts") or {})
    for part in parts.values():
        over = (part or {}).get("overrides") or {}
        path = ((over.get("model") or {}).get("mjcf")
                or (over.get("driver") or {}).get("model_path"))
        if path:
            found.append(str(path))
    if len(found) == 1:
        return found[0], ""
    why = ("the model could not be resolved and the config sets no model path itself"
           if not found else f"the config sets more than one model path: {found}")
    return "body", why


def _config_target(name: str, path: Path, *, for_hirobot: bool = False) -> Target:
    try:
        import hirobot
        from hirobot.loading.config import load_config
    except ImportError as e:
        raise ValueError(f"{name}: reading a robot config needs hirobot ({e})") from e
    cfg = load_config(str(path))
    layers = [layer for layer in cfg.get("layers") or [] if layer.get("type") == "wbc"]
    if not layers:
        raise ValueError(f"{name}: no `type: wbc` layer in {path}")
    t = Target(name, "config", detail={"path": str(path), "layers": []})
    for layer in layers:
        items, detail = _profile_items(layer["profile"], layer)
        t.detail["layers"].append(detail)
        t.items += items
    if cfg.get("sim") is not None:
        module, req = MUJOCO
        t.items.append(Item("python", module, status="ok" if _module_found(module) else "missing",
                            fix={"pip": req, "auto": True}))
    if for_hirobot:  # hiRobot checks the body model and its own setup itself
        return t
    try:
        model = hirobot.model_path(str(path))
    except (ValueError, FileNotFoundError) as e:
        name_, note = _body_model_name(cfg)
        t.items.append(Item("model", name_, status="failed", error=str(e),
                            fix={"note": note} if note else {}))
    else:
        if model is not None and model.path:
            t.items.append(_model_item(Path(model.path).expanduser()))
    has_setup = _hirobot_has_setup()
    t.items.append(Item("hirobot", f"hirobot setup {name}", required=False,
                        status="external",
                        fix={"auto": False, "how": (
                            f"robot SDKs and permissions: run `hirobot setup {name}`"
                            if has_setup else
                            "robot SDKs and permissions are hiRobot's: see its docs/setup/ "
                            "(this hiRobot has no `hirobot setup` yet)")}))
    return t


def _dedupe(items: list[Item]) -> list[Item]:
    seen: dict[tuple, Item] = {}
    for it in items:
        if it.key in seen:
            seen[it.key].required = seen[it.key].required or it.required
        else:
            seen[it.key] = it
    return list(seen.values())


def collect(targets: list[str], *, variant: str | None = None,
            options: dict[str, Any] | None = None, all_profiles: bool = False,
            for_hirobot: bool = False) -> list[Target]:
    """Resolve each target into the items it needs (nothing is changed).

    ``for_hirobot``: leave out what ``hirobot setup`` checks itself, a config's body
    model and the "run ``hirobot setup``" item.

    Raises:
        KeyError: an unknown profile. ValueError: an unknown variant, or a config
        with no ``wbc`` layer.
    """
    from .registry import available_profiles, get_profile

    opts = dict(options or {})
    out: list[Target] = []
    if all_profiles:
        for name in available_profiles():
            for v in get_profile(name).variants:
                items, detail = _profile_items(name, {**opts, "variant": v})
                out.append(Target(f"{name}:{v}", "profile", _dedupe(items), detail))
    for target in targets:
        path = None if "/" in target and not target.endswith((".yaml", ".yml")) \
            else _config_path(target)
        if path is not None:
            t = _config_target(target, path, for_hirobot=for_hirobot)
            t.items = _dedupe(t.items)
            out.append(t)
            continue
        layer = {**opts, **({"variant": variant} if variant else {})}
        items, detail = _profile_items(target, layer)
        out.append(Target(target, "profile", _dedupe(items), detail))
    return out


# ----- fixing ----------------------------------------------------------------------------------
def download(url: str, dest: Path, sha256: str | None, size: int | None = None,
             progress=None) -> None:
    """Download ``url`` to ``dest`` through ``dest.part``; keep it only if ``sha256`` matches."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    done = 0
    try:
        with _urlopen(url) as resp, open(part, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, size)
        if sha256 is not None and digest.hexdigest() != sha256:
            raise ValueError(f"sha256 {digest.hexdigest()} != expected {sha256}")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def _progress(name: str):
    if not sys.stderr.isatty():
        return None
    step = [0]

    def show(done: int, total: int | None) -> None:
        mb = done >> 20
        if mb >= step[0] + 8 or (total and done >= total):
            step[0] = mb
            of = f" / {total >> 20}" if total else ""
            print(f"\r  {name}: {mb}{of} MB", end="", file=sys.stderr, flush=True)
            if total and done >= total:
                print(file=sys.stderr)
    return show


def apply(targets: list[Target]) -> None:
    """Install the missing pip packages and download the missing auto files, in place."""
    done: dict[tuple, Item] = {}
    for t in targets:
        for it in t.items:
            if it.status != "missing" or not it.fix.get("auto"):
                continue
            if it.key in done:  # the same file / package in another target
                it.status, it.error = done[it.key].status, done[it.key].error
                continue
            if it.kind == "python":
                print(f"pip install {it.fix['pip']}", file=sys.stderr)
                r = _pip_install(it.fix["pip"])
                importlib.invalidate_caches()
                if r.returncode == 0 and _module_found(it.name):
                    it.status = "installed"
                else:
                    it.status = "failed"
                    it.error = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or ["pip failed"]
                    it.error = it.error[0]
            elif it.kind == "file":
                print(f"download {it.fix['url']}", file=sys.stderr)
                try:
                    download(it.fix["url"], Path(it.name), it.fix.get("sha256"),
                             it.fix.get("size"), _progress(Path(it.name).name))
                    it.status = "downloaded"
                except (OSError, ValueError) as e:  # network, disk, hash: report, keep going
                    it.status, it.error = "failed", f"{type(e).__name__}: {e}"
            done[it.key] = it


# ----- report ---------------------------------------------------------------------------------
def report(targets: list[Target], mode: str) -> dict[str, Any]:
    """The JSON-able report: per target, its items and whether it is ready."""
    out = []
    for t in targets:
        out.append({"target": t.target, "kind": t.kind, **t.detail,
                    "ready": all(it.ready(mode) for it in t.items),
                    "items": [{"kind": it.kind, "name": it.name, "required": it.required,
                               "status": it.status, **({"error": it.error} if it.error else {}),
                               **it.fix} for it in t.items]})
    return {"tool": TOOL, "schema": SCHEMA, "mode": mode,
            "ready": all(t["ready"] for t in out), "targets": out}


_MARK = {"ok": "ok", "installed": "installed", "downloaded": "downloaded",
         "missing": "MISSING", "failed": "FAILED", "external": "->"}


def _size(n: int | None) -> str:
    if not n:
        return ""
    if n >= 1e9:
        return f" ({n / 1e9:.1f} GB)"
    return f" ({n / 1e6:.1f} MB)" if n >= 1e6 else f" ({n / 1e3:.0f} kB)"


def format_report(rep: dict[str, Any]) -> str:
    lines = []
    dry = rep["mode"] == "dry_run"
    for t in rep["targets"]:
        head = t["target"] + (f" ({', '.join(d['profile'] for d in t['layers'])})"
                              if t["kind"] == "config" else "")
        lines.append(f"{head}: {'ready' if t['ready'] else 'not ready'}")
        for it in t["items"]:
            mark = _MARK[it["status"]]
            if dry and it["status"] == "missing" and it.get("auto"):
                mark = "would install" if it["kind"] == "python" else "would download"
            opt = "" if it["required"] else " (optional)"
            lines.append(f"  [{mark}] {it['kind']} {it['name']}{opt}")
            if it["status"] in ("missing", "failed"):
                if it.get("pip"):
                    lines.append(f"      {sys.executable} -m pip install '{it['pip']}'")
                if it.get("url") and it.get("auto"):
                    lic = it["license"] + (f"; {it['note']}" if it.get("note") else "")
                    lines.append(f"      from {it['url']}{_size(it.get('size'))} [{lic}]")
                if it.get("how"):
                    lines.append(f"      {it['how']}")
                if it.get("error"):
                    lines.append(f"      error: {it['error']}")
            elif it["status"] == "external":
                lines.append(f"      {it['how']}")
    return "\n".join(lines)


# ----- entry points ---------------------------------------------------------------------------
def run(targets: list[str], *, mode: str = "apply", variant: str | None = None,
        options: dict[str, Any] | None = None, all_profiles: bool = False,
        for_hirobot: bool = False) -> dict[str, Any]:
    """Check (and in ``"apply"`` mode fill in) what ``targets`` need; return the report.

    ``mode`` is ``"apply"`` (install and download), ``"check"`` (change nothing) or
    ``"dry_run"`` (change nothing; ``ready`` says whether apply would get there).
    ``run`` does not ask before installing: confirming is the caller's job.
    ``for_hirobot``: ``hirobot setup`` is the caller and checks a config's body model
    and its own setup itself, so those items are left out.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    resolved = collect(targets, variant=variant, options=options, all_profiles=all_profiles,
                       for_hirobot=for_hirobot)
    if mode == "apply":
        apply(resolved)
    return report(resolved, mode)


def _planned(rep: dict[str, Any]) -> list[str]:
    """What apply would run, from a ``dry_run`` report: one line per pip install / download."""
    lines, seen = [], set()
    for t in rep["targets"]:
        for it in t["items"]:
            if it["status"] != "missing" or not it.get("auto"):
                continue
            if it.get("pip"):
                line = f"{sys.executable} -m pip install '{it['pip']}'"
            else:
                line = (f"download {it['url']}{_size(it.get('size'))} [{it['license']}]\n"
                        f"      -> {it['name']}")
            if line not in seen:
                seen.add(line)
                lines.append(line)
    return lines


def _confirm(plan: list[str]) -> bool | None:
    """Ask on the terminal; ``None`` when there is no terminal to ask on."""
    if not sys.stdin.isatty():
        return None
    print("This will run:", file=sys.stderr)
    for line in plan:
        print(f"  {line}", file=sys.stderr)
    print("Proceed? [y/N] ", end="", file=sys.stderr, flush=True)  # stdout stays the report
    answer = sys.stdin.readline()
    return answer.strip().lower() in ("y", "yes")


def _option(text: str) -> tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hiwbc.setup",
        description="Check and install what a hiWBC profile or wbc robot config needs: "
                    "Python runtimes, checkpoint files (pinned upstream URLs, sha256-checked), "
                    "and hiRobot's models (reported, not downloaded).")
    parser.add_argument("targets", nargs="*", metavar="TARGET",
                        help="a profile (sonic/unitree_g1), a hiWBC robot config (g1_sonic) "
                             "or a config YAML path")
    parser.add_argument("--all", action="store_true", help="every profile and variant")
    parser.add_argument("--variant", default=None, help="profile variant (profile targets)")
    parser.add_argument("--option", action="append", type=_option, default=[],
                        metavar="KEY=VALUE",
                        help="profile option, e.g. checkpoint_dir=/data/sonic (JSON values)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="only report; change nothing")
    group.add_argument("--dry-run", action="store_true",
                       help="list the installs and downloads; change nothing")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="install and download without asking")
    parser.add_argument("--json", action="store_true", help="print the report as JSON only")
    args = parser.parse_args(argv)
    if not args.targets and not args.all:
        parser.print_help(sys.stderr)
        return 2
    mode = "check" if args.check else "dry_run" if args.dry_run else "apply"
    kwargs = {"variant": args.variant, "options": dict(args.option), "all_profiles": args.all}
    try:
        if mode == "apply" and not args.yes:
            if not sys.stdin.isatty():
                # Like hirobot setup: mode depends on how it was called, not on what is missing.
                print("no terminal to ask on and no --yes: checking only", file=sys.stderr)
                mode = "check"
            else:
                plan = _planned(run(args.targets, mode="dry_run", **kwargs))
                if plan and not _confirm(plan):
                    print("not installing: checking only", file=sys.stderr)
                    mode = "check"
        rep = run(args.targets, mode=mode, **kwargs)
    except (KeyError, ValueError) as e:
        print(f"error: {e.args[0] if e.args else e}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=2) if args.json else format_report(rep))
    return 0 if rep["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())

