#!/usr/bin/env python3
"""Bump the plugin SemVer across plugin.yaml + plugin.json.

Usage:
    python3 scripts/bump_version.py patch|minor|major|auto [--dry-run] [--commit]

- patch/minor/major: explicit bump (patch = small fixes/docs/CI, minor =
  small features, major = reserved for breaking/major changes).
- auto: inspect commit subjects since the last version tag
  (``feat:``/``feat(scope):`` -> minor, ``!``/``BREAKING CHANGE`` -> major,
  anything else -> patch; no tag yet -> patch).

With ``--commit`` the two manifests are committed as
``chore: bump version to vX.Y.Z`` and tagged ``vX.Y.Z`` locally; pushing
(branch + tag) is left to the caller / release workflow:

    git push origin main vX.Y.Z

Prints ``VERSION=X.Y.Z`` as the last line for workflow consumption.
Stdlib only, like the plugin itself.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YAML_MANIFEST = ROOT / "plugin.yaml"
JSON_MANIFEST = ROOT / "plugin.json"
SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def _run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        args, cwd=str(ROOT), capture_output=True, text=True, check=check
    )


def read_yamls_version() -> str:
    match = re.search(
        r'(?m)^version:\s*"?(\d+\.\d+\.\d+)"?\s*$', YAML_MANIFEST.read_text()
    )
    if not match:
        raise SystemExit(f"no SemVer version found in {YAML_MANIFEST}")
    return match.group(1)


def read_json_version() -> str:
    data = json.loads(JSON_MANIFEST.read_text())
    version = str(data.get("version", ""))
    if not SEMVER_RE.match(version):
        raise SystemExit(f"no SemVer version found in {JSON_MANIFEST}")
    return version


def bump(version: str, mode: str) -> str:
    major, minor, patch = (int(part) for part in version.split("."))
    if mode == "major":
        return f"{major + 1}.0.0"
    if mode == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def detect_mode() -> str:
    """Infer the bump from commit subjects since the last version tag."""
    described = _run(
        "git", "describe", "--tags", "--abbrev=0",
        "--match", "v[0-9]*.[0-9]*.[0-9]*", check=False,
    )
    last_tag = described.stdout.strip() if described.returncode == 0 else ""
    revs = f"{last_tag}..HEAD" if last_tag else "HEAD"
    log = _run("git", "log", "--format=%s", revs, check=False)
    subjects = [line.strip() for line in log.stdout.splitlines() if line.strip()]
    for subject in subjects:
        if re.match(r"^[a-z]+(\([^)]+\))?!:", subject) or "BREAKING CHANGE" in subject:
            return "major"
    if any(re.match(r"^feat(\([^)]+\))?:", subject) for subject in subjects):
        return "minor"
    return "patch"


def write_versions(new_version: str) -> None:
    yaml_text = YAML_MANIFEST.read_text()
    new_yaml, count = re.subn(
        r'(?m)^version:\s*"?\d+\.\d+\.\d+"?\s*$',
        f'version: "{new_version}"',
        yaml_text,
        count=1,
    )
    if count != 1:
        raise SystemExit(f"could not rewrite version in {YAML_MANIFEST}")
    YAML_MANIFEST.write_text(new_yaml)

    data = json.loads(JSON_MANIFEST.read_text())
    data["version"] = new_version
    JSON_MANIFEST.write_text(json.dumps(data, indent=2) + "\n")


def main(argv: list[str]) -> int:
    args = [arg for arg in argv if not arg.startswith("--")]
    dry_run = "--dry-run" in argv
    commit = "--commit" in argv
    if len(args) != 1 or args[0] not in {"patch", "minor", "major", "auto"}:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print("usage: bump_version.py patch|minor|major|auto [--dry-run] [--commit]",
              file=sys.stderr)
        return 2

    yaml_version = read_yamls_version()
    json_version = read_json_version()
    if yaml_version != json_version:
        raise SystemExit(
            f"manifest version drift: plugin.yaml={yaml_version} plugin.json={json_version}"
        )

    mode = detect_mode() if args[0] == "auto" else args[0]
    new_version = bump(yaml_version, mode)
    print(f"{yaml_version} -> {new_version} ({mode})")
    if dry_run:
        print(f"VERSION={new_version}")
        return 0

    write_versions(new_version)
    tag = f"v{new_version}"
    if commit:
        _run("git", "add", "plugin.yaml", "plugin.json")
        _run("git", "commit", "-m", f"chore: bump version to {tag}")
        _run("git", "tag", "-a", tag, "-m", tag)
        print(f"committed and tagged {tag}; push with: git push origin main {tag}")
    print(f"VERSION={new_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
