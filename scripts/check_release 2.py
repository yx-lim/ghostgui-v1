#!/usr/bin/env python3
"""Check that a release tag matches the package version and changelog.

Used by ``.github/workflows/release.yml`` before anything is built:

    python scripts/check_release.py --tag v0.2.0 --notes-out notes.md

The tag must be ``v`` plus the ``[project].version`` from ``pyproject.toml``,
and ``CHANGELOG.md`` must contain a non-empty ``## [X.Y.Z]`` (or ``## X.Y.Z``)
section. That section is written to ``--notes-out`` for the GitHub Release.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$")


class ReleaseCheckError(ValueError):
    """A release precondition is not met."""


def project_version(pyproject_text: str) -> str:
    if tomllib is not None:
        version = tomllib.loads(pyproject_text).get("project", {}).get("version")
    else:
        match = re.search(
            r'^\[project\][^\[]*?^version\s*=\s*"([^"]+)"',
            pyproject_text,
            flags=re.MULTILINE | re.DOTALL,
        )
        version = match.group(1) if match else None
    if not version:
        raise ReleaseCheckError("pyproject.toml has no [project].version")
    return version


def version_from_tag(tag: str) -> str:
    tag = tag.strip()
    if tag.startswith("refs/tags/"):
        tag = tag[len("refs/tags/"):]
    if not tag.startswith("v"):
        raise ReleaseCheckError(f"release tag {tag!r} must start with 'v'")
    version = tag[1:]
    if not VERSION_PATTERN.match(version):
        raise ReleaseCheckError(
            f"release tag {tag!r} is not v<major>.<minor>.<patch>[aN|bN|rcN]"
        )
    return version


def changelog_section(changelog_text: str, version: str) -> str:
    heading = re.compile(
        rf"^##\s+\[?{re.escape(version)}\]?(?:\s|$).*$", flags=re.MULTILINE
    )
    match = heading.search(changelog_text)
    if match is None:
        raise ReleaseCheckError(f"CHANGELOG.md has no '## [{version}]' section")
    following = re.compile(r"^##\s", flags=re.MULTILINE)
    end = following.search(changelog_text, match.end())
    body = changelog_text[match.end():end.start() if end else None].strip()
    if not body:
        raise ReleaseCheckError(f"CHANGELOG.md section for {version} is empty")
    return body + "\n"


def check_release(tag: str, root: Path | None = None) -> tuple[str, str]:
    """Return ``(version, release_notes)`` or raise ReleaseCheckError."""
    root = PROJECT_ROOT if root is None else root
    version = version_from_tag(tag)
    declared = project_version((root / "pyproject.toml").read_text("utf-8"))
    if declared != version:
        raise ReleaseCheckError(
            f"tag version {version} does not match pyproject.toml {declared}"
        )
    notes = changelog_section((root / "CHANGELOG.md").read_text("utf-8"), version)
    return version, notes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tag",
        default=os.environ.get("GITHUB_REF_NAME", ""),
        help="release tag, e.g. v0.2.0 (default: $GITHUB_REF_NAME)",
    )
    parser.add_argument("--notes-out", type=Path)
    args = parser.parse_args(argv)
    try:
        version, notes = check_release(args.tag)
    except ReleaseCheckError as error:
        print(f"Release check failed: {error}", file=sys.stderr)
        return 1
    if args.notes_out is not None:
        args.notes_out.write_text(notes, encoding="utf-8")
    print(f"Release check passed for {version}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
