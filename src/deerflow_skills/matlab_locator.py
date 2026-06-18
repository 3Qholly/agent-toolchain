"""Utilities for finding a local MATLAB executable on Windows/macOS/Linux."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional


def find_matlab_executable(override: str | None = None) -> Optional[str]:
    """Find MATLAB from config, environment, PATH, registry, running process, and common installs."""
    for candidate in _candidate_paths(override):
        resolved = _resolve_matlab_candidate(candidate)
        if resolved:
            return str(resolved)
    return None


def _candidate_paths(override: str | None = None) -> Iterable[str]:
    if override:
        yield override

    for key in ("MATLAB_PATH", "MATLAB_EXE", "MATLABROOT", "MATLAB_ROOT"):
        value = os.environ.get(key)
        if value:
            yield value

    for name in ("matlab", "matlab.exe", "MATLAB.exe"):
        found = shutil.which(name)
        if found:
            yield found

    yield from _registry_candidates()
    yield from _running_process_candidates()
    yield from _common_install_candidates()


def _resolve_matlab_candidate(raw: str | os.PathLike[str] | None) -> Optional[Path]:
    if not raw:
        return None
    text = str(raw).strip().strip('"').strip("'")
    if not text:
        return None

    path = Path(text)
    names = {"matlab.exe", "matlab"}
    if path.is_file() and path.name.lower() in names:
        return path

    candidates = []
    if path.is_dir():
        candidates.extend(
            [
                path / "bin" / "matlab.exe",
                path / "bin" / "MATLAB.exe",
                path / "bin" / "win64" / "MATLAB.exe",
                path / "bin" / "win64" / "matlab.exe",
                path / "bin" / "matlab",
            ]
        )
    else:
        candidates.extend(
            [
                Path(text + "\\bin\\matlab.exe"),
                Path(text + "\\bin\\MATLAB.exe"),
                Path(text + "\\bin\\win64\\MATLAB.exe"),
                Path(text + "\\bin\\win64\\matlab.exe"),
                Path(text + "/bin/matlab"),
            ]
        )

    for candidate in candidates:
        if candidate.is_file() and candidate.name.lower() in names:
            return candidate
    return None


def _registry_candidates() -> Iterable[str]:
    if sys.platform != "win32":
        return []

    keys = [
        r"HKLM\SOFTWARE\MathWorks\MATLAB",
        r"HKLM\SOFTWARE\WOW6432Node\MathWorks\MATLAB",
        r"HKCU\SOFTWARE\MathWorks\MATLAB",
    ]
    results: list[str] = []
    for key in keys:
        try:
            proc = subprocess.run(
                ["reg", "query", key, "/s"],
                capture_output=True,
                text=True,
                timeout=5,
                encoding="utf-8",
                errors="ignore",
            )
        except Exception:
            continue
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            match = re.search(r"\b(?:MATLABROOT|RootDir)\b\s+REG_\w+\s+(.+)$", line.strip(), re.IGNORECASE)
            if match:
                results.append(match.group(1).strip())
    return results


def _running_process_candidates() -> Iterable[str]:
    if sys.platform != "win32":
        return []
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-Process MATLAB -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Path",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="ignore",
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _common_install_candidates() -> Iterable[str]:
    candidates: list[str] = []
    if sys.platform == "win32":
        drives = [f"{letter}:\\" for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ" if Path(f"{letter}:\\").exists()]
        roots = []
        for drive in drives:
            roots.extend(
                [
                    Path(drive) / "Program Files" / "MATLAB",
                    Path(drive) / "Program Files (x86)" / "MATLAB",
                    Path(drive) / "MATLAB",
                    Path(drive) / "matlab",
                ]
            )

        for root in roots:
            candidates.extend(
                [
                    str(root / "bin" / "matlab.exe"),
                    str(root / "bin" / "win64" / "MATLAB.exe"),
                    str(root / "bin" / "win64" / "matlab.exe"),
                ]
            )
            if root.exists() and root.is_dir():
                for child in root.glob("R*"):
                    candidates.extend(
                        [
                            str(child / "bin" / "matlab.exe"),
                            str(child / "bin" / "win64" / "MATLAB.exe"),
                            str(child / "bin" / "win64" / "matlab.exe"),
                        ]
                    )
    elif sys.platform == "darwin":
        for app in Path("/Applications").glob("MATLAB_R*.app"):
            candidates.append(str(app / "bin" / "matlab"))
    else:
        candidates.extend(["/usr/local/MATLAB/bin/matlab", "/opt/MATLAB/bin/matlab"])
        for root in (Path("/usr/local/MATLAB"), Path("/opt/MATLAB")):
            if root.exists():
                for child in root.glob("R*"):
                    candidates.append(str(child / "bin" / "matlab"))

    return candidates
