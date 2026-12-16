"""Thin wrappers over the external tools: clang++ (AST dumps, sanitized builds) and rustc/Clippy."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

# The TransCoder files include <bits/stdc++.h>, which libc++ (macOS) lacks. This shim stands in for it.
SHIM_HEADERS = [
    "algorithm", "bitset", "cassert", "cctype", "climits", "cmath", "cstdio", "cstdlib", "cstring",
    "deque", "functional", "iomanip", "iostream", "list", "map", "numeric", "queue", "set", "sstream",
    "stack", "string", "unordered_map", "unordered_set", "utility", "vector", "pthread.h",
]
PRELUDE = "#include <bits/stdc++.h>\nusing namespace std;\n"


def work_dir() -> Path:
    d = Path(os.environ.get("DIFFPORT_WORK", ".diffport")).resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def shim_dir() -> Path:
    d = work_dir() / "shim"
    hdr = d / "bits" / "stdc++.h"
    if not hdr.exists():
        hdr.parent.mkdir(parents=True, exist_ok=True)
        hdr.write_text("".join(f"#include <{h}>\n" for h in SHIM_HEADERS))
    return d


def cxx() -> str:
    return os.environ.get("CXX", "clang++")


def find_clippy() -> str:
    """clippy-driver from PATH, or from Homebrew's keg-only rustup."""
    for cand in (shutil.which("clippy-driver"), "/opt/homebrew/opt/rustup/bin/clippy-driver"):
        if cand and Path(cand).exists():
            return cand
    raise RuntimeError("clippy-driver not found: install Rust with `rustup component add clippy`")


def sha(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()


def ast_dump(source: str, name: str = "f_gold") -> tuple[dict, str]:
    """clang's JSON AST for the declaration `name` in PRELUDE + source; also the text it indexes.

    Offsets in the AST refer to the returned text. Cached on disk by content.
    """
    text = PRELUDE + source
    cache = work_dir() / "ast" / f"{sha(text, name)}.json"
    if cache.exists():
        return json.loads(cache.read_text()), text
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "f.cpp"
        src.write_text(text)
        proc = subprocess.run(
            [cxx(), "-std=c++17", "-I", str(shim_dir()), "-fsyntax-only", "-Xclang", "-ast-dump=json",
             "-Xclang", f"-ast-dump-filter={name}", str(src)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        errors = [ln.split("error:", 1)[1].strip() for ln in proc.stderr.splitlines() if "error:" in ln]
        raise RuntimeError(f"clang rejects the source: {errors[0] if errors else proc.stderr[:300]}")
    node = _first_decl(proc.stdout, name)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(node))
    return node, text


def _first_decl(dump: str, name: str) -> dict:
    """-ast-dump-filter prints one JSON object per matching decl; take the definition of `name`."""
    dec = json.JSONDecoder()
    i, best = 0, None
    while i < len(dump):
        while i < len(dump) and dump[i] not in "{":
            i += 1
        if i >= len(dump):
            break
        obj, i = dec.raw_decode(dump, i)
        if obj.get("name") == name and obj.get("kind") == "FunctionDecl":
            if best is None or any(c.get("kind") == "CompoundStmt" for c in obj.get("inner", [])):
                best = obj
    if best is None:
        raise RuntimeError(f"no declaration named {name}")
    return best


def build_cpp(source: str, out: Path, opt: str) -> tuple[bool, str]:
    """Compile with AddressSanitizer and UndefinedBehaviorSanitizer; any UB report aborts the run."""
    src = out.with_suffix(".cpp")
    src.write_text(source)
    proc = subprocess.run(
        [cxx(), "-std=c++17", opt, "-g0", "-I", str(shim_dir()), "-fsanitize=address,undefined",
         "-fno-sanitize-recover=all", "-ffp-contract=off", "-fno-omit-frame-pointer", "-w", "-pthread", str(src), "-o", str(out)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    return proc.returncode == 0, proc.stderr


RUST_VERSION = "1.100.1"  # also pinned in rust-toolchain.toml
# rustc wraps the rendered text of a diagnostic to the width of the terminal it finds on stdin, stdout
# or stderr, and to 140 columns when there is none. That text becomes the repair prompt, so the width
# is fixed here and stdin is closed: the same port gives the same prompt in a terminal, in a pipe and in CI.
DIAGNOSTIC_WIDTH = 140
RUST_FLAGS = ["--edition", "2021", "-C", "overflow-checks=on", "-C", "opt-level=1", "-C", "codegen-units=1",
              "-C", "debuginfo=0", "--error-format=json", f"--diagnostic-width={DIAGNOSTIC_WIDTH}",
              "-W", "clippy::all", "-D", "clippy::correctness", "-A", "dead_code", "-A", "unused"]


class ToolchainError(RuntimeError):
    """The Rust toolchain is missing, the wrong version, or failed to run (as opposed to rejecting a port)."""


def rust_version() -> str:
    """`rustc x.y.z (...)` as clippy-driver reports it, run where the ports are built."""
    try:
        proc = subprocess.run([find_clippy(), "--rustc", "--version"], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=60, cwd=work_dir())
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ToolchainError(f"clippy-driver did not run: {e}") from e
    if proc.returncode != 0 or not proc.stdout.startswith("rustc "):
        raise ToolchainError(f"clippy-driver did not run: {(proc.stderr or proc.stdout).strip()[:300]}")
    return proc.stdout.strip()


def require_rust_version(expected: str = RUST_VERSION) -> str:
    """Fail early with a clear message unless the pinned rustc is the one in use.

    Different rustc versions word and wrap their errors differently, so repair prompts, and with
    them the cache keys of the recorded model responses, would change.
    """
    found = rust_version()
    if found.split()[1] != expected:
        raise ToolchainError(
            f"diffport needs rustc {expected} with Clippy, found `{found}`. Install it with "
            f"`rustup toolchain install {expected} --profile minimal -c clippy` (rust-toolchain.toml selects it "
            "inside this repository), or pass --any-rustc to run anyway and accept cache misses.")
    return found


def build_rust(source: str, out: Path) -> tuple[bool, list[dict]]:
    """rustc via clippy-driver: one pass compiles and lints. Returns (built, diagnostics).

    It runs inside the output directory on a relative `main.rs`, so error messages and panic
    locations say `main.rs:3:5` wherever the work directory is: prompts that quote them stay
    identical across machines, and the response cache replays.
    """
    (out.parent / "main.rs").write_text(source)
    try:
        proc = subprocess.run([find_clippy(), *RUST_FLAGS, "main.rs", "-o", out.name], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=300, cwd=out.parent)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ToolchainError(f"clippy-driver did not run: {e}") from e
    diags = []
    for line in proc.stderr.splitlines():
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("$message_type", "diagnostic") == "diagnostic" and d.get("level") in ("error", "warning"):
                diags.append(d)
    built = proc.returncode == 0 and out.exists()
    if not built and not any(d["level"] == "error" for d in diags):
        # A failure with no error diagnostic is the toolchain's, not the port's (a missing component,
        # a crash, a signal): it must not be recorded as a verdict on the port.
        raise ToolchainError(f"clippy-driver failed without a diagnostic (exit {proc.returncode}): "
                             f"{proc.stderr.strip()[-500:]}")
    return built, diags
