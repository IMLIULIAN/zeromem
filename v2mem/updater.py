"""Zero-dependency opt-in auto-updater for ZeroMem (零忆) Python engine.

Design & security invariants:
- Pure Python 3.9+ standard library (zero third-party runtime dependencies).
- Silent background check throttled to once per 12h (never blocks startup, never prints to MCP stdio).
- Fixed official GitHub repository only (`IMLIULIAN/zeromem`); strict X.Y.Z SemVer validation.
- User-consented prompt ("立即更新" / "下次再说") with persisted 24h snooze & auto-check toggle.
- Safe execution without `shell=True` or remote shell scripts:
  - Standard pip/venv installs upgrade via `python -m pip install --upgrade --no-deps <official tag tarball>`.
  - Clean git checkouts fast-forward via `git pull --ff-only`; dirty git working trees are never overwritten.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from .memory import default_home_dir

GITHUB_REPO = "IMLIULIAN/zeromem"
RELEASES_LATEST_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
TAG_TARBALL_URL_TMPL = f"https://github.com/{GITHUB_REPO}/archive/refs/tags/v{{version}}.tar.gz"
RELEASE_PAGE_URL_TMPL = f"https://github.com/{GITHUB_REPO}/releases/tag/v{{version}}"

CHECK_INTERVAL_SEC = 12 * 3600
SNOOZE_DURATION_SEC = 24 * 3600

_STABLE_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class UpdateCheckResult:
    status: str  # "update_available" | "up_to_date" | "disabled" | "offline"
    current_version: str
    latest_version: str
    update_available: bool
    should_prompt: bool
    snoozed: bool
    auto_check: bool
    install_mode: str  # "pip" | "git-editable"
    release_url: str = ""
    release_notes: str = ""
    from_cache: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UpdateApplyResult:
    ok: bool
    mode: str  # "pip" | "git-editable"
    target_version: str
    restart_required: bool
    message: str
    command: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_stable_semver(raw: str) -> tuple[int, int, int] | None:
    """Parse strict stable `X.Y.Z` (or `vX.Y.Z`) into an integer 3-tuple."""
    m = _STABLE_SEMVER_RE.match(str(raw or "").strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def normalize_stable_version(raw: str) -> str:
    parsed = parse_stable_semver(raw)
    if parsed is None:
        return ""
    return f"{parsed[0]}.{parsed[1]}.{parsed[2]}"


def is_newer_version(latest: str, current: str) -> bool:
    """Return True iff both are strict stable SemVer strings and latest > current."""
    lat = parse_stable_semver(latest)
    cur = parse_stable_semver(current)
    if lat is None or cur is None:
        return False
    return lat > cur


def default_update_state_path() -> Path:
    explicit = os.environ.get("ZEROMEM_UPDATE_STATE", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    return default_home_dir() / "update_state.json"


def _is_env_disabled() -> bool:
    raw = os.environ.get("ZEROMEM_NO_UPDATE_CHECK", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def load_update_state(state_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(state_path).expanduser().resolve() if state_path else default_update_state_path()
    base: dict[str, Any] = {
        "auto_check": True,
        "last_checked_at": 0.0,
        "latest_version": "",
        "release_notes": "",
        "release_url": "",
        "snoozed_version": "",
        "snooze_until": 0.0,
    }
    if not path.is_file():
        return base
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            base.update(loaded)
    except Exception:
        pass
    base["auto_check"] = bool(base.get("auto_check", True))
    return base


def save_update_state(state: dict[str, Any], state_path: str | Path | None = None) -> Path:
    path = Path(state_path).expanduser().resolve() if state_path else default_update_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{int(time.time() * 1000)}")
    payload = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
    try:
        tmp.write_text(payload, encoding="utf-8")
        if os.name != "nt":
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def set_auto_check(enabled: bool, *, state_path: str | Path | None = None) -> dict[str, Any]:
    state = load_update_state(state_path)
    state["auto_check"] = bool(enabled)
    save_update_state(state, state_path)
    return state


def snooze_update(
    version: str,
    *,
    hours: float = 24.0,
    state_path: str | Path | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Record '下次再说' snooze for the target version."""
    ts = float(now if now is not None else time.time())
    clean = normalize_stable_version(version)
    state = load_update_state(state_path)
    state["snoozed_version"] = clean or str(version or "").strip()
    state["snooze_until"] = ts + max(1.0, float(hours)) * 3600.0
    save_update_state(state, state_path)
    return state


def detect_install_mode(pkg_dir: str | Path | None = None) -> tuple[str, Path]:
    """Detect whether ZeroMem runs from a git checkout or a standard pip installation."""
    base = Path(pkg_dir).expanduser().resolve() if pkg_dir else Path(__file__).resolve().parent.parent
    if (base / ".git").exists():
        return "git-editable", base
    return "pip", base


def _summarize_release_notes(raw_body: str, max_chars: int = 320) -> str:
    lines: list[str] = []
    for line in str(raw_body or "").splitlines():
        s = line.strip()
        if not s or s.startswith("<!--") or s.startswith("---"):
            continue
        lines.append(s)
        if len("\n".join(lines)) >= max_chars:
            break
    joined = "\n".join(lines).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
    return joined


def _default_fetch_latest(timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(
        RELEASES_LATEST_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "ZeroMem-AutoUpdater/1.0",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=max(1.0, float(timeout))) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Invalid GitHub release payload")
    return data


def _current_package_version() -> str:
    from . import __version__

    return str(__version__)


def check_for_update(
    *,
    current_version: str | None = None,
    force: bool = False,
    state_path: str | Path | None = None,
    pkg_dir: str | Path | None = None,
    timeout: float = 5.0,
    now: float | None = None,
    fetcher: Callable[[float], dict[str, Any]] | None = None,
) -> UpdateCheckResult:
    """Check GitHub Releases for a newer stable ZeroMem engine version (silent & throttled)."""
    cur = normalize_stable_version(current_version or _current_package_version()) or _current_package_version()
    mode, _ = detect_install_mode(pkg_dir)
    ts = float(now if now is not None else time.time())
    state = load_update_state(state_path)
    auto_enabled = bool(state.get("auto_check", True)) and not _is_env_disabled()

    if not force and not auto_enabled:
        return UpdateCheckResult(
            status="disabled",
            current_version=cur,
            latest_version=str(state.get("latest_version") or ""),
            update_available=False,
            should_prompt=False,
            snoozed=False,
            auto_check=False,
            install_mode=mode,
            from_cache=True,
        )

    last_checked = float(state.get("last_checked_at") or 0.0)
    cached_latest = normalize_stable_version(str(state.get("latest_version") or ""))
    use_cache = (not force) and cached_latest and (ts - last_checked < CHECK_INTERVAL_SEC)

    latest = cached_latest
    notes = str(state.get("release_notes") or "")
    rel_url = str(state.get("release_url") or "")
    from_cache = bool(use_cache)

    if not use_cache:
        fetch_fn = fetcher or _default_fetch_latest
        try:
            payload = fetch_fn(timeout)
            tag = str(payload.get("tag_name") or payload.get("name") or "").strip()
            latest = normalize_stable_version(tag)
            if not latest:
                raise ValueError(f"Non-stable release tag: {tag!r}")
            notes = _summarize_release_notes(str(payload.get("body") or ""))
            rel_url = RELEASE_PAGE_URL_TMPL.format(version=latest)
            state["last_checked_at"] = ts
            state["latest_version"] = latest
            state["release_notes"] = notes
            state["release_url"] = rel_url
            save_update_state(state, state_path)
            from_cache = False
        except Exception as exc:
            return UpdateCheckResult(
                status="offline",
                current_version=cur,
                latest_version=cached_latest,
                update_available=False,
                should_prompt=False,
                snoozed=False,
                auto_check=auto_enabled,
                install_mode=mode,
                release_url=rel_url,
                release_notes=notes,
                from_cache=False,
                error=str(exc)[:180],
            )

    avail = is_newer_version(latest, cur)
    snoozed_ver = normalize_stable_version(str(state.get("snoozed_version") or ""))
    snooze_until = float(state.get("snooze_until") or 0.0)
    is_snoozed = avail and (snoozed_ver == latest) and (ts < snooze_until)
    should_prompt = avail and (force or not is_snoozed)

    return UpdateCheckResult(
        status="update_available" if avail else "up_to_date",
        current_version=cur,
        latest_version=latest,
        update_available=avail,
        should_prompt=should_prompt,
        snoozed=is_snoozed,
        auto_check=auto_enabled,
        install_mode=mode,
        release_url=rel_url or (RELEASE_PAGE_URL_TMPL.format(version=latest) if latest else ""),
        release_notes=notes,
        from_cache=from_cache,
    )


def get_cached_prompt_notice(
    *,
    current_version: str | None = None,
    state_path: str | Path | None = None,
    now: float | None = None,
) -> UpdateCheckResult | None:
    """Zero-network cached check used for subtle TTY CLI hints without delaying commands."""
    if _is_env_disabled():
        return None
    cur = normalize_stable_version(current_version or _current_package_version()) or _current_package_version()
    ts = float(now if now is not None else time.time())
    state = load_update_state(state_path)
    if not state.get("auto_check", True):
        return None
    latest = normalize_stable_version(str(state.get("latest_version") or ""))
    if not latest or not is_newer_version(latest, cur):
        return None
    snoozed_ver = normalize_stable_version(str(state.get("snoozed_version") or ""))
    snooze_until = float(state.get("snooze_until") or 0.0)
    if snoozed_ver == latest and ts < snooze_until:
        return None
    mode, _ = detect_install_mode()
    return UpdateCheckResult(
        status="update_available",
        current_version=cur,
        latest_version=latest,
        update_available=True,
        should_prompt=True,
        snoozed=False,
        auto_check=True,
        install_mode=mode,
        release_url=str(state.get("release_url") or RELEASE_PAGE_URL_TMPL.format(version=latest)),
        release_notes=str(state.get("release_notes") or ""),
        from_cache=True,
    )


def _run_cmd(
    argv: list[str],
    *,
    timeout: float = 180.0,
) -> tuple[int, str, str]:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": max(5.0, float(timeout)),
    }
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.run(argv, **kwargs)
    return int(proc.returncode), str(proc.stdout or ""), str(proc.stderr or "")


def apply_update(
    target_version: str,
    *,
    pkg_dir: str | Path | None = None,
    python_exe: str | None = None,
    state_path: str | Path | None = None,
    timeout: float = 180.0,
    runner: Callable[[list[str], float], tuple[int, str, str]] | None = None,
) -> UpdateApplyResult:
    """Perform user-consented upgrade to a strict stable version tag without shell interpolation."""
    clean_ver = normalize_stable_version(target_version)
    if not clean_ver:
        return UpdateApplyResult(
            ok=False,
            mode="unknown",
            target_version=str(target_version or ""),
            restart_required=False,
            message="无效的目标版本号",
            error=f"invalid-version: {target_version!r}",
        )

    mode, root_path = detect_install_mode(pkg_dir)
    run_fn = runner or (lambda argv, t: _run_cmd(argv, timeout=t))

    if mode == "git-editable":
        rc_st, out_st, err_st = run_fn(["git", "-C", str(root_path), "status", "--porcelain"], 20.0)
        if rc_st != 0:
            return UpdateApplyResult(
                ok=False,
                mode=mode,
                target_version=clean_ver,
                restart_required=False,
                message="无法检查本地 Git 仓库状态，已取消自动更新",
                error=(err_st or out_st).strip()[:240],
            )
        if out_st.strip():
            return UpdateApplyResult(
                ok=False,
                mode=mode,
                target_version=clean_ver,
                restart_required=False,
                message="检测到本地开发仓有未提交修改，已跳过自动覆盖，请先提交或手动 git pull。",
                command=f"git -C \"{root_path}\" pull --ff-only",
                error="dirty-git-working-tree",
            )
        cmd = ["git", "-C", str(root_path), "pull", "--ff-only"]
        rc_pull, out_pull, err_pull = run_fn(cmd, timeout)
        if rc_pull != 0:
            return UpdateApplyResult(
                ok=False,
                mode=mode,
                target_version=clean_ver,
                restart_required=False,
                message="Git 快进拉取失败，请检查网络或本地分支状态",
                command=" ".join(cmd),
                error=(err_pull or out_pull).strip()[:240],
            )
        st = load_update_state(state_path)
        st["snoozed_version"] = ""
        st["snooze_until"] = 0.0
        save_update_state(st, state_path)
        return UpdateApplyResult(
            ok=True,
            mode=mode,
            target_version=clean_ver,
            restart_required=True,
            message=f"已通过 Git 快进更新至 v{clean_ver}，重启工作台或终端后生效。",
            command=" ".join(cmd),
        )

    py = str(python_exe or sys.executable)
    tarball_url = TAG_TARBALL_URL_TMPL.format(version=clean_ver)
    cmd = [py, "-m", "pip", "install", "--upgrade", "--no-deps", tarball_url]
    try:
        rc, out, err = run_fn(cmd, timeout)
    except Exception as exc:
        return UpdateApplyResult(
            ok=False,
            mode=mode,
            target_version=clean_ver,
            restart_required=False,
            message="自动更新执行异常，请稍后重试或手动执行 pip 升级",
            command=f"pip install --upgrade --no-deps {tarball_url}",
            error=str(exc)[:240],
        )

    if rc != 0:
        return UpdateApplyResult(
            ok=False,
            mode=mode,
            target_version=clean_ver,
            restart_required=False,
            message="pip 自动更新失败，请检查网络连接或权限",
            command=f"pip install --upgrade --no-deps {tarball_url}",
            error=(err or out).strip()[:240],
        )

    st = load_update_state(state_path)
    st["snoozed_version"] = ""
    st["snooze_until"] = 0.0
    save_update_state(st, state_path)
    return UpdateApplyResult(
        ok=True,
        mode=mode,
        target_version=clean_ver,
        restart_required=True,
        message=f"已自动更新至 ZeroMem v{clean_ver}，重启工作台或终端后生效。",
        command=f"pip install --upgrade --no-deps {tarball_url}",
    )
