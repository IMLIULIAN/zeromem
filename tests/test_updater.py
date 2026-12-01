"""Offline tests for ZeroMem opt-in auto-updater (`v2mem/updater.py` & `zmem update`)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from v2mem.cli import main as cli_main
from v2mem.updater import (
    apply_update,
    check_for_update,
    get_cached_prompt_notice,
    is_newer_version,
    parse_stable_semver,
    set_auto_check,
    snooze_update,
)


class TestAutoUpdater(unittest.TestCase):
    def test_semver_parsing_and_comparison(self) -> None:
        self.assertEqual(parse_stable_semver("v0.2.3"), (0, 2, 3))
        self.assertEqual(parse_stable_semver("1.10.2"), (1, 10, 2))
        self.assertIsNone(parse_stable_semver("0.2.3-rc.1"))
        self.assertIsNone(parse_stable_semver("0.2.3; rm -rf /"))
        self.assertTrue(is_newer_version("0.2.3", "0.2.2"))
        self.assertTrue(is_newer_version("v0.10.0", "0.2.9"))
        self.assertFalse(is_newer_version("0.2.2", "0.2.2"))
        self.assertFalse(is_newer_version("0.2.1", "0.2.2"))

    def test_check_throttle_snooze_and_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "update_state.json"
            calls = []

            def fake_fetch(_timeout: float) -> dict:
                calls.append(1)
                return {
                    "tag_name": "v0.3.0",
                    "body": "### Highlights\n- Better entity recall\n- Verbatim folding",
                }

            # 1) Initial check detects update & caches result
            r1 = check_for_update(
                current_version="0.2.2",
                state_path=state_file,
                now=1000.0,
                fetcher=fake_fetch,
            )
            self.assertEqual(r1.status, "update_available")
            self.assertTrue(r1.update_available)
            self.assertTrue(r1.should_prompt)
            self.assertFalse(r1.from_cache)
            self.assertEqual(len(calls), 1)

            # 2) Second check within 12h uses cache without network call
            r2 = check_for_update(
                current_version="0.2.2",
                state_path=state_file,
                now=2000.0,
                fetcher=fake_fetch,
            )
            self.assertTrue(r2.from_cache)
            self.assertTrue(r2.should_prompt)
            self.assertEqual(len(calls), 1)

            # 3) "下次再说" snoozes prompt for 24h
            snooze_update("0.3.0", hours=24.0, state_path=state_file, now=2000.0)
            r3 = check_for_update(
                current_version="0.2.2",
                state_path=state_file,
                now=3000.0,
                fetcher=fake_fetch,
            )
            self.assertTrue(r3.update_available)
            self.assertTrue(r3.snoozed)
            self.assertFalse(r3.should_prompt)
            self.assertIsNone(get_cached_prompt_notice(current_version="0.2.2", state_path=state_file, now=3000.0))

            # 4) After snooze expires (>24h), prompt reappears
            r4 = check_for_update(
                current_version="0.2.2",
                state_path=state_file,
                now=2000.0 + 25 * 3600.0,
                fetcher=fake_fetch,
            )
            self.assertTrue(r4.should_prompt)
            self.assertEqual(len(calls), 2)

            # 5) Turning off auto_check suppresses background checks unless force=True
            set_auto_check(False, state_path=state_file)
            r5 = check_for_update(current_version="0.2.2", state_path=state_file, now=500000.0, fetcher=fake_fetch)
            self.assertEqual(r5.status, "disabled")
            self.assertFalse(r5.should_prompt)

            # 6) Env opt-out also disables background check
            set_auto_check(True, state_path=state_file)
            with patch.dict(os.environ, {"ZEROMEM_NO_UPDATE_CHECK": "1"}):
                r6 = check_for_update(current_version="0.2.2", state_path=state_file, now=600000.0, fetcher=fake_fetch)
                self.assertEqual(r6.status, "disabled")

    def test_apply_update_pip_and_git_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_file = root / "update_state.json"

            # Reject malformed version
            bad = apply_update("0.3.0; whoami", pkg_dir=root, state_path=state_file)
            self.assertFalse(bad.ok)
            self.assertIn("invalid-version", bad.error)

            # 1) Pip install mode uses exact official tag tarball & --no-deps
            pip_dir = root / "site_pkg"
            pip_dir.mkdir()
            recorded_cmds: list[list[str]] = []

            def fake_pip_runner(argv: list[str], _timeout: float) -> tuple[int, str, str]:
                recorded_cmds.append(argv)
                return 0, "Successfully installed zeromem-0.3.0", ""

            res_pip = apply_update(
                "0.3.0",
                pkg_dir=pip_dir,
                python_exe="/usr/bin/python3",
                state_path=state_file,
                runner=fake_pip_runner,
            )
            self.assertTrue(res_pip.ok)
            self.assertEqual(res_pip.mode, "pip")
            self.assertTrue(res_pip.restart_required)
            self.assertEqual(
                recorded_cmds[0],
                [
                    "/usr/bin/python3",
                    "-m",
                    "pip",
                    "install",
                    "--upgrade",
                    "--no-deps",
                    "https://github.com/IMLIULIAN/zeromem/archive/refs/tags/v0.3.0.tar.gz",
                ],
            )

            # 2) Dirty git checkout refuses to overwrite
            git_dir = root / "dev_repo"
            (git_dir / ".git").mkdir(parents=True)

            def dirty_runner(argv: list[str], _timeout: float) -> tuple[int, str, str]:
                if "status" in argv:
                    return 0, " M v2mem/cli.py\n", ""
                raise AssertionError("Should not pull dirty repo")

            res_dirty = apply_update("0.3.0", pkg_dir=git_dir, state_path=state_file, runner=dirty_runner)
            self.assertFalse(res_dirty.ok)
            self.assertEqual(res_dirty.error, "dirty-git-working-tree")

            # 3) Clean git checkout runs pull --ff-only
            git_cmds: list[list[str]] = []

            def clean_runner(argv: list[str], _timeout: float) -> tuple[int, str, str]:
                git_cmds.append(argv)
                return 0, "", ""

            res_clean = apply_update("0.3.0", pkg_dir=git_dir, state_path=state_file, runner=clean_runner)
            self.assertTrue(res_clean.ok)
            self.assertEqual(res_clean.mode, "git-editable")
            self.assertEqual(git_cmds[1][-2:], ["pull", "--ff-only"])

    def test_cli_update_check_and_decline_snooze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "update_state.json"
            fake_chk_res = check_for_update(
                current_version="0.2.2",
                state_path=state_file,
                now=1000.0,
                fetcher=lambda _t: {"tag_name": "v0.3.1", "body": "- New feature"},
            )
            buf = io.StringIO()
            with patch.dict(os.environ, {"ZEROMEM_UPDATE_STATE": str(state_file)}):
                with patch("v2mem.cli.check_for_update", return_value=fake_chk_res):
                    with redirect_stdout(buf):
                        rc = cli_main(["update", "--check", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["update_available"])
            self.assertEqual(data["latest_version"], "0.3.1")

            # Interactive decline ("n") records snooze without applying update
            buf2 = io.StringIO()
            with patch.dict(os.environ, {"ZEROMEM_UPDATE_STATE": str(state_file)}):
                with patch("v2mem.cli.check_for_update", return_value=fake_chk_res):
                    with patch("builtins.input", return_value="n"):
                        with redirect_stdout(buf2):
                            rc2 = cli_main(["update"])
            self.assertEqual(rc2, 0)
            self.assertIn("下次再说", buf2.getvalue())
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["snoozed_version"], "0.3.1")


if __name__ == "__main__":
    unittest.main()
