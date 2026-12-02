import json

import pytest

from cvt import install_tools as it

SPEC = {
    "version": "1.0",
    "url": "https://example.invalid/tool.msi",
    "sha256": "0" * 64,
    "kind": "msi",
    "check": ["tool.exe", "--version"],
    "env": {"TOOL_HOME": "{dir}", "TOOL_LIB": "{dir}\\lib.dll"},
}


def _mark(tools_dir, name="mytool", version="1.0"):
    d = tools_dir / name
    d.mkdir(parents=True)
    (d / it.MARKER).write_text(json.dumps({"version": version}), encoding="utf-8")
    return d


def test_tool_env_adds_path_and_vars_for_installed_tools(tmp_path):
    d = _mark(tmp_path)
    env = it.tool_env({"mytool": SPEC}, tmp_path, base={"PATH": r"C:\Windows"})
    assert env["PATH"].split(";")[0] == str(d)
    assert env["TOOL_HOME"] == str(d)
    assert env["TOOL_LIB"] == f"{d}\\lib.dll"


def test_tool_env_ignores_tools_not_installed(tmp_path):
    env = it.tool_env({"mytool": SPEC}, tmp_path, base={"PATH": "X"})
    assert env == {"PATH": "X"}


def test_already_installed_is_skipped(tmp_path):
    _mark(tmp_path)

    def no_download(url, dest):  # pragma: no cover - must not be called
        raise AssertionError("should not download")

    assert "already installed" in it.install_tool("mytool", SPEC, tmp_path, downloader=no_download)


def test_checksum_mismatch_installs_nothing(tmp_path):
    def fake_download(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"not the real file")

    with pytest.raises(it.ToolError, match="checksum mismatch"):
        it.install_tool("mytool", SPEC, tmp_path, downloader=fake_download)
    assert not (tmp_path / "mytool").exists()
    assert not (tmp_path / "_downloads" / "tool.msi").exists()


def test_tools_yaml_pins_espeak_with_checksum():
    tools = it.load_tools()
    spec = tools["espeak-ng"]
    assert spec["url"].startswith("https://github.com/espeak-ng/")
    assert len(spec["sha256"]) == 64
    assert "PHONEMIZER_ESPEAK_LIBRARY" in spec["env"]


def test_tools_folder_is_gitignored():
    lines = (it.REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "tools/" in lines
