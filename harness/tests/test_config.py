import pytest

from cvt import config


@pytest.fixture
def no_local(tmp_path):
    """A cvt.local.yaml path that does not exist (isolates tests from this PC's config)."""
    return tmp_path / "cvt.local.yaml"


def test_nothing_configured_refused(monkeypatch, no_local):
    monkeypatch.delenv("CVT_DATA_DIR", raising=False)
    with pytest.raises(config.ConfigError, match="not set"):
        config.data_dir(local_file=no_local)


def test_data_dir_inside_repo_refused(monkeypatch, no_local):
    monkeypatch.setenv("CVT_DATA_DIR", str(config.REPO_ROOT / "data"))
    with pytest.raises(config.ConfigError, match="overlaps the repository"):
        config.data_dir(local_file=no_local)


def test_repo_inside_data_dir_refused(monkeypatch, no_local):
    monkeypatch.setenv("CVT_DATA_DIR", str(config.REPO_ROOT.parent))
    with pytest.raises(config.ConfigError, match="overlaps the repository"):
        config.data_dir(local_file=no_local)


def test_relative_path_refused(monkeypatch, no_local):
    monkeypatch.setenv("CVT_DATA_DIR", "cvt-data")
    with pytest.raises(config.ConfigError, match="absolute"):
        config.data_dir(local_file=no_local)


def test_missing_dir_created_only_on_request(monkeypatch, tmp_path, no_local):
    target = tmp_path / "cvt"
    monkeypatch.setenv("CVT_DATA_DIR", str(target))
    with pytest.raises(config.ConfigError, match="does not exist"):
        config.data_dir(local_file=no_local)
    assert config.data_dir(create=True, local_file=no_local) == target
    assert target.is_dir()


def test_local_config_used_when_env_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("CVT_DATA_DIR", raising=False)
    target = tmp_path / "data"
    local = tmp_path / "cvt.local.yaml"
    config.write_local_config(target, local_file=local)
    assert config.configured_data_dir(local) == (str(target), "cvt.local.yaml")
    assert config.data_dir(create=True, local_file=local) == target


def test_env_overrides_local_config(monkeypatch, tmp_path):
    local = tmp_path / "cvt.local.yaml"
    config.write_local_config(tmp_path / "from-file", local_file=local)
    monkeypatch.setenv("CVT_DATA_DIR", str(tmp_path / "from-env"))
    raw, source = config.configured_data_dir(local)
    assert raw.endswith("from-env") and "environment" in source


def test_write_local_config_keeps_other_keys(tmp_path):
    local = tmp_path / "cvt.local.yaml"
    local.write_text("other: 1\n", encoding="utf-8")
    config.write_local_config(tmp_path / "d", local_file=local)
    data = config.read_local_config(local)
    assert data["other"] == 1 and data["data_dir"].endswith("d")


def test_broken_local_config_is_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.delenv("CVT_DATA_DIR", raising=False)
    local = tmp_path / "cvt.local.yaml"
    local.write_text("- just\n- a list\n", encoding="utf-8")
    assert config.configured_data_dir(local) is None


def test_local_config_is_gitignored():
    ignored = (config.REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "cvt.local.yaml" in ignored


def test_child_env_points_caches_into_data_dir(tmp_path):
    env = config.child_env(config.DataPaths(tmp_path))
    for key in ("HF_HOME", "TORCH_HOME", "UV_CACHE_DIR"):
        assert env[key].startswith(str(tmp_path))


def test_benchmark_file_loads():
    bench = config.load_benchmark()
    assert bench["benchmark_version"] == "es-DO_v1"
    assert bench["limits_minutes"]["generation"] == 20
    assert set(bench["probes"]) == {"rocm", "cpu", "directml"}
