import json

from cvt import privacy

HOME = r"C:\Users\Jane Q Example"
VALUES = {HOME: "<HOME>", "Jane Q Example": "<USER>"}


def test_clean_text_replaces_all_path_forms():
    text = f'{HOME}\\x and C:/Users/Jane Q Example/y and {json.dumps(HOME)}'
    cleaned = privacy.clean_text(text, VALUES)
    assert "Jane" not in cleaned
    assert cleaned.count("<HOME>") == 3


def test_clean_text_case_insensitive():
    assert "jane" not in privacy.clean_text(r"c:\users\jane q example\a", VALUES).lower()


def test_audio_blocked_even_if_small():
    assert any("blocked file type" in p for p in privacy.check_blob("me.wav", b"RIFF", VALUES))


def test_weights_and_archives_blocked():
    for name in ("ckpt/model.safetensors", "a.pt", "x.tar.gz", "emb.npy"):
        assert privacy.check_blob(name, b"x", VALUES), name


def test_large_file_blocked():
    problems = privacy.check_blob("notes.md", b"a" * 2_000_000, VALUES)
    assert any("over the" in p for p in problems)


def test_home_path_blocked_in_any_form():
    for text in (HOME, HOME.replace("\\", "/"), json.dumps({"p": HOME})):
        assert privacy.check_blob("log.json", text.encode(), VALUES), text


def test_username_blocked():
    assert privacy.check_blob("README.md", b"by Jane Q Example", VALUES)


def test_results_json_with_paths_or_audio_keys_blocked():
    data = json.dumps({"scores": {"timbre": 80}, "clips": [{"wav": "x"}]}).encode()
    problems = privacy.check_blob("results/es-DO_v1/m/run.json", data, VALUES)
    assert any("scores only" in p for p in problems)


def test_clean_files_pass():
    data = json.dumps({"schema_version": 1, "scores": {"timbre": 81.2}}).encode()
    assert privacy.check_blob("results/es-DO_v1/m/scores.json", data, VALUES) == []
    assert privacy.check_blob("README.md", "Acento dominicano, ñ y á".encode(), VALUES) == []


def test_binary_non_blocked_extension_flagged():
    assert privacy.check_blob("weird.dat", b"\xff\xfe\x00\x81", VALUES)


def test_blocking_values_exclude_data_and_repo(monkeypatch):
    monkeypatch.setenv("CVT_DATA_DIR", r"E:\cvt")
    vals = privacy.blocking_values()
    assert set(vals.values()) <= {"<HOME>", "<USER>"}
    assert privacy.check_blob("docs/x.md", rb"data lives in E:\cvt", vals) == []
