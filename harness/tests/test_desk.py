import copy
import json
from pathlib import Path

import pytest
import yaml

from cvt import desk, models

TEMPLATE = models.MODELS_DIR / "_template"


def _spec() -> dict:
    return yaml.safe_load((TEMPLATE / "model.yaml").read_text(encoding="utf-8"))


def _with(**changes) -> dict:
    spec = copy.deepcopy(_spec())
    for path, value in changes.items():
        node = spec
        keys = path.split("__")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
    return spec


def test_template_is_a_valid_candidate():
    m = models.load_model(TEMPLATE)
    assert desk.decide(m.spec) == desk.Decision("candidate", None, m.spec["spanish"]["evidence_quote"])


@pytest.mark.parametrize(("changes", "reason"), [
    ({"spanish__official": False}, "NOT_SPANISH"),
    ({"cloning__zero_shot": False}, "NO_ZERO_SHOT_CLONING"),
    ({"weights__available": False}, "WEIGHTS_UNAVAILABLE"),
    ({"known_cuda_only_deps": [{"pkg": "vllm", "required": True}]}, "CUDA_ONLY_DEP:vllm"),
    ({"windows_supported": False}, "NO_WINDOWS"),
])
def test_each_rule_gives_its_reason(changes, reason):
    d = desk.decide(_with(**changes))
    assert (d.status, d.reason) == ("excluded", reason)


def test_rules_apply_in_order():
    d = desk.decide(_with(spanish__official=False, cloning__zero_shot=False, windows_supported=False))
    assert d.reason == "NOT_SPANISH"


def test_community_spanish_weights_pass_the_language_rule():
    d = desk.decide(_with(spanish__official=False, community_weights_of="SWivid/F5-TTS"))
    assert d.status == "candidate"


def test_optional_cuda_dep_and_unknown_windows_do_not_exclude():
    spec = _with(known_cuda_only_deps=[{"pkg": "flash-attn", "required": False}], windows_supported=None)
    assert desk.decide(spec).status == "candidate"


def test_all_21_models_are_valid():
    found = models.discover()
    assert len(found) == 21
    assert all(not m.id.startswith("_") for m in found)


def _copy_model(tmp_path: Path, spec: dict, folder: str) -> Path:
    d = tmp_path / folder
    d.mkdir()
    (d / "model.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    return d


def test_invalid_model_is_refused(tmp_path):
    spec = _with(cloning__zero_shot="yes")
    spec["id"] = "bad"
    with pytest.raises(models.ModelError, match="zero_shot"):
        models.load_model(_copy_model(tmp_path, spec, "bad"))


def test_id_must_match_folder(tmp_path):
    spec = _spec()
    spec["id"] = "other"
    with pytest.raises(models.ModelError, match="folder name"):
        models.load_model(_copy_model(tmp_path, spec, "model-a"))


def test_select_unknown_id():
    with pytest.raises(models.ModelError, match="Unknown"):
        models.select(models.discover(), ["no-such-model"])


def test_desk_keeps_a_later_stage_status(tmp_path):
    spec = _spec()
    spec["id"] = "model-b"
    m = models.load_model(_copy_model(tmp_path, spec, "model-b"))
    [first] = desk.run_desk([m], results_dir=tmp_path / "results")
    out = tmp_path / "results" / first["benchmark_version"] / "model-b" / "status.json"
    out.write_text(json.dumps({**first, "stage": "smoke", "status": "ok"}), encoding="utf-8")
    desk.run_desk([m], results_dir=tmp_path / "results")
    assert json.loads(out.read_text(encoding="utf-8"))["stage"] == "smoke"


def test_run_desk_writes_valid_status(tmp_path):
    spec = _with(spanish__official=False)
    spec["id"] = "model-a"
    m = models.load_model(_copy_model(tmp_path, spec, "model-a"))
    [record] = desk.run_desk([m], results_dir=tmp_path / "results")
    out = tmp_path / "results" / record["benchmark_version"] / "model-a" / "status.json"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["status"] == "excluded"
    assert saved["reason"] == "NOT_SPANISH"
    assert saved["evidence_quote"] == spec["spanish"]["evidence_quote"]
