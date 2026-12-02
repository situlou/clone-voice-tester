# Model template

Copy this folder to `models/<id>/` to add a model (design CUJ 9).

1. Fill `model.yaml` from the model card. Quote the card's language line and cloning line exactly.
2. Run `uv run --project harness cvt desk <id>` (Gate 0). It writes `results/<version>/<id>/status.json`.
3. If the model is a `candidate`, add `adapter.py` and `backends/<backend>/pyproject.toml`
   (build step 4: `cvt setup` and `cvt smoke`).

Folders starting with `_` are skipped by `cvt desk`.
