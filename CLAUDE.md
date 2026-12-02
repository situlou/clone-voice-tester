# clone-voice-tester: rules for coding agents

Design: `docs/designs/clone-voice-tester.md` (source of truth for scope and decisions).

- Never write audio, model weights, embeddings, checkpoints or rating keys inside the repo. Private data
  goes under `CVT_DATA_DIR` (outside the repo). `harness/cvt/config.py` enforces this.
- `harness/` (the `cvt` tool) never imports model code or PyTorch. Models run as separate processes in
  their own uv environments, connected only by `job.json` and `result.json`.
- Upstream model code is never patched or forked. Only the PyTorch build and the settings a model already
  exposes may be chosen.
- `results/` and the README tables between `<!-- cvt:... -->` markers are generated. Never hand-edit them.
- Committed text must not contain the Windows home path or username. Use `cvt.privacy.clean_text`.
- Before committing, run `uv run --project harness pytest` and the scoring tests in their own environment
  (built by `cvt setup _scoring`): `<CVT_DATA_DIR>/envs/_scoring/Scripts/python -m pytest scoring/tests`.
- `scoring/` (the `cvt_scoring` package) also never imports `cvt`; `cvt score` runs it as a separate process.
