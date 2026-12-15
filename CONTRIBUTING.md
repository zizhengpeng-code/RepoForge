# Contributing to RepoToTask

Contributions of new plugins, provider presets, language adapters, and bug fixes are very welcome!

## Development Setup

```bash
git clone https://github.com/zizhengpeng-code/RepoToTask.git
cd RepoToTask
pip install -e .
repototask verify
```

RepoToTask intentionally keeps **zero mandatory third-party host dependencies** (pure Python 3.10+ stdlib on the host; project-specific dependencies run inside isolated Docker containers). Please keep host-side code stdlib-only unless strictly justified.

## Adding an External Plugin

RepoToTask exposes **4 pluggable slots** in `cs_auto_pipeline/experience_plugins.py`:

1. **`candidate`** — commit mining filters, clustering, and semantic prechecks
2. **`prompt_repro`** — problem-statement hygiene, commit-fallback de-identification, and blind domain stems
3. **`selector`** — blind test panel & selection strategies (e.g., `branchcov_reset_k16`, `cs_k16_per_trap_cap`)
4. **`eval`** — Stage 3 model screening policies, bucketing, and pluggable agent drivers

To register a new plugin:
1. Add its name to the corresponding slot set in `cs_auto_pipeline/experience_plugins.py` (`KNOWN_CANDIDATE_PLUGINS`, `KNOWN_PROMPT_PLUGINS`, `KNOWN_SELECTOR_PLUGINS`, or `KNOWN_EVAL_PLUGINS`) and wire its enable/disable params inside `load_profile()`.
2. Gate its behavior via `profile.has_candidate("your_plugin_name")`, `profile.has_prompt("your_plugin_name")`, `profile.selector_plugin`, `profile.eval_plugin`, or `profile.params[...]`.
3. Add a unit test in `cs_auto_pipeline/test_generalization_upgrade.py`, `cs_auto_pipeline/test_cross_stage_integration.py`, or `cs_auto_pipeline/test_v22_msynth_features.py`.
4. Run `repototask verify` and make sure all 6 quality gates pass (including UTF-8 encoding hygiene, `argparse` `%` checks, Docker `--platform` enforcement, and zero secret/private-IP/personal-path literals across source, doc, and config files).

## Pull Request Checklist

- [ ] `repototask verify` passes with 0 violations
- [ ] New CLI flags are documented in `README.md` / `README_CN.md`
- [ ] No hardcoded local paths, private IPs, or real API keys anywhere in diffs
