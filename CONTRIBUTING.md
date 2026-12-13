# Contributing to RepoForge

Contributions of new plugins, provider presets, language adapters, and bug fixes are very welcome!

## Development Setup

```bash
git clone https://github.com/zizhengpeng-code/RepoForge.git
cd RepoForge
pip install -e . --no-build-isolation
repoforge verify
```

RepoForge intentionally keeps **zero mandatory third-party host dependencies** (pure Python 3.10+ stdlib on the host; project-specific dependencies run inside isolated Docker containers). Please keep host-side code stdlib-only unless strictly justified.

## Adding an External Plugin

RepoForge exposes **4 pluggable slots** in `cs_auto_pipeline/experience_plugins.py`:

1. **`candidate`** — commit mining filters, clustering, and semantic prechecks
2. **`prompt_repro`** — problem-statement hygiene, commit-fallback de-identification, and blind domain stems
3. **`selector`** — blind test panel & selection strategies (e.g., `branchcov_reset_k16`, `cs_k16_per_trap_cap`)
4. **`eval`** — Stage 3 model screening policies, bucketing, and pluggable agent drivers

To register a new plugin:
1. Add its descriptor to `PLUGIN_REGISTRY` in `cs_auto_pipeline/experience_plugins.py`.
2. Wire its behavior behind `profile.has_plugin("your_plugin_name")` or `profile.selector_plugin` / `profile.eval_plugin`.
3. Add a unit test in `cs_auto_pipeline/test_generalization_upgrade.py` or `cs_auto_pipeline/test_cross_stage_integration.py`.
4. Run `repoforge verify` and make sure all 5 quality gates pass (including UTF-8 encoding hygiene, `argparse` `%` checks, Docker `--platform` enforcement, and zero secret/private-IP literals).

## Pull Request Checklist

- [ ] `repoforge verify` passes with 0 violations
- [ ] New CLI flags are documented in `README.md` / `README_CN.md`
- [ ] No hardcoded local paths, private IPs, or real API keys anywhere in diffs
