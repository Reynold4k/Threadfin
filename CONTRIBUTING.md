# Contributing to Threadfin

Contributions, bug reports, and documentation improvements are very welcome.

## Development setup

```bash
git clone https://github.com/Reynold4k/Threadfin.git
cd Threadfin
pip install -e ".[test]"
```

If you are editing clone calling or Dandelion integration:

```bash
pip install -e ".[dandelion,test]"
```

## Running the test suite

```bash
pytest
```

Two important automated doc/version checks run inside `pytest`:
1. **`tests/test_release_metadata.py`** verifies that `__version__`, `pyproject.toml`, `CITATION.cff`, and `docs/API.md` all agree.
2. **`tests/test_api_reference.py`** verifies that `docs/API.md` is up to date with every public docstring. Whenever you edit a public function signature or docstring, regenerate `docs/API.md`:

```bash
python docs/make_api_reference.py
```

## Style guidelines

- Keep code clean, readable, and `ruff`-clean (`ruff check threadfin tests`, line length 120).
- Write clear, plain-English docstrings and tutorial text—avoid jargon when a simpler word works.
- Any new statistical test must respect donor, sample, and clone-size strata (zero cell-level pseudoreplication).
- Open an issue on [GitHub Issues](https://github.com/Reynold4k/Threadfin/issues) before large API changes.
