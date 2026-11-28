import ast
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_pyproject_dependencies():
    content = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(content)
        return data["project"]["dependencies"]

    match = re.search(r"dependencies\s*=\s*(\[[^\]]*\])", content, re.DOTALL)
    assert match is not None, "dependencies list not found in pyproject.toml"
    return ast.literal_eval(match.group(1))


def test_pyproject_includes_covid_runtime_dependencies():
    """Verify pyproject.toml declares epiweeks and scipy required by built-in models."""
    deps = _load_pyproject_dependencies()
    dep_names = {re.split(r"[<>=!~;\[\s]", dep.strip())[0].lower() for dep in deps}

    assert "epiweeks" in dep_names
    assert "scipy" in dep_names
