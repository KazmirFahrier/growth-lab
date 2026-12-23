"""Structural seal preventing production code from reading simulator truth.

Three layers: the import graph (so that every spelling of an import counts),
text that would reach the truth without an import (the YAML file, the hidden
schema), and a run in which the simulator cannot be imported at all.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "growth_lab"
SEALED_PACKAGES = {
    "warehouse",
    "experiments",
    "causal",
    "marketing",
    "forecasting",
    "risk",
    "reporting",
    "integrations",
    "service",
    "churn",
    "serve",
    "monitor",
}
FORBIDDEN_TEXT = ("load_truth", "truth.yaml", "simulator.params", "users_latent", "sim_hidden")

# Entry points that need the simulator to create data, and exactly what each
# one may import from it. Anything new has to be added here on purpose.
ALLOWED_IMPORTS: dict[str, set[str]] = {
    "src/growth_lab/__main__.py": {
        "growth_lab.simulator.load_truth",
        "growth_lab.simulator.simulate",
        "growth_lab.simulator.scenarios.geo_rollout",
        "growth_lab.simulator.scenarios.price_instrument",
        "growth_lab.simulator.scenarios.promo_email",
        "growth_lab.simulator.scenarios.spend_threshold",
        "growth_lab.simulator.scenarios.mmm_market",
    },
    "dashboard/app.py": {"growth_lab.simulator.scenarios.mmm_market"},
    # type annotation only, never executed
    "src/growth_lab/warehouse/load.py": {"growth_lab.simulator.generate.SimOutput"},
}


def _imported_names(source: str, package: str) -> set[str]:
    """Full dotted name of everything a module imports. `package` is the
    package that relative imports start from."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parents = package.split(".")
                parents = parents[: len(parents) - node.level + 1]
                base = ".".join([*parents, *([node.module] if node.module else [])])
            names.update(f"{base}.{alias.name}" for alias in node.names)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("growth_lab.simulator")
        ):
            names.add(node.value)  # importlib.import_module("growth_lab.simulator...")
    return names


def _simulator_imports(path: Path) -> set[str]:
    relative = path.relative_to(SRC.parent) if path.is_relative_to(SRC) else path
    package = ".".join(relative.parent.parts)
    return {
        name
        for name in _imported_names(path.read_text(), package)
        if name == "growth_lab.simulator" or name.startswith("growth_lab.simulator.")
    }


def test_sealed_package_list_is_current() -> None:
    """A new production package cannot silently opt out of the audit."""
    on_disk = {
        path.name
        for path in SRC.iterdir()
        if path.is_dir() and (path / "__init__.py").exists() and path.name != "simulator"
    }
    assert on_disk == SEALED_PACKAGES, (
        f"packages missing from seal audit: {on_disk ^ SEALED_PACKAGES}"
    )


def test_import_check_sees_every_spelling() -> None:
    """The check itself is tested: these four all reach the simulator, and a
    plain text search for `growth_lab.simulator` misses two of them."""
    for source in (
        "import growth_lab.simulator.params",
        "from growth_lab.simulator import load_truth",
        "from growth_lab import simulator",
        "from ..simulator import scenarios",
    ):
        names = _imported_names(source, "growth_lab.causal")
        assert any(name.startswith("growth_lab.simulator") for name in names), source


def test_only_listed_files_import_the_simulator() -> None:
    violations: list[str] = []
    production = [p for p in SRC.rglob("*.py") if "simulator" not in p.relative_to(SRC).parts]
    for path in [*production, *(ROOT / "dashboard").rglob("*.py")]:
        name = path.relative_to(ROOT).as_posix()
        extra = _simulator_imports(path) - ALLOWED_IMPORTS.get(name, set())
        violations.extend(f"{name}: imports {item}" for item in sorted(extra))
    assert not violations, "\n".join(violations)


def test_sealed_packages_never_name_the_truth() -> None:
    violations = [
        f"{path.relative_to(SRC)}: contains {token!r}"
        for package in sorted(SEALED_PACKAGES)
        for path in (SRC / package).rglob("*.py")
        for token in FORBIDDEN_TEXT
        if token in path.read_text()
    ]
    assert not violations, "\n".join(violations)


def test_services_run_without_simulator_and_build_tools() -> None:
    """The containers ship without the simulator, dbt, PyYAML, python-pptx and
    MLflow. Importing any of them here fails like it would there."""
    script = """
import sys

BLOCKED = ("growth_lab.simulator", "dbt", "yaml", "pptx", "mlflow")


class Blocker:
    def find_spec(self, name, path=None, target=None):
        if any(name == item or name.startswith(item + ".") for item in BLOCKED):
            raise ImportError(f"{name} is not part of the serving image")


sys.meta_path.insert(0, Blocker())
import growth_lab.monitor.job
import growth_lab.serve.app
import growth_lab.service.app
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_dbt_models_never_touch_hidden_schema() -> None:
    violations = [
        str(path)
        for path in (ROOT / "dbt" / "models").rglob("*.sql")
        if "sim_hidden" in path.read_text() or "users_latent" in path.read_text()
    ]
    assert not violations, "\n".join(violations)
