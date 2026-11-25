"""Regression tests for built distribution artifacts."""

import shutil
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement
from setuptools import build_meta


@pytest.mark.filterwarnings("ignore:`install_requires` overwritten.*")
@pytest.mark.filterwarnings("ignore:pkg_resources is deprecated as an API.*")
@pytest.mark.filterwarnings("ignore:Deprecated call to `pkg_resources.declare_namespace.*")
def test_wheel_contains_runtime_resources(tmp_path, monkeypatch):
    """The wheel must contain every resource accessed via importlib.resources."""
    project_root = Path(__file__).resolve().parents[1]
    source_root = tmp_path / "source"
    source_root.mkdir()

    for filename in (
        "pyproject.toml", "setup.py", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"
    ):
        shutil.copy2(project_root / filename, source_root / filename)
    shutil.copytree(
        project_root / "cops",
        source_root / "cops",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    wheel_dir = tmp_path / "wheel"
    wheel_dir.mkdir()
    monkeypatch.chdir(source_root)
    wheel_name = build_meta.build_wheel(str(wheel_dir))

    expected_resources = {
        "cops/cops_logo.png",
        *{
            f"cops/probe_config/{path.name}"
            for path in (project_root / "cops" / "probe_config").glob("*.ini")
        },
    }
    with ZipFile(wheel_dir / wheel_name) as wheel:
        wheel_files = set(wheel.namelist())
        metadata_path = next(
            name for name in wheel_files if name.endswith(".dist-info/METADATA")
        )
        metadata = Parser().parsestr(wheel.read(metadata_path).decode())
        # Verify the published dependency metadata.
        requirements = [
            Requirement(value) for value in metadata.get_all("Requires-Dist")
        ]
        ml_dependencies = {
            "scikit-learn": "==1.8.0",
            "joblib": ">=1.3",
            "threadpoolctl": ">=3.2",
        }
        active = {
            extra: {
                (req.name, str(req.specifier))
                for req in requirements
                if req.marker is None or req.marker.evaluate({"extra": extra})
            }
            for extra in ("dev", "gui", "ml", "all")
        }
        assert set(ml_dependencies.items()) <= active["ml"]
        assert active["all"] == active["dev"] | active["gui"] | active["ml"]
        base = {
            req.name for req in requirements
            if req.marker is None or req.marker.evaluate({"extra": ""})
        }
        assert not base.intersection(ml_dependencies)
        assert metadata["License"] == "GPL-3.0-or-later"
        assert (
            "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)"
            in metadata.get_all("Classifier")
        )
        for relative_path in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            # Older setuptools flattens license paths; newer versions preserve them.
            license_paths = [
                name for name in wheel_files
                if ".dist-info/" in name
                and name.endswith("/" + Path(relative_path).name)
            ]
            assert len(license_paths) == 1
            assert wheel.read(license_paths[0]) == (project_root / relative_path).read_bytes()

    assert expected_resources <= wheel_files
