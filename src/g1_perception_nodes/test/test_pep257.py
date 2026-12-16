"""PEP 257 docstring lint test — integrated with colcon test via ament_pep257."""

import os

import pytest


@pytest.mark.linter
@pytest.mark.pep257
def test_pep257():
    try:
        from ament_pep257.main import main
    except ImportError:
        pytest.skip("ament_pep257 not installed")

    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rc = main(argv=[pkg_dir, "--exclude", os.path.join(pkg_dir, "test")])
    assert rc == 0, "pep257 found docstring style error(s)"
