import importlib

import pytest


def test_module_imports():
    importlib.import_module("core.particle_filter")


@pytest.mark.skip(reason="TODO: owner adds real tests")
def test_behaviour():
    ...
