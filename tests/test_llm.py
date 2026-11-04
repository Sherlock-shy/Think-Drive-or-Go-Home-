import importlib

import pytest


def test_module_imports():
    importlib.import_module("core.llm.recorded")


@pytest.mark.skip(reason="TODO: owner adds real tests")
def test_behaviour():
    ...
