#  Copyright (c) Prior Labs GmbH 2026.
#  Licensed under the Apache License, Version 2.0

"""Keep SKILL.md, the usage guide for coding agents, in sync with the code.

SKILL.md names constructor and method arguments, environment variables,
functions, modules and repository files. These tests fail when one of them is
renamed or removed, so the guide is updated in the same pull request.
"""

from __future__ import annotations

import builtins
import importlib
import inspect
import re
import typing
from pathlib import Path

import pytest

import tabpfn_client
from tabpfn_client import TabPFNClassifier, TabPFNRegressor, estimate_cost
from tabpfn_client.client import ServiceClient
from tabpfn_client.estimator import RegressorOutputLiteral
from tabpfn_client.explain import ShapExplanation, permutation_shap
from tabpfn_client.models import RegressorPresetLiteral
from tabpfn_client.options import Options

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
SOURCE = "\n".join(
    p.read_text(encoding="utf-8")
    for p in (REPO_ROOT / "src" / "tabpfn_client").rglob("*.py")
)
ESTIMATORS = (TabPFNClassifier, TabPFNRegressor)
# Callables whose keyword arguments SKILL.md may name.
CALLABLES = [
    getattr(estimator, method)
    for estimator in ESTIMATORS
    for method in (
        "__init__",
        "fit",
        "predict",
        "predict_proba",
        "submit_predict",
        "cross_val_predict",
    )
    if hasattr(estimator, method)
] + [permutation_shap, estimate_cost]


def test_skill_has_frontmatter_with_name_and_description() -> None:
    match = re.match(r"^---\n(.*?)\n---\n", SKILL, re.DOTALL)
    assert match, "SKILL.md must start with a YAML frontmatter block"
    assert re.search(r"^name: \S+", match.group(1), re.MULTILINE)
    assert re.search(r"^description: \S+", match.group(1), re.MULTILINE)


def test_skill_keyword_arguments_exist() -> None:
    # Every `name=` written in SKILL.md must be an argument of an estimator
    # method, `permutation_shap` or `estimate_cost`.
    named = set(re.findall(r"\b([a-z_]+)=(?!=)", SKILL))
    known = {name for fn in CALLABLES for name in inspect.signature(fn).parameters}
    unknown = named - known
    assert named, "expected keyword arguments in SKILL.md"
    assert not unknown, f"SKILL.md names unknown keyword arguments: {unknown}"


def test_skill_environment_variables_exist() -> None:
    names = set(re.findall(r"\b(TABPFN_[A-Z0-9_]+)\b", SKILL))
    unknown = names - set(Options.model_fields)
    assert names, "expected environment variables in SKILL.md"
    assert not unknown, f"SKILL.md names unknown environment variables: {unknown}"


def test_skill_upper_case_keys_are_used_by_the_client() -> None:
    # Upper-case names other than environment variables are `inference_config`
    # keys. The client does not define them, so they must at least appear in
    # its source, where it reads or documents them.
    keys = set(re.findall(r"\b([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\b", SKILL))
    keys = {k for k in keys if not k.startswith("TABPFN_")}
    unknown = {k for k in keys if k not in SOURCE}
    assert not unknown, f"SKILL.md names keys unknown to the client: {unknown}"


@pytest.mark.parametrize(
    "link", sorted(set(re.findall(r"\]\(((?!https?://)[^)#]+)\)", SKILL)))
)
def test_skill_relative_links_exist(link: str) -> None:
    assert (REPO_ROOT / link).exists(), f"SKILL.md links to missing path {link}"


@pytest.mark.parametrize(
    "module, names",
    sorted(
        {
            (module, tuple(n.strip() for n in names.split(",")))
            for module, names in re.findall(
                r"^from (tabpfn_client[\w.]*) import ([\w, ]+)$", SKILL, re.MULTILINE
            )
        }
    ),
)
def test_skill_imports_exist(module: str, names: tuple[str, ...]) -> None:
    imported = importlib.import_module(module)
    missing = [n for n in names if not hasattr(imported, n)]
    assert not missing, f"SKILL.md imports missing names from {module}: {missing}"


@pytest.mark.parametrize(
    "path", sorted(set(re.findall(r"`(tabpfn_client(?:\.\w+)+)`", SKILL)))
)
def test_skill_dotted_names_exist(path: str) -> None:
    # `tabpfn_client.x.y` is a module, or an attribute of the module before it.
    try:
        importlib.import_module(path)
    except ModuleNotFoundError:
        module, _, attribute = path.rpartition(".")
        assert hasattr(importlib.import_module(module), attribute), path


def test_skill_called_names_exist() -> None:
    # Every `name()` in backticks is a method of the estimators, of
    # `ShapExplanation` or of `ServiceClient`, or a function of `tabpfn_client`.
    named = set(re.findall(r"`([a-z_]+)\(\)`", SKILL))
    unknown = {
        n
        for n in named
        if not any(hasattr(e, n) for e in ESTIMATORS)
        and not hasattr(tabpfn_client, n)
        and not hasattr(ServiceClient, n)
        and not hasattr(ShapExplanation, n)
    }
    assert named, "expected function names in SKILL.md"
    assert not unknown, f"SKILL.md names unknown functions: {unknown}"


def test_skill_error_classes_exist() -> None:
    named = set(re.findall(r"`(\w+Error)`", SKILL))
    unknown = {
        n for n in named if not hasattr(builtins, n) and not hasattr(tabpfn_client, n)
    }
    assert not unknown, f"SKILL.md names unknown error classes: {unknown}"


def test_skill_predict_output_types_exist() -> None:
    allowed = set(typing.get_args(RegressorOutputLiteral))
    section = SKILL.split("output_type=...")[1].split("\n- ")[0]
    named = set(re.findall(r'`"([a-z]+)"`', section))
    assert named, "expected output types listed after output_type=..."
    assert named <= allowed, f"unknown output types: {named - allowed}"


def test_skill_regressor_presets_exist() -> None:
    named = set(re.findall(r'presets="([a-z_]+)"', SKILL))
    allowed = set(typing.get_args(RegressorPresetLiteral))
    assert named <= allowed, named - allowed
