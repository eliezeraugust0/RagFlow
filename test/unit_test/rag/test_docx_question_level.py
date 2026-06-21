#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

import importlib
import sys
import types
from types import SimpleNamespace

import pytest


def _stub(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


@pytest.fixture()
def docx_question_level(monkeypatch):
    _stub(monkeypatch, "common.token_utils", num_tokens_from_string=lambda *a, **k: 0)
    _stub(monkeypatch, "roman_numbers")
    _stub(monkeypatch, "word2number", w2n=types.SimpleNamespace())
    _stub(monkeypatch, "cn2an", cn2an=lambda *a, **k: 0)
    pil = _stub(monkeypatch, "PIL")
    pil.Image = _stub(monkeypatch, "PIL.Image")
    _stub(monkeypatch, "chardet")
    monkeypatch.delitem(sys.modules, "rag.nlp", raising=False)
    return importlib.import_module("rag.nlp").docx_question_level


def _paragraph(text, style_name):
    return SimpleNamespace(text=text, style=SimpleNamespace(name=style_name))


@pytest.mark.p2
@pytest.mark.parametrize(
    "style_name, expected_level",
    [
        ("Heading 1", 1),
        ("Heading1", 1),
        ("Heading", 1),
        ("Heading Title", 1),
    ],
)
def test_docx_question_level_handles_heading_styles_without_crashing(docx_question_level, style_name, expected_level):
    level, text = docx_question_level(_paragraph("Section title", style_name))

    assert level == expected_level
    assert text == "Section title"


@pytest.mark.p2
def test_docx_question_level_keeps_non_heading_default_behavior(docx_question_level):
    level, text = docx_question_level(_paragraph("normal paragraph", "Normal"))

    assert level == 0
    assert text == "normal paragraph"
