# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import pytest

from olive.common.utils import unescaped_str


@pytest.mark.parametrize(
    ("arg_str", "expected"),
    [
        (r"### Question: {prompt} \n### Answer: {response}", "### Question: {prompt} \n### Answer: {response}"),
        (r"a\tb\\n", "a\tb\\n"),
        (r"\x41\101\u00e9\U0001f600\N{BULLET}", "AA\u00e9\U0001f600\u2022"),
    ],
)
def test_unescaped_str_decodes_escape_sequences(arg_str, expected):
    assert unescaped_str(arg_str) == expected


@pytest.mark.parametrize("text", ["R\u00e9sum\u00e9", "\u95ee\u9898\uff1a", "\U0001f600"])
def test_unescaped_str_preserves_non_ascii_characters(text):
    assert unescaped_str(text + r"\n" + text) == f"{text}\n{text}"


def test_unescaped_str_keeps_backslash_when_followed_by_non_ascii_character():
    assert unescaped_str("\\\u95ee") == "\\\u95ee"


def test_unescaped_str_raises_error_when_escape_sequence_is_truncated():
    with pytest.raises(UnicodeDecodeError):
        unescaped_str(r"\x4")
