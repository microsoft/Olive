# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import json

import pytest

from olive.search.search_parameter import Categorical, Conditional, ConditionalDefault, json_to_search_parameter


class TestSearchParameter:
    @pytest.mark.parametrize(
        "param",
        [
            Conditional(("mode",), {("static",): Categorical([1, 2])}, Conditional.get_ignored_choice()),
            Conditional(("mode", "format"), {("static", "QDQ"): Categorical([1]), ("static", "QOp"): Categorical([2])}),
            ConditionalDefault(("mode",), {("static",): 1}, 0),
        ],
    )
    def test_json_to_search_parameter_restores_conditional_when_loaded_from_json_text(self, param):
        loaded = json_to_search_parameter(json.loads(json.dumps(param.to_json())))

        assert type(loaded) is type(param)
        assert loaded.parents == param.parents
        assert loaded.to_json() == param.to_json()
        for parent_values in [*param.support, ("other",) * len(param.parents)]:
            values = dict(zip(param.parents, parent_values))
            assert loaded.get_support_with_args(values) == param.get_support_with_args(values)
