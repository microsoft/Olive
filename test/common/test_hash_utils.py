# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import hashlib
import pickle

from olive.common.config_utils import config_json_dumps, serialize_object
from olive.common.utils import hash_object


class _Settings:
    def __init__(self, value):
        self.value = value


def test_hash_object_hashes_pickled_bytes():
    obj = {"a": 1, "b": [1, 2, 3]}

    assert hash_object(obj) == hashlib.sha256(pickle.dumps(obj)).hexdigest()


def test_hash_object_distinguishes_objects():
    assert hash_object({"a": 1}) != hash_object({"a": 2})
    assert hash_object(_Settings(1)) != hash_object(_Settings(2))
    assert hash_object(_Settings(1)) == hash_object(_Settings(1))


def test_serialized_objects_with_different_state_do_not_collide():
    # objects in configs are serialized by their hash, which feeds the cache keys
    assert serialize_object(_Settings(1)) != serialize_object(_Settings(2))
    assert config_json_dumps({"setting": _Settings(1)}) != config_json_dumps({"setting": _Settings(2)})
