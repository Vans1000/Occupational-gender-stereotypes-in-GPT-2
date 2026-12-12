"""The unedited-model cache key (src/lib/cache.py)."""
import numpy as np

from src.lib.cache import fingerprint


def h(x):
    return fingerprint(x).hexdigest()


def test_same_input_same_key():
    assert h([np.arange(5), "a", {"b": 1}]) == h([np.arange(5), "a", {"b": 1}])


def test_any_change_changes_key():
    base = h([np.arange(5), "a", {"b": 1}])
    assert base != h([np.arange(6), "a", {"b": 1}])
    assert base != h([np.arange(5, dtype=np.int32), "a", {"b": 1}])
    assert base != h([np.arange(5), "b", {"b": 1}])
    assert base != h([np.arange(5), "a", {"b": 2}])
    assert h([1, 2]) != h([[1, 2]])


def test_callables_ignored():
    assert h([1, len]) == h([1, print])


def test_dict_order_irrelevant():
    assert h({"a": 1, "b": 2}) == h({"b": 2, "a": 1})
