"""Fast synthetic tests for the task-106 feature-vector cache.

Covers the context-scoped memo primitives in ``models._shared``
(``feature_vector_cache_scope`` / ``cached_feature_vector``), the
scope-reset and nesting rules, unhashable-key fallback, exception
non-caching, and the routing of the three public feature-vector
builders through the cache. Synthetic only — no ``data/`` reads.
"""

import numpy as np
import pandas as pd
import pytest

from models import _shared, conditional_logit_ban, conditional_logit_pick


def test_cached_feature_vector_outside_scope_calls_compute_each_time():
    # Outside any scope the helper is a pass-through: compute runs on
    # every call and the returned array is compute's own object (no
    # copy).
    calls = {"count": 0}
    returned = np.array([1.0, 2.0])

    def compute():
        """Count a compute call and return the shared test array."""
        calls["count"] += 1
        return returned

    tables = (pd.DataFrame({"a": [1]}),)
    first = _shared.cached_feature_vector("map", ("A",), tables, compute)
    second = _shared.cached_feature_vector("map", ("A",), tables, compute)
    assert calls["count"] == 2
    assert first is returned
    assert second is returned


def test_cached_feature_vector_inside_scope_computes_once_per_key():
    # Inside one scope three identical calls compute once and every
    # call returns an equal array.
    calls = {"count": 0}
    returned = np.array([1.0, 2.0, 3.0])

    def compute():
        """Count a compute call and return the test vector."""
        calls["count"] += 1
        return returned

    tables = (pd.DataFrame({"a": [1]}),)
    with _shared.feature_vector_cache_scope():
        first = _shared.cached_feature_vector("map", ("A",), tables, compute)
        second = _shared.cached_feature_vector("map", ("A",), tables, compute)
        third = _shared.cached_feature_vector("map", ("A",), tables, compute)
    assert calls["count"] == 1
    assert np.array_equal(first, second)
    assert np.array_equal(second, third)


def test_cached_feature_vector_returns_independent_copies():
    # Every in-scope call returns a copy: mutating the first result
    # leaves the cached array and the second result untouched, with
    # dtype and shape preserved.
    original = np.array([1.0, 2.0], dtype=np.float32)

    def compute():
        """Return the original float32 array for the copy test."""
        return original

    tables = (pd.DataFrame({"a": [1]}),)
    with _shared.feature_vector_cache_scope():
        first = _shared.cached_feature_vector("map", ("A",), tables, compute)
        first[0] = 99.0
        second = _shared.cached_feature_vector(
            "map", ("A",), tables, compute
        )
    assert second[0] == 1.0
    assert second.dtype == np.float32
    assert second.shape == (2,)


def test_cached_feature_vector_keys_on_table_identity_and_namespace():
    # Equal-content but distinct DataFrames are separate keys, and the
    # same scalar key under two namespaces is also separate.
    calls = {"count": 0}

    def compute():
        """Count computes for the identity/namespace keying test."""
        calls["count"] += 1
        return np.array([float(calls["count"])])

    first_tables = (pd.DataFrame({"a": [1]}),)
    second_tables = (pd.DataFrame({"a": [1]}),)
    with _shared.feature_vector_cache_scope():
        _shared.cached_feature_vector("map", ("A",), first_tables, compute)
        _shared.cached_feature_vector("map", ("A",), second_tables, compute)
        assert calls["count"] == 2
        _shared.cached_feature_vector("ban", ("A",), first_tables, compute)
        _shared.cached_feature_vector("pick", ("A",), first_tables, compute)
    assert calls["count"] == 4


def test_cached_feature_vector_unhashable_key_falls_back_to_compute():
    # A list-like scalar argument makes the key unhashable; the cache
    # is skipped (compute runs every time) and no TypeError escapes.
    calls = {"count": 0}

    def compute():
        """Count computes for the unhashable-key fallback test."""
        calls["count"] += 1
        return np.array([float(calls["count"])])

    tables = (pd.DataFrame({"a": [1]}),)
    with _shared.feature_vector_cache_scope():
        _shared.cached_feature_vector("map", (["x"],), tables, compute)
        _shared.cached_feature_vector("map", (["x"],), tables, compute)
    assert calls["count"] == 2


def test_cached_feature_vector_does_not_cache_exceptions():
    # A raising compute is never cached: the first call propagates
    # ValueError, the second computes and returns its value.
    calls = {"count": 0}

    def compute():
        """Raise on the first call and succeed on later calls."""
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("boom")
        return np.array([7.0])

    tables = (pd.DataFrame({"a": [1]}),)
    with _shared.feature_vector_cache_scope():
        with pytest.raises(ValueError, match="boom"):
            _shared.cached_feature_vector("map", ("A",), tables, compute)
        result = _shared.cached_feature_vector(
            "map", ("A",), tables, compute
        )
    assert calls["count"] == 2
    assert result[0] == 7.0


def test_feature_vector_cache_scope_resets_on_exit_and_on_exception():
    # After a normal exit and after an exception inside the with, the
    # ContextVar is reset to None and a later call recomputes.
    calls = {"count": 0}

    def compute():
        """Count computes for the scope-reset test."""
        calls["count"] += 1
        return np.array([float(calls["count"])])

    tables = (pd.DataFrame({"a": [1]}),)
    with _shared.feature_vector_cache_scope():
        _shared.cached_feature_vector("map", ("A",), tables, compute)
    assert _shared._FEATURE_VECTOR_CACHE.get() is None
    with (
        pytest.raises(ValueError, match="inside"),
        _shared.feature_vector_cache_scope(),
    ):
        _shared.cached_feature_vector("map", ("A",), tables, compute)
        raise ValueError("inside")
    assert _shared._FEATURE_VECTOR_CACHE.get() is None
    with _shared.feature_vector_cache_scope():
        _shared.cached_feature_vector("map", ("A",), tables, compute)
    assert calls["count"] == 3


def test_feature_vector_cache_scope_nested_reuses_outer_cache():
    # A nested scope shares the outer cache, and after the inner exit
    # the outer cache is still active (the next call is a hit).
    calls = {"count": 0}

    def compute():
        """Count computes for the nested-scope test."""
        calls["count"] += 1
        return np.array([float(calls["count"])])

    tables = (pd.DataFrame({"a": [1]}),)
    with _shared.feature_vector_cache_scope():
        _shared.cached_feature_vector("map", ("A",), tables, compute)
        with _shared.feature_vector_cache_scope():
            hit = _shared.cached_feature_vector(
                "map", ("A",), tables, compute
            )
        after = _shared.cached_feature_vector(
            "map", ("A",), tables, compute
        )
        assert _shared._FEATURE_VECTOR_CACHE.get() is not None
    assert calls["count"] == 1
    assert hit[0] == 1.0
    assert after[0] == 1.0


def test_build_feature_vector_routes_through_cache(monkeypatch):
    # The public map builder routes through cached_feature_vector: two
    # identical calls share one compute, while a different map_name or
    # region_offset_prior_sd computes again; outside a scope every call
    # computes.
    calls = {"count": 0}

    def counting_compute(*args, **kwargs):
        """Count map-builder computes and return a 13-vector."""
        calls["count"] += 1
        return np.arange(13, dtype=float)

    monkeypatch.setattr(
        _shared, "_compute_feature_vector", counting_compute
    )
    df = pd.DataFrame({"a": [1]})
    common = ("A", "B", "Bind", "2026-01-01")
    with _shared.feature_vector_cache_scope():
        _shared.build_feature_vector(*common, df, df, df)
        _shared.build_feature_vector(*common, df, df, df)
        assert calls["count"] == 1
        _shared.build_feature_vector("A", "B", "Ascent", "2026-01-01",
                                     df, df, df)
        assert calls["count"] == 2
        _shared.build_feature_vector(
            *common, df, df, df, region_offset_prior_sd=0.0
        )
        assert calls["count"] == 3
    _shared.build_feature_vector(*common, df, df, df)
    _shared.build_feature_vector(*common, df, df, df)
    assert calls["count"] == 5


def test_build_ban_feature_vector_routes_through_cache(monkeypatch):
    # The public ban builder routes through cached_feature_vector with
    # key (acting, opponent, map, date) and the two table identities.
    calls = {"count": 0}

    def counting_compute(*args, **kwargs):
        """Count ban-builder computes and return a 5-vector."""
        calls["count"] += 1
        return np.arange(5, dtype=float)

    monkeypatch.setattr(
        conditional_logit_ban,
        "_compute_ban_feature_vector",
        counting_compute,
    )
    df = pd.DataFrame({"a": [1]})
    common = ("A", "B", "Bind", "2026-01-01")
    with _shared.feature_vector_cache_scope():
        conditional_logit_ban.build_ban_feature_vector(
            *common, df, df
        )
        conditional_logit_ban.build_ban_feature_vector(
            *common, df, df
        )
        assert calls["count"] == 1
        conditional_logit_ban.build_ban_feature_vector(
            "A", "B", "Ascent", "2026-01-01", df, df
        )
        assert calls["count"] == 2
    conditional_logit_ban.build_ban_feature_vector(*common, df, df)
    assert calls["count"] == 3


def test_build_pick_feature_vector_routes_through_cache(monkeypatch):
    # The public pick builder routes through cached_feature_vector with
    # key (acting, opponent, map, date) and the two table identities.
    calls = {"count": 0}

    def counting_compute(*args, **kwargs):
        """Count pick-builder computes and return a 5-vector."""
        calls["count"] += 1
        return np.arange(5, dtype=float)

    monkeypatch.setattr(
        conditional_logit_pick,
        "_compute_pick_feature_vector",
        counting_compute,
    )
    df = pd.DataFrame({"a": [1]})
    common = ("A", "B", "Bind", "2026-01-01")
    with _shared.feature_vector_cache_scope():
        conditional_logit_pick.build_pick_feature_vector(
            *common, df, df
        )
        conditional_logit_pick.build_pick_feature_vector(
            *common, df, df
        )
        assert calls["count"] == 1
        conditional_logit_pick.build_pick_feature_vector(
            "A", "B", "Ascent", "2026-01-01", df, df
        )
        assert calls["count"] == 2
    conditional_logit_pick.build_pick_feature_vector(*common, df, df)
    assert calls["count"] == 3
