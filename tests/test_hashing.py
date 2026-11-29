"""Canonicalization and argument hashing (unit)."""

from __future__ import annotations

import pytest

from axiom.compatibility import canonicalize_args, compute_arg_hash

H = compute_arg_hash


def test_hash_is_stable_across_key_order_case_whitespace_url_and_date_formatting():
    a = {"site": "https://www.FAA.gov/", "location": "  Boca   Chica ", "date": "December 4, 2026", "n": 3}
    b = {"n": 3, "date": "2026-12-04", "location": "boca chica", "site": "faa.gov"}
    assert H(a, ["site", "location", "date"]) == H(b, ["site", "location", "date"])
    assert H(a, ["*"]) == H(b, ["*"])
    assert H(a) != H(b), "formatting differences must not be folded unless the arg opts in"


def test_hash_is_stable_for_nested_dicts_and_lists():
    a = {"filter": {"b": [1, {"Name": "X ", "date": "Dec 4 2026"}], "a": None}}
    b = {"filter": {"a": None, "b": [1, {"Name": "x", "date": "2026-12-04"}]}}
    assert H(a, ["filter"]) == H(b, ["filter"])
    assert H({"f": {"b": 1, "a": [1, 2]}}) == H({"f": {"a": [1, 2], "b": 1}})


@pytest.mark.parametrize(
    "a,b",
    [
        ({"date": "2026-12-04"}, {"date": "2026-12-05"}),
        ({"location": "Boca Chica"}, {"location": "Starbase"}),
        ({"id": "ch_12345"}, {"id": "ch_99999"}),
        ({"n": 1}, {"n": 2}),
        ({"n": 1.5}, {"n": 1.25}),
        ({"flag": True}, {"flag": False}),
        ({"x": None}, {}),
        ({"x": None}, {"x": "none"}),
        ({"x": True}, {"x": 1}),
        ({"x": [1, 2]}, {"x": [2, 1]}),
        ({"x": {"a": 1}}, {"x": {"a": 1, "b": 2}}),
        ({"x": "1"}, {"x": 1}),
        ({"site": "faa.gov"}, {"site": "faa.gov.evil.com"}),
        ({"big": 2**60}, {"big": 2**60 + 1}),
    ],
)
def test_hash_differs_for_any_real_value_change(a, b):
    assert H(a) != H(b)
    assert H(a, ["*"]) != H(b, ["*"])


def test_hash_handles_none_bools_numbers_and_empty_args():
    assert H({}) == H({})
    assert H({"a": None, "b": True, "c": 0, "d": 1.0}) == H({"d": 1, "c": 0.0, "b": True, "a": None})
    assert len(H({})) == 64


def test_large_integers_are_kept_exact():
    assert canonicalize_args({"id": 1234567890123456789})["id"] == 1234567890123456789


def test_normalization_applies_only_to_opted_in_args():
    assert H({"path": "/A  B"}) != H({"path": "/a b"})
    assert H({"path": "/a", "loc": "X"}, ["loc"]) == H({"path": "/a", "loc": "x"}, ["loc"])
    assert H({"path": "/A", "loc": "x"}, ["loc"]) != H({"path": "/a", "loc": "x"}, ["loc"])


@pytest.mark.parametrize("text", ["Jan 5", "December 2026", "2026", "the 5th"])
def test_incomplete_dates_are_not_completed_from_todays_date(text):
    import datetime as dt

    today = dt.date.today()
    for full in (today.isoformat(), f"{today.year}-01-05", f"{today.year}-12-{today.day:02d}", "2026-01-01"):
        assert H({"date": text}, ["date"]) != H({"date": full}, ["date"])


def test_distinct_small_floats_do_not_collide():
    assert H({"eps": 1e-10}) != H({"eps": 4e-10})


def test_case_sensitive_ids_do_not_collide_by_default():
    assert H({"sha": "AbCdEf"}) != H({"sha": "abcdef"})


def test_month_only_date_differs_from_any_specific_day():
    import datetime as dt

    today = dt.date.today()
    assert H({"date": today.strftime("%B %Y")}, ["date"]) != H({"date": today.isoformat()}, ["date"])
