import pytest

from macreduce.ane.policy import resolve_ane_compress


def test_explicit_compress_is_unchanged():
    assert resolve_ane_compress(None) is None
    assert resolve_ane_compress("int4") == "int4"
    assert resolve_ane_compress("int8") == "int8"


def test_auto_picks_int8_when_the_family_streams_it(monkeypatch):
    aneforge = pytest.importorskip("aneforge")

    class Targets:
        @staticmethod
        def detect_family():
            return 16

        @staticmethod
        def native_streams(_family):
            return frozenset({"int4", "int8", "sparse", "blockwise"})

    monkeypatch.setattr(aneforge, "_targets", Targets)
    assert resolve_ane_compress("auto") == "int8"


def test_auto_picks_int4_on_a13_streams(monkeypatch):
    aneforge = pytest.importorskip("aneforge")

    class Targets:
        @staticmethod
        def detect_family():
            return 13

        @staticmethod
        def native_streams(_family):
            return frozenset({"int4", "sparse"})

    monkeypatch.setattr(aneforge, "_targets", Targets)
    assert resolve_ane_compress("auto") == "int4"
