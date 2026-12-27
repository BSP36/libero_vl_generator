"""Shared minimal answer_styles API: loading, variants, forced styles, availability filtering, canonical draw."""
import json
import random

import pytest

from libero_vl_generator.common import answer_styles as A


@pytest.fixture
def pool(tmp_path):
    d = {"qtype": "t", "placeholders": ["x", "b", "support"],
         "styles": {"sentence": {"yes": ["Yes."], "no": ["No.", "No, it is not."]}, "short": {"yes": ["Yes."], "no": ["No."]},
                    "explain": {"no": ["No. The {x} is on the {support}."]}},
         "weights": {"explain": 60}}
    (tmp_path / "t.json").write_text(json.dumps(d))
    A.reset_cache(tmp_path)
    yield
    A.reset_cache(A.Path(__file__).resolve().parents[1] / "prompts" / "answers")


def test_canonical_and_variants(pool):
    assert A.choose("t", None, "no", None) == ("sentence", 0, "No.")
    assert A.templates("t", None, "no", "explain") == ["No. The {x} is on the {support}."]
    assert A.templates("t", None, "yes", "explain") == []
    assert A.choose("t", None, "yes", random.Random(1), forced="explain")[0] in ("sentence", "short")


def test_availability_and_forced(pool):
    r = random.Random(0)
    assert all(A.choose("t", None, "no", r, available={"x"})[0] != "explain" for _ in range(30))
    st, i, t = A.choose("t", None, "no", random.Random(2), forced="explain", available={"x", "support"})
    assert (st, i) == ("explain", 0) and A.render(t, {"x": "bowl", "support": "table"}) == "No. The bowl is on the table."
    assert A.answer_id("t", "atom_put", st, i) == "t:atom_put:explain:0"


def test_missing_pool_is_canonical_only(tmp_path):
    A.reset_cache(tmp_path)
    with pytest.warns(UserWarning):
        assert A.choose("nothing", None, None, random.Random(0)) is None
    A.reset_cache(A.Path(__file__).resolve().parents[1] / "prompts" / "answers")
