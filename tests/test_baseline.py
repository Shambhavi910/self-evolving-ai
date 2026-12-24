import pytest

from src.baseline.data import assign, families
from src.baseline.grading import grade_code, grade_math


@pytest.mark.parametrize("text,gold,truncated,expected", [
    (r"<think>5</think> \boxed{1,200}", "1200", False, True),
    ("<think> maybe 7", "7", True, False),
    ("she has 5, then 5-2 = 3. Now we add", "3", True, False),
    (r"\boxed{\frac{1}{2}}", "2", False, False),
    ("options 1,8", "18", False, False),
    (r"\boxed{18} no, \boxed{x = 5}", "18", False, False),
])
def test_math(text, gold, truncated, expected):
    assert grade_math(text, gold, truncated)[0] is expected


def test_code():
    assert grade_code("```py\ndef f(): return 1\n```", "assert f() == 1")[0]
    assert not grade_code("```python\nimport sys\nsys.exit(0)\n```", "assert False")[0]


def test_paraphrases_stay_together():
    items = [{"id": "a", "text": "Tom has 3 red apples and buys 4 more today"},
             {"id": "b", "text": "Tom has 9 red apples and buys 2 more today"},
             {"id": "c", "text": "Write a function that reverses a linked list"}]
    fams = sorted(sorted(f) for f in families(items))
    assert fams == [["a", "b"], ["c"]]
    assert assign(fams[0]) == assign(fams[0][::-1])
