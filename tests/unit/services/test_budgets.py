import pytest

from mixhound.services.budgets import may_finish


@pytest.mark.parametrize(
    ("artists", "target", "searches", "expected"),
    [
        (["A", "B", "C"], 2, 5, True),
        (["A", "B"], 2, 5, False),
        (["A", "B", "C"], 2, 4, False),
        (["A", "B", "C"], 0, 5, False),
        (["Fogh Depot", "FOGH DEPOT", "Fogh-Depot", "B"], 2, 5, False),
        (["A", "B", "C", "D", "D"], 3, 5, True),
    ],
)
def test_may_finish_needs_plentiful_varied_and_searched_candidates(
    artists: list[str], target: int, searches: int, expected: bool
) -> None:
    assert may_finish(artists, target, searches, min_searches=5) is expected
