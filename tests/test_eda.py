import polars as pl
import pytest

from recsys.eda import weighted_ecdf


def test_ecdf_counts_each_user_once_and_combines_equal_values():
    frame = pl.DataFrame({"items": [1, 2, 2, 4], "events": [1, 1, 2, 0]})
    result = weighted_ecdf(frame, "items")
    assert result["value"].to_list() == [1, 2, 4]
    assert result["fraction"].to_list() == pytest.approx([0.25, 0.75, 1])


def test_event_weight_changes_population_and_ignores_zero_weights():
    frame = pl.DataFrame({"items": [1, 2, 2, 4], "events": [1, 1, 2, 0]})
    result = weighted_ecdf(frame, "items", "events")
    assert result["value"].to_list() == [1, 2]
    assert result["fraction"].to_list() == pytest.approx([0.25, 1])


@pytest.mark.parametrize("weights", [[-1, 2], [0, 0], [1, None], [1, float("inf")]])
def test_invalid_ecdf_weights_fail_explicitly(weights):
    with pytest.raises(ValueError):
        weighted_ecdf(
            pl.DataFrame(
                {"items": [1, 2], "events": weights}, schema_overrides={"events": pl.Float64}
            ),
            "items",
            "events",
        )
