# %% [markdown]
# ## Unittests for HB method

# %%

import pandas as pd
import pytest

from vaskify.createdata import create_test_data
from vaskify.detect import Detect
from vaskify.detect import dataframe_supported
from vaskify.detect import hb_auto


# %%
def test_hb(detector_long: Detect) -> None:
    dt_controlled = detector_long.hb(y_var="turnover", time_var="time_period")

    assert any(dt_controlled.columns.isin(["flag_hb"])), "Flag variable created"
    expected_shape = 5
    assert dt_controlled.shape[0] == expected_shape, "Wide format returned as default"

    detector_long.change_logging_level("error")


def test_hb_outliers(detector_long: Detect) -> None:
    dt_controlled = detector_long.hb(
        y_var="turnover",
        time_var="time_period",
        output_scope="outliers",
    )
    expected_shape = 0
    assert dt_controlled.shape[0] == expected_shape, "Oulier format returned"


def test_hb_output(detector_long: Detect) -> None:
    dt_controlled = detector_long.hb(
        y_var="turnover",
        time_var="time_period",
        output_format="long",
    )
    expected_shape = 10
    assert dt_controlled.shape[0] == expected_shape, "Long format returned"


def test_hb_long_input_wide_output(detector_long: Detect) -> None:
    dt_controlled = detector_long.hb(
        y_var="turnover",
        time_var="time_period",
        output_format="wide",
    )

    expected_shape = 5, 11
    assert dt_controlled.shape == expected_shape, "Wide format returned as default"


def test_hb_wide_output(detector_wide: Detect) -> None:
    dt_controlled = detector_wide.hb(
        y_var=["turnover_2020", "turnover_2021"],
        output_format="wide",
    )

    expected_shape = 5, 11
    assert dt_controlled.shape == expected_shape, "Wide format returned as default"


def test_hb_flag(detector_long: Detect) -> None:
    dt_controlled = detector_long.hb(
        y_var="turnover",
        time_var="time_period",
        flag="outlier_indicator",
    )
    assert any(
        dt_controlled.columns.isin(["outlier_indicator"]),
    ), "Flag variable created"


def test_hb_strata_wide() -> None:
    dt = create_test_data(n=50, seed=10)
    dt2 = dt.loc[dt.time_period.isin(["2020-04", "2020-05"]), :]

    detect = Detect(dt2, id_nr="id_company")
    dt_controlled = detect.hb(
        y_var="turnover",
        time_var="time_period",
        strata_var="nace",
    )

    assert any(dt_controlled.columns.isin(["flag_hb"])), "Flag variable created"
    expected_shape = 50
    assert dt_controlled.shape[0] == expected_shape, "Wide format returned as default"


def test_hb_strata_outliers() -> None:
    dt = create_test_data(n=50, seed=10)
    dt2 = dt.loc[dt.time_period.isin(["2020-04", "2020-05"]), :]
    detect = Detect(dt2, id_nr="id_company")

    dt_controlled = detect.hb(
        y_var="turnover",
        strata_var="nace",
        time_var="time_period",
        output_scope="outliers",
    )
    expected_shape = 2
    assert dt_controlled.shape[0] == expected_shape, "Oulier format returned"


# ---------------------------------------------------------------------------
# hb_auto
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_format", ["wide", "long"])
@pytest.mark.parametrize("output_scope", ["all", "outliers"])
def test_hb_auto_long_matches_hb(long_data, output_format, output_scope) -> None:
    kwargs = {"output_format": output_format, "output_scope": output_scope}
    expected = Detect(long_data, id_nr="id_company").hb(
        y_var="turnover",
        time_var="time_period",
        **kwargs,
    )
    observed = hb_auto(long_data, "id_company", "turnover", "time_period", **kwargs)
    pd.testing.assert_frame_equal(observed, expected)


def test_hb_auto_wide_matches_hb(wide_data) -> None:
    y_var = ["turnover_2020", "turnover_2021"]
    expected = Detect(wide_data, id_nr="id_company").hb(y_var=y_var)
    observed = hb_auto(wide_data, "id_company", y_var, long=False)
    pd.testing.assert_frame_equal(observed, expected)


def test_hb_auto_strata_matches_hb() -> None:
    dt = create_test_data(n=50, seed=10)
    dt2 = dt.loc[dt.time_period.isin(["2020-04", "2020-05"]), :]
    expected = Detect(dt2, id_nr="id_company").hb(
        y_var="turnover",
        time_var="time_period",
        strata_var="nace",
    )
    observed = hb_auto(dt2, "id_company", "turnover", "time_period", strata_var="nace")
    pd.testing.assert_frame_equal(observed, expected)


def _expected_long(long_data) -> pd.DataFrame:
    return Detect(long_data, id_nr="id_company").hb(
        y_var="turnover",
        time_var="time_period",
    )


def test_hb_auto_list_of_period_dataframes(long_data) -> None:
    parts = [g for _, g in long_data.groupby("time_period")]
    observed = hb_auto(parts, "id_company", "turnover", "time_period")
    pd.testing.assert_frame_equal(observed, _expected_long(long_data), check_like=True)


def test_hb_auto_dict_keys_used_as_periods(long_data) -> None:
    parts = {
        period: g.drop(columns="time_period")
        for period, g in long_data.groupby("time_period")
    }
    observed = hb_auto(parts, "id_company", "turnover", "time_period")
    pd.testing.assert_frame_equal(observed, _expected_long(long_data), check_like=True)


def test_hb_auto_dict_of_columns(long_data) -> None:
    raw = long_data.to_dict(orient="list")
    observed = hb_auto(raw, "id_company", "turnover", "time_period")
    pd.testing.assert_frame_equal(observed, _expected_long(long_data))


def test_hb_auto_list_of_rows(long_data) -> None:
    raw = long_data.to_dict(orient="records")
    observed = hb_auto(raw, "id_company", "turnover", "time_period")
    pd.testing.assert_frame_equal(observed, _expected_long(long_data))


def test_hb_auto_unsupported_data_raises() -> None:
    with pytest.raises(ValueError, match="data must be"):
        hb_auto("not data", "id_company", "turnover", "time_period")


def test_hb_auto_polars_in_list_raises() -> None:
    parts = [_fake_frame("polars.dataframe.frame")] * 2
    with pytest.raises(ValueError, match="Polars"):
        hb_auto(parts, "id_company", "turnover", "time_period")


def test_hb_auto_wide_output_for_wide_input(wide_data) -> None:
    observed = hb_auto(
        wide_data,
        "id_company",
        ["turnover_2020", "turnover_2021"],
        long=False,
        output_format="long",
    )
    assert observed.shape == (5, 11), "Wide input always returns wide format"


def test_hb_auto_list_with_long_raises(long_data) -> None:
    with pytest.raises(ValueError, match="long=False"):
        hb_auto(long_data, "id_company", ["turnover_2020", "turnover_2021"], "time_period")


def test_hb_auto_long_without_time_var_raises(long_data) -> None:
    with pytest.raises(ValueError, match="time_var"):
        hb_auto(long_data, "id_company", "turnover", None)


def test_hb_auto_wide_with_string_raises(wide_data) -> None:
    with pytest.raises(ValueError, match="exactly two"):
        hb_auto(wide_data, "id_company", "turnover_2020", long=False)


def test_hb_auto_wide_wrong_length_raises(wide_data) -> None:
    with pytest.raises(ValueError, match="exactly two"):
        hb_auto(wide_data, "id_company", ["turnover_2020"], long=False)


def test_hb_auto_wide_with_time_var_raises(wide_data) -> None:
    with pytest.raises(ValueError, match="time_var"):
        hb_auto(
            wide_data,
            "id_company",
            ["turnover_2020", "turnover_2021"],
            "time_period",
            long=False,
        )


def test_hb_wrong_time_periods_raises(long_data) -> None:
    with pytest.raises(ValueError, match="time_periods"):
        hb_auto(
            long_data,
            "id_company",
            "turnover",
            "time_period",
            time_periods=["2020-01"],
        )


def test_hb_auto_no_positive_values_raises() -> None:
    dt = create_test_data(n=5, n_periods=2, freq="monthly", seed=42)
    dt["turnover"] = 0.0
    with pytest.raises(ValueError, match="greater than 0"):
        hb_auto(dt, "id_company", "turnover", "time_period")


def test_hb_more_than_two_periods_raises() -> None:
    dt = create_test_data(n=5, n_periods=3, freq="monthly", seed=42)
    with pytest.raises(ValueError, match="two periods"):
        hb_auto(dt, "id_company", "turnover", "time_period")


# ---------------------------------------------------------------------------
# dataframe_supported
# ---------------------------------------------------------------------------


def _fake_frame(module: str):
    return type("DataFrame", (), {"__module__": module})()


def test_dataframe_supported_pandas(long_data) -> None:
    assert dataframe_supported(long_data) == "pandas"


def test_dataframe_supported_not_dataframe_raises() -> None:
    with pytest.raises(ValueError, match="dict"):
        dataframe_supported({"a": [1, 2]})


def test_dataframe_supported_polars_not_supported_by_default() -> None:
    with pytest.raises(ValueError, match="Polars"):
        dataframe_supported(_fake_frame("polars.dataframe.frame"))


def test_dataframe_supported_polars_when_allowed() -> None:
    data = _fake_frame("polars.dataframe.frame")
    assert dataframe_supported(data, supported_types=("pandas", "polars")) == "polars"


def test_dataframe_supported_pyspark_when_allowed() -> None:
    data = _fake_frame("pyspark.sql.dataframe")
    assert dataframe_supported(data, supported_types=["pyspark"]) == "pyspark"


def test_dataframe_supported_unknown_type_name_raises(long_data) -> None:
    with pytest.raises(ValueError, match="spark"):
        dataframe_supported(long_data, supported_types=["spark"])
