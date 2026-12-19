"""Provider tests. All responses are fixtured; nothing here touches the network."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from trailhead_worker.providers.base import ProviderError
from trailhead_worker.providers.open_meteo import OpenMeteoProvider, accumulate

from conftest import BASE, hours_ending


async def no_sleep(_seconds):
    return None


def provider_returning(
    payload, status: int = 200, now: datetime = BASE, **kwargs
) -> OpenMeteoProvider:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, json=payload)
    )
    return OpenMeteoProvider(
        httpx.AsyncClient(transport=transport),
        clock=lambda: now,
        sleep=no_sleep,
        **kwargs,
    )


def provider_from_handler(handler, now: datetime = BASE, **kwargs) -> OpenMeteoProvider:
    transport = httpx.MockTransport(handler)
    return OpenMeteoProvider(
        httpx.AsyncClient(transport=transport),
        clock=lambda: now,
        sleep=no_sleep,
        **kwargs,
    )


async def test_accumulates_24h_and_72h_windows_separately(open_meteo_payload):
    # 1 mm in each of the last 96 hours: the 24 h window sees 24, the 72 h sees 72.
    payload = open_meteo_payload(hours=96, precipitation=[1.0] * 96)
    reading = await provider_returning(payload).fetch(51.5, -1.2)

    assert reading.precipitation_mm_24h == 24.0
    assert reading.precipitation_mm_72h == 72.0


async def test_rain_older_than_the_window_is_excluded(open_meteo_payload):
    # 5 mm in the oldest hour only, which is 95 h back -- outside both windows.
    precipitation = [5.0] + [0.0] * 95
    payload = open_meteo_payload(hours=96, precipitation=precipitation)
    reading = await provider_returning(payload).fetch(51.5, -1.2)

    assert reading.precipitation_mm_24h == 0.0
    assert reading.precipitation_mm_72h == 0.0


async def test_the_24h_window_is_a_subset_of_the_72h_window(open_meteo_payload):
    # 2 mm 12 h ago, 10 mm 48 h ago. Only the first is inside 24 h; both are in 72 h.
    precipitation = [0.0] * 96
    precipitation[95 - 12] = 2.0
    precipitation[95 - 48] = 10.0
    payload = open_meteo_payload(hours=96, precipitation=precipitation)
    reading = await provider_returning(payload).fetch(51.5, -1.2)

    assert reading.precipitation_mm_24h == 2.0
    assert reading.precipitation_mm_72h == 12.0


async def test_snow_depth_is_converted_from_metres_to_centimetres(open_meteo_payload):
    """Open-Meteo reports metres; the contract wants cm. Getting this backwards
    turns 20 cm of snow into 0.2, which reads as a clear trail."""
    payload = open_meteo_payload(hours=96, snow_depth_m=[0.2] * 96)
    reading = await provider_returning(payload).fetch(51.5, -1.2)

    assert reading.snow_depth_cm == 20.0


async def test_forecast_hours_after_now_are_not_treated_as_observations(
    open_meteo_payload,
):
    """`/v1/forecast` fills the hours after the present with values, not nulls.

    Taking the last complete row would stamp the observation days in the
    future -- a 422 under contract section 3.2 -- and count rain that has not
    fallen.
    """
    past, ahead = 96, 72
    precipitation = [0.0] * past + [50.0] * ahead
    precipitation[past - 1] = 1.0
    payload = open_meteo_payload(
        hours=past + ahead,
        precipitation=precipitation,
        end=BASE + timedelta(hours=ahead),
    )
    reading = await provider_returning(payload, now=BASE).fetch(51.5, -1.2)

    assert reading.observed_at == BASE
    assert reading.precipitation_mm_24h == 1.0
    assert reading.precipitation_mm_72h == 1.0


async def test_the_current_hour_is_used_once_the_clock_has_reached_it(
    open_meteo_payload,
):
    payload = open_meteo_payload(hours=96, end=BASE + timedelta(hours=1))
    reading = await provider_returning(
        payload, now=BASE + timedelta(minutes=10)
    ).fetch(51.5, -1.2)

    assert reading.observed_at == BASE


async def test_an_incomplete_current_hour_falls_back_to_the_last_complete_one(
    open_meteo_payload,
):
    hours = 96
    precipitation = [0.0] * (hours - 3) + [50.0, None, None]
    temperature = [14.5] * (hours - 3) + [14.5, None, None]
    snow = [0.0] * (hours - 3) + [0.0, None, None]
    payload = open_meteo_payload(
        hours=hours,
        precipitation=precipitation,
        temperature=temperature,
        snow_depth_m=snow,
    )
    reading = await provider_returning(payload).fetch(51.5, -1.2)

    expected = datetime.fromisoformat(hours_ending(BASE, hours)[-3]).replace(
        tzinfo=timezone.utc
    )
    assert reading.observed_at == expected
    # The 50 mm at the last complete hour counts; the incomplete hours do not.
    assert reading.precipitation_mm_24h == 50.0


async def test_a_response_entirely_in_the_future_is_an_error(open_meteo_payload):
    payload = open_meteo_payload(hours=4, end=BASE + timedelta(hours=100))
    with pytest.raises(ProviderError):
        await provider_returning(payload, now=BASE).fetch(51.5, -1.2)


async def test_missing_hours_count_as_no_rain_rather_than_failing(open_meteo_payload):
    precipitation: list[float | None] = [1.0] * 96
    precipitation[95 - 5] = None
    payload = open_meteo_payload(hours=96, precipitation=precipitation)
    reading = await provider_returning(payload).fetch(51.5, -1.2)

    assert reading.precipitation_mm_24h == 23.0


async def test_http_error_becomes_a_provider_error(open_meteo_payload):
    provider = provider_returning({"error": True}, status=503, max_attempts=1)
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)


async def test_missing_fields_become_a_provider_error():
    provider = provider_returning({"hourly": {"time": ["2026-08-10T06:00"]}})
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)


async def test_empty_series_becomes_a_provider_error():
    payload = {
        "hourly": {
            "time": [],
            "precipitation": [],
            "temperature_2m": [],
            "snow_depth": [],
        }
    }
    with pytest.raises(ProviderError):
        await provider_returning(payload).fetch(51.5, -1.2)


async def test_a_response_with_no_complete_hour_is_an_error(open_meteo_payload):
    payload = open_meteo_payload(hours=4, temperature=[None] * 4)
    with pytest.raises(ProviderError):
        await provider_returning(payload).fetch(51.5, -1.2)


def test_accumulate_window_is_exclusive_at_the_start_inclusive_at_the_end():
    """A reading exactly 24 h old is outside the 24 h window; the current hour is in."""
    end = datetime(2026, 8, 10, 6, 0, tzinfo=timezone.utc)
    times = hours_ending(end, 25)
    precipitation = [7.0] + [0.0] * 23 + [3.0]

    assert accumulate(times, precipitation, 24, end) == 3.0


# -- N2 (contract section 10): the worker survives its provider -----------------
#
# Fixture tests only -- no live provider calls (Working Agreement section 6 /
# section 10). Each class the backlog names (timeout, 5xx, 429, malformed) gets
# its own test, both retried-then-recovers and retried-then-exhausted, plus the
# two "never retried" cases: a malformed payload, and a non-retryable 4xx.


async def test_a_timeout_is_retried_and_then_succeeds(open_meteo_payload):
    attempts = []
    payload = open_meteo_payload(hours=4)

    def handler(request):
        attempts.append(request)
        if len(attempts) < 3:
            raise httpx.ConnectTimeout("timed out", request=request)
        return httpx.Response(200, json=payload)

    provider = provider_from_handler(handler)
    reading = await provider.fetch(51.5, -1.2)

    assert len(attempts) == 3
    assert reading.temperature_c == 14.5


async def test_persistent_timeouts_exhaust_retries_and_raise_provider_error():
    attempts = []

    def handler(request):
        attempts.append(request)
        raise httpx.ConnectTimeout("timed out", request=request)

    provider = provider_from_handler(handler, max_attempts=3)
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)
    assert len(attempts) == 3


async def test_a_connection_error_is_retried_then_reported_as_a_provider_error():
    attempts = []

    def handler(request):
        attempts.append(request)
        raise httpx.ConnectError("refused", request=request)

    provider = provider_from_handler(handler, max_attempts=2)
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)
    assert len(attempts) == 2


async def test_a_5xx_is_retried_and_then_succeeds(open_meteo_payload):
    attempts = []
    payload = open_meteo_payload(hours=4)

    def handler(request):
        attempts.append(request)
        if len(attempts) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json=payload)

    provider = provider_from_handler(handler)
    reading = await provider.fetch(51.5, -1.2)

    assert len(attempts) == 3
    assert reading.temperature_c == 14.5


async def test_persistent_5xx_gives_up_after_max_attempts():
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(500)

    provider = provider_from_handler(handler, max_attempts=3)
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)
    assert len(attempts) == 3


async def test_a_429_is_retried_and_then_succeeds(open_meteo_payload):
    """Open-Meteo's rate limit. raise_for_status alone cannot tell a 429 from
    any other 4xx, so it must be classified before that generic path runs."""
    attempts = []
    payload = open_meteo_payload(hours=4)

    def handler(request):
        attempts.append(request)
        if len(attempts) < 2:
            return httpx.Response(429)
        return httpx.Response(200, json=payload)

    provider = provider_from_handler(handler)
    reading = await provider.fetch(51.5, -1.2)

    assert len(attempts) == 2
    assert reading.temperature_c == 14.5


async def test_persistent_429_gives_up_after_max_attempts():
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(429)

    provider = provider_from_handler(handler, max_attempts=3)
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)
    assert len(attempts) == 3


async def test_a_non_retryable_4xx_is_not_retried():
    """A 400/401/403/... means the request itself is wrong; asking again cannot help."""
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(400, json={"detail": "bad request"})

    provider = provider_from_handler(handler, max_attempts=4)
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)
    assert len(attempts) == 1, "retrying an identical bad request cannot help"


async def test_malformed_json_is_never_retried():
    """Bad JSON is what the provider already sent; retrying cannot change it."""
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(200, content=b"not json at all")

    provider = provider_from_handler(handler, max_attempts=4)
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)
    assert len(attempts) == 1, "the payload cannot change on a retry"


async def test_malformed_fields_are_never_retried():
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(200, json={"hourly": {"time": ["2026-08-10T06:00"]}})

    provider = provider_from_handler(handler, max_attempts=4)
    with pytest.raises(ProviderError):
        await provider.fetch(51.5, -1.2)
    assert len(attempts) == 1


async def test_a_cycle_in_which_the_provider_fully_recovers_after_retrying(
    open_meteo_payload,
):
    """Belt-and-braces: the retry path, exercised once through fetch_forecast too."""
    attempts = []
    payload = {
        "daily": {
            "time": [(BASE.date() + timedelta(days=1)).isoformat()],
            "precipitation_sum": [1.5],
            "precipitation_probability_max": [80],
            "temperature_2m_min": [9.0],
            "temperature_2m_max": [16.0],
            "snowfall_sum": [0.0],
        }
    }

    def handler(request):
        attempts.append(request)
        if len(attempts) < 2:
            return httpx.Response(502)
        return httpx.Response(200, json=payload)

    provider = provider_from_handler(handler)
    forecast = await provider.fetch_forecast(51.5, -1.2)

    assert len(attempts) == 2
    assert len(forecast.days) == 1


# -- contract section 9.2 / guarantee (w4): what the worker may send -----------

TODAY = BASE.date()  # the clock's day, 2026-08-10


def daily_payload(
    *,
    start: date = TODAY,
    days: int = 16,
    dates: list[str] | None = None,
    precipitation=None,
    probability=None,
    tmin=None,
    tmax=None,
    snowfall=None,
) -> dict:
    """An Open-Meteo daily block, defaulting to complete rows from `start`."""
    times = dates or [(start + timedelta(days=i)).isoformat() for i in range(days)]
    count = len(times)
    return {
        "daily": {
            "time": times,
            "precipitation_sum": (
                precipitation if precipitation is not None else [1.5] * count
            ),
            "precipitation_probability_max": (
                probability if probability is not None else [80] * count
            ),
            "temperature_2m_min": tmin if tmin is not None else [9.0] * count,
            "temperature_2m_max": tmax if tmax is not None else [16.0] * count,
            "snowfall_sum": snowfall if snowfall is not None else [0.0] * count,
        }
    }


async def test_the_forecast_starts_tomorrow_and_never_includes_today():
    """Contract 9.2: a date of today or earlier is 422, so it is never built."""
    payload = daily_payload(start=TODAY - timedelta(days=2), days=5)
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    assert [d.date for d in forecast.days] == [
        TODAY + timedelta(days=1),
        TODAY + timedelta(days=2),
    ]


async def test_an_incomplete_day_is_dropped_rather_than_sent():
    """The 16th row Open-Meteo returns is entirely null; a null day is unsendable."""
    days = 16
    snowfall = [0.0] * (days - 1) + [None]
    payload = daily_payload(days=days, snowfall=snowfall)
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    # 16 rows, minus today, minus the all-null last row: 14 days, not 15.
    assert len(forecast.days) == 14
    assert forecast.days[-1].date == TODAY + timedelta(days=14)


async def test_no_more_than_the_contract_maximum_is_sent():
    payload = daily_payload(days=25)
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    assert len(forecast.days) == 15, "contract 9.2 caps a forecast at 15 days"
    assert forecast.days[0].date == TODAY + timedelta(days=1)


async def test_a_duplicate_date_is_sent_only_once():
    tomorrow = (TODAY + timedelta(days=1)).isoformat()
    payload = daily_payload(dates=[tomorrow, tomorrow])
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    assert [d.date.isoformat() for d in forecast.days] == [tomorrow]


async def test_a_forecast_with_no_complete_future_day_is_a_provider_error():
    payload = daily_payload(start=TODAY - timedelta(days=3), days=4)
    with pytest.raises(ProviderError):
        await provider_returning(payload).fetch_forecast(51.5, -1.2)


async def test_a_forecast_response_missing_daily_fields_is_a_provider_error():
    with pytest.raises(ProviderError):
        await provider_returning({"daily": {"time": ["2026-08-11"]}}).fetch_forecast(
            51.5, -1.2
        )


async def test_retrieved_at_is_the_clock_not_a_provider_field():
    """Open-Meteo publishes no issue time, so the fetch instant is the ordering key."""
    now = BASE + timedelta(minutes=37)
    payload = daily_payload()
    forecast = await provider_returning(payload, now=now).fetch_forecast(51.5, -1.2)

    assert forecast.retrieved_at == now


async def test_each_day_carries_the_providers_values_in_the_contracts_fields():
    payload = daily_payload(
        days=2, precipitation=[99.0, 10.8], probability=[10, 100],
        tmin=[1.0, 11.0], tmax=[2.0, 13.4], snowfall=[0.0, 4.5],
    )
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    day = forecast.days[0]
    assert day.date == TODAY + timedelta(days=1)
    assert day.precipitation_mm == 10.8
    assert day.precipitation_probability_max_pct == 100
    assert day.temperature_min_c == 11.0
    assert day.temperature_max_c == 13.4
    assert day.snowfall_cm == 4.5


async def test_mismatched_daily_series_are_a_provider_error():
    payload = daily_payload(days=3)
    payload["daily"]["snowfall_sum"] = [0.0]
    with pytest.raises(ProviderError):
        await provider_returning(payload).fetch_forecast(51.5, -1.2)


async def test_a_negative_precipitation_total_is_dropped_not_sent(caplog):
    """The API refuses a negative measurement with a 422, which the worker would
    log as a (w4) violation -- and (w4) covers shape, not values. Drop it here."""
    payload = daily_payload(days=3, precipitation=[1.0, -5.0, 2.0])
    with caplog.at_level(logging.WARNING):
        forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    assert [d.date for d in forecast.days] == [TODAY + timedelta(days=2)]
    assert any("negative" in r.getMessage() for r in caplog.records)


async def test_a_probability_outside_0_to_100_is_dropped_not_sent():
    payload = daily_payload(days=3, probability=[80, 101, 80])
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    assert [d.date for d in forecast.days] == [TODAY + timedelta(days=2)]


async def test_a_negative_snowfall_total_is_dropped_not_sent():
    payload = daily_payload(days=3, snowfall=[0.0, -1.0, 0.0])
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    assert [d.date for d in forecast.days] == [TODAY + timedelta(days=2)]


async def test_a_sub_zero_temperature_is_kept_because_cold_is_not_a_bad_value():
    """The one thing this check must not do: discard winter.

    A negative measurement is wrong for rain and snowfall, and entirely ordinary
    for temperature -- these are exactly the days a walker wants to know about.
    """
    payload = daily_payload(days=2, tmin=[-11.0, -8.0], tmax=[-3.0, -1.5])
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    assert len(forecast.days) == 1
    assert forecast.days[0].temperature_min_c == -8.0
    assert forecast.days[0].temperature_max_c == -1.5


async def test_a_forecast_with_every_day_out_of_range_is_a_provider_error():
    payload = daily_payload(days=3, probability=[101, 101, 101])
    with pytest.raises(ProviderError):
        await provider_returning(payload).fetch_forecast(51.5, -1.2)


async def test_the_probability_is_an_integer_even_if_the_provider_sends_a_float():
    """The API's field is a strict integer 0-100; a float would be a 422.

    Open-Meteo sends integers today, but nothing in its response guarantees
    that, and the worker must not turn a provider quirk into a body the API
    refuses.
    """
    payload = daily_payload(days=2, probability=[80.0, 55.0])
    forecast = await provider_returning(payload).fetch_forecast(51.5, -1.2)

    value = forecast.days[0].precipitation_probability_max_pct
    assert value == 55
    assert isinstance(value, int)
