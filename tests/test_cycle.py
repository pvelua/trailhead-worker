"""Cycle-level behaviour: degradation, buffering, and the silent-idle alarms."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone

import pytest

from trailhead_worker.cycle import ObservationBuffer, PollingCycle
from trailhead_worker.api_client import Catalogue, ForecastOutcome, PostOutcome
from trailhead_worker.models import (
    Forecast,
    ForecastDay,
    Observation,
    Trail,
    TrailCondition,
    WeatherReading,
)
from trailhead_worker.providers.base import ProviderError

READING = WeatherReading(
    observed_at=datetime(2026, 8, 10, 6, 0, tzinfo=timezone.utc),
    precipitation_mm_24h=4.0,
    precipitation_mm_72h=22.0,
    temperature_c=14.5,
    snow_depth_cm=0.0,
)

DERIVED_AT = datetime(2026, 8, 10, 6, 0, 5, tzinfo=timezone.utc)


def a_forecast(retrieved_at=datetime(2026, 8, 10, 6, 5, tzinfo=timezone.utc)):
    return Forecast(
        retrieved_at=retrieved_at,
        days=(
            ForecastDay(
                date=date(2026, 8, 11),
                precipitation_mm=10.8,
                precipitation_probability_max_pct=100,
                temperature_min_c=11.0,
                temperature_max_c=13.4,
                snowfall_cm=0.0,
            ),
        ),
    )


FORECAST = a_forecast()


class FakeProvider:
    def __init__(
        self,
        reading=READING,
        error: Exception | None = None,
        forecasts=None,
        forecast_error: Exception | None = None,
    ):
        self.reading = reading
        self.error = error
        self.calls = []
        # A list, so a test can prove the next cycle fetched a FRESH forecast
        # rather than replaying one. The last entry repeats once exhausted.
        self.forecasts = list(forecasts) if forecasts else [FORECAST]
        self.forecast_error = forecast_error
        self.forecast_calls = []

    async def fetch(self, latitude, longitude):
        self.calls.append((latitude, longitude))
        if self.error:
            raise self.error
        return self.reading

    async def fetch_forecast(self, latitude, longitude):
        self.forecast_calls.append((latitude, longitude))
        if self.forecast_error:
            raise self.forecast_error
        return self.forecasts.pop(0) if len(self.forecasts) > 1 else self.forecasts[0]


class FakeClient:
    def __init__(self, trails, outcomes=None, malformed=None, forecast_outcomes=None):
        self._trails = trails
        self._outcomes = outcomes or {}
        self._forecast_outcomes = forecast_outcomes or {}
        self.malformed = malformed or []
        self.posts = []
        self.forecasts = []
        self.list_error: Exception | None = None

    async def list_trails(self):
        if self.list_error:
            raise self.list_error
        return Catalogue(trails=self._trails, malformed=self.malformed)

    async def post_observation(self, trail_id, observation):
        self.posts.append((trail_id, observation))
        outcome = self._outcomes.get(trail_id, PostOutcome.CREATED)
        return outcome(len(self.posts)) if callable(outcome) else outcome

    async def post_forecast(self, trail_id, forecast):
        self.forecasts.append((trail_id, forecast))
        outcome = self._forecast_outcomes.get(trail_id, ForecastOutcome.REPLACED)
        return outcome(len(self.forecasts)) if callable(outcome) else outcome


def trail(trail_id="t_a", *, lat=51.5, lon=-1.2, derived_at=None):
    return Trail(
        id=trail_id, name="A", surface="dirt", elevation_m=10,
        latitude=lat, longitude=lon,
        condition=TrailCondition(
            status="unknown" if derived_at is None else "good",
            derived_at=derived_at,
        ),
    )


async def test_a_healthy_cycle_posts_one_observation_per_trail():
    client = FakeClient([trail("t_a"), trail("t_b")])
    report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.posted == 2
    assert report.trails_seen == 2
    assert [tid for tid, _ in client.posts] == ["t_a", "t_b"]


async def test_a_provider_failure_on_one_trail_does_not_stop_the_others():
    class FlakyProvider(FakeProvider):
        async def fetch(self, latitude, longitude):
            self.calls.append((latitude, longitude))
            if len(self.calls) == 1:
                raise ProviderError("upstream down")
            return READING

    client = FakeClient([trail("t_a"), trail("t_b")])
    report = await PollingCycle(client, FlakyProvider()).run_once()

    assert report.provider_failures == 1
    assert report.posted == 1
    assert [tid for tid, _ in client.posts] == ["t_b"]


async def test_a_provider_outage_writes_nothing_rather_than_guessing():
    client = FakeClient([trail("t_a")])
    provider = FakeProvider(error=ProviderError("down"))
    report = await PollingCycle(client, provider).run_once()

    assert report.posted == 0
    assert client.posts == [], "the worker must never write a guess"


async def test_a_cycle_where_every_provider_call_fails_exits_cleanly_and_the_next_runs():
    """N2's done-when, stated literally: not one tolerant cycle, but that polling
    keeps going afterwards with no leftover state from the all-failing cycle."""
    client = FakeClient([trail("t_a"), trail("t_b"), trail("t_c")])
    provider = FakeProvider(error=ProviderError("upstream down"))
    cycle = PollingCycle(client, provider)

    first = await cycle.run_once()
    assert first.posted == 0
    assert first.provider_failures == 3
    assert client.posts == []

    # The provider recovers; the very next cycle must behave as if the first
    # never happened -- no trail stuck "skipped", no stale buffer, no raise.
    provider.error = None
    second = await cycle.run_once()

    assert second.posted == 3
    assert second.provider_failures == 0
    assert [tid for tid, _ in client.posts] == ["t_a", "t_b", "t_c"]


async def test_an_unknown_trail_is_skipped_and_the_cycle_continues():
    client = FakeClient(
        [trail("t_a"), trail("t_b")],
        outcomes={"t_a": PostOutcome.UNKNOWN_TRAIL},
    )
    report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.unknown_trails == 1
    assert report.posted == 1


async def test_failed_posts_are_buffered_and_retried_next_cycle():
    outcomes = {"t_a": PostOutcome.FAILED}
    client = FakeClient([trail("t_a")], outcomes=outcomes)
    buffer = ObservationBuffer()
    cycle = PollingCycle(client, FakeProvider(), buffer)

    first = await cycle.run_once()
    assert first.buffered == 1
    assert len(buffer) == 1

    # The API recovers; the buffered observation goes out before the new poll.
    outcomes["t_a"] = PostOutcome.CREATED
    second = await cycle.run_once()

    assert second.posted == 2, "the buffered observation plus this cycle's"
    assert len(buffer) == 0


async def test_a_buffered_reading_is_dropped_once_a_newer_one_has_landed():
    """A replay of an older reading is a write that can change nothing.

    Under contract section 4.1 (option B) the API ignores it for derivation.
    Before B, replaying it moved the trail's condition backwards onto stale
    weather and stamped it `stale: false` -- reproduced against a live API.
    """
    older = Observation.from_reading(
        WeatherReading(
            observed_at=datetime(2026, 8, 10, 20, 0, tzinfo=timezone.utc),
            precipitation_mm_24h=12.0,
            precipitation_mm_72h=40.0,
            temperature_c=9.0,
            snow_depth_cm=0.0,
        )
    )
    buffer = ObservationBuffer()
    buffer.add("t_a", older)

    client = FakeClient([trail("t_a")])
    cycle = PollingCycle(client, FakeProvider(), buffer)

    # READING is 06:00 on 2026-08-10; the buffered one is 20:00, so on the
    # first cycle the buffered reading is genuinely newer and must be posted.
    first = await cycle.run_once()
    assert first.superseded == 0
    assert [o.observed_at.hour for _, o in client.posts] == [20, 6]

    # Now 20:00 has landed. Re-buffer it and confirm the replay is dropped.
    buffer.add("t_a", older)
    client.posts.clear()
    second = await cycle.run_once()

    assert second.superseded == 1
    assert all(o.observed_at.hour != 20 for _, o in client.posts), (
        "the superseded reading must not be replayed"
    )


async def test_a_buffered_reading_newer_than_anything_landed_is_still_sent():
    client = FakeClient([trail("t_a")], outcomes={"t_a": PostOutcome.FAILED})
    buffer = ObservationBuffer()
    cycle = PollingCycle(client, FakeProvider(), buffer)

    await cycle.run_once()
    assert len(buffer) == 1, "a failed post is buffered"

    # Nothing has landed for this trail, so the retry must go out.
    client._outcomes = {}
    client.posts.clear()
    report = await cycle.run_once()

    assert report.superseded == 0
    assert report.posted == 2


async def test_the_buffer_is_bounded_so_an_outage_cannot_leak_memory():
    buffer = ObservationBuffer(limit=2)
    observation = Observation.from_reading(READING)
    for i in range(5):
        buffer.add(f"t_{i}", observation)

    assert len(buffer) == 2
    assert [tid for tid, _ in buffer.drain()] == ["t_3", "t_4"]


async def test_a_missing_ingest_endpoint_is_flagged_not_silently_skipped():
    client = FakeClient(
        [trail("t_a"), trail("t_b")],
        outcomes={
            "t_a": PostOutcome.NO_SUCH_ENDPOINT,
            "t_b": PostOutcome.NO_SUCH_ENDPOINT,
        },
    )
    report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.endpoint_missing is True
    assert report.wrote_nothing is True
    assert report.buffered == 2, "observations are kept for when ingest lands"


async def test_trails_without_coordinates_are_counted_and_reported():
    """A contract section 1 violation: a trail listed with no lat/lon."""
    client = FakeClient([trail("t_a", lat=None, lon=None)])
    provider = FakeProvider()
    report = await PollingCycle(client, provider).run_once()

    assert report.missing_coordinates == 1
    assert provider.calls == [], "no weather call is possible without a point"
    assert report.wrote_nothing is True
    assert any("latitude/longitude" in f for f in report.failures)


async def test_a_cycle_that_wrote_nothing_logs_an_error(caplog):
    client = FakeClient([trail("t_a", lat=None, lon=None)])
    with caplog.at_level(logging.ERROR):
        await PollingCycle(client, FakeProvider()).run_once()

    assert any("wrote nothing" in r.message for r in caplog.records)


async def test_an_unreachable_api_degrades_instead_of_raising():
    client = FakeClient([trail("t_a")])
    client.list_error = RuntimeError("connection refused")
    report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.trails_seen == 0
    assert report.failures
    assert report.wrote_nothing is False, "no trails seen is not a silent-idle cycle"


# -- contract section 10 (2026-09-15): guarantees (w1) and (w2) ---------------


async def test_a_malformed_catalogue_element_is_reported_and_the_rest_are_polled(
    caplog,
):
    problem = "catalogue element 0 is malformed and was skipped: it has no id"
    client = FakeClient([trail("t_b")], malformed=[problem])
    with caplog.at_level(logging.ERROR):
        report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.malformed_trails == 1
    assert report.posted == 1
    assert problem in report.failures
    assert any(problem in r.message for r in caplog.records)


async def test_a_trail_first_seen_this_cycle_does_not_raise_the_alarm():
    client = FakeClient([trail("t_a")])
    report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.unobserved == [], "it has not had a full cycle yet"


async def test_a_trail_still_underived_a_cycle_after_first_sight_is_an_error(caplog):
    client = FakeClient([trail("t_a")], outcomes={"t_a": PostOutcome.REJECTED})
    cycle = PollingCycle(client, FakeProvider())
    await cycle.run_once()

    with caplog.at_level(logging.ERROR):
        report = await cycle.run_once()

    assert report.unobserved == ["t_a"]
    errors = [r.message for r in caplog.records if r.levelno == logging.ERROR]
    assert any("t_a" in m and "rejected as malformed (422)" in m for m in errors), (
        "the alarm names the trail and the worker's last outcome for it"
    )


async def test_the_underived_alarm_repeats_every_cycle_until_it_clears():
    client = FakeClient([trail("t_a")])
    cycle = PollingCycle(client, FakeProvider())
    await cycle.run_once()

    assert (await cycle.run_once()).unobserved == ["t_a"]
    assert (await cycle.run_once()).unobserved == ["t_a"]

    client._trails = [trail("t_a", derived_at=DERIVED_AT)]
    assert (await cycle.run_once()).unobserved == []


async def test_a_derived_trail_never_raises_the_alarm():
    client = FakeClient([trail("t_a", derived_at=DERIVED_AT)])
    cycle = PollingCycle(client, FakeProvider())
    await cycle.run_once()

    assert (await cycle.run_once()).unobserved == []


async def test_a_trail_created_mid_run_gets_a_full_cycle_before_the_alarm():
    """The v2 case: a trail created through the API, picked up by the worker unaided."""
    client = FakeClient([trail("t_a", derived_at=DERIVED_AT)])
    cycle = PollingCycle(client, FakeProvider())
    await cycle.run_once()

    client._trails = [trail("t_a", derived_at=DERIVED_AT), trail("t_new")]
    appeared = await cycle.run_once()
    assert appeared.unobserved == []
    assert ("t_new", Observation.from_reading(READING)) in client.posts, (
        "a newly listed trail is polled in the cycle that first sees it"
    )

    assert (await cycle.run_once()).unobserved == ["t_new"], (
        "still underived a full cycle later: the API never reflected the post"
    )


async def test_a_failed_listing_does_not_count_as_a_cycle_of_sight():
    client = FakeClient([trail("t_a")])
    cycle = PollingCycle(client, FakeProvider())
    await cycle.run_once()

    client.list_error = RuntimeError("connection refused")
    await cycle.run_once()
    client.list_error = None

    assert (await cycle.run_once()).unobserved == ["t_a"]


async def test_a_restart_delays_the_alarm_rather_than_raising_it_early():
    trails = [trail("t_a")]
    restarted = PollingCycle(FakeClient(trails), FakeProvider())

    assert (await restarted.run_once()).unobserved == []


# -- contract section 9.2 and guarantee (w3): the forecast surface -------------


async def test_each_trail_gets_a_forecast_alongside_its_observation():
    client = FakeClient([trail("t_a"), trail("t_b")])
    report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.forecasts_replaced == 2
    assert [tid for tid, _ in client.forecasts] == ["t_a", "t_b"]
    assert report.posted == 2, "observations still go out as before"


async def test_a_failed_forecast_is_never_buffered_or_replayed():
    """Guarantee (w3): drop it, and send a freshly fetched one next cycle.

    Replaying an old forecast body a cycle later could only move a trail's
    forecast backwards, since `retrieved_at` orders whole-body replacements.
    """
    fresher = a_forecast(datetime(2026, 8, 10, 7, 5, tzinfo=timezone.utc))
    provider = FakeProvider(forecasts=[FORECAST, fresher])
    client = FakeClient(
        [trail("t_a")], forecast_outcomes={"t_a": ForecastOutcome.FAILED}
    )
    buffer = ObservationBuffer()
    cycle = PollingCycle(client, provider, buffer)

    first = await cycle.run_once()
    assert first.forecast_failures == 1
    assert len(buffer) == 0, "the observation buffer never holds a forecast"

    client._forecast_outcomes = {}
    second = await cycle.run_once()

    assert second.forecasts_replaced == 1
    assert len(provider.forecast_calls) == 2, "the next cycle fetches a fresh one"
    assert client.forecasts[-1][1] is fresher, "the retry sends the fresh forecast"
    assert client.forecasts[-1][1].retrieved_at > FORECAST.retrieved_at


async def test_a_forecast_provider_failure_does_not_stop_the_observation():
    provider = FakeProvider(forecast_error=ProviderError("daily series unusable"))
    client = FakeClient([trail("t_a")])
    report = await PollingCycle(client, provider).run_once()

    assert report.forecast_failures == 1
    assert report.posted == 1, "the observation is independent of the forecast"
    assert client.forecasts == []
    assert any("forecast" in f for f in report.failures)


async def test_a_rejected_forecast_is_counted_as_a_failure():
    """A 422 means the worker built a body (w4) forbids -- a worker bug."""
    client = FakeClient(
        [trail("t_a")], forecast_outcomes={"t_a": ForecastOutcome.REJECTED}
    )
    report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.forecast_failures == 1
    assert report.forecasts_replaced == 0
    assert any("rejected" in f for f in report.failures)


async def test_a_not_newer_forecast_is_not_a_failure():
    """Contract 9.2: a 200 means stored and unchanged, which is a healthy answer."""
    client = FakeClient(
        [trail("t_a")], forecast_outcomes={"t_a": ForecastOutcome.NOT_NEWER}
    )
    report = await PollingCycle(client, FakeProvider()).run_once()

    assert report.forecasts_not_newer == 1
    assert report.forecast_failures == 0
    assert report.failures == []


async def test_a_trail_without_coordinates_gets_no_forecast_call_either():
    provider = FakeProvider()
    client = FakeClient([trail("t_a", lat=None, lon=None)])
    await PollingCycle(client, provider).run_once()

    assert provider.forecast_calls == []
    assert client.forecasts == []
