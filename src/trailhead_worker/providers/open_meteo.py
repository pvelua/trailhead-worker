"""Open-Meteo adapter.

Chosen because it needs no API key, which keeps the worker deployable without
secret handling. The choice is worker-private and reversible: nothing outside
this module knows the provider's name or its field spellings.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import date as date_type, datetime, timedelta, timezone

import httpx

from trailhead_worker.models import (
    MAX_FORECAST_DAYS,
    Forecast,
    ForecastDay,
    WeatherReading,
)
from trailhead_worker.providers.base import ProviderError

logger = logging.getLogger(__name__)

ENDPOINT = "https://api.open-meteo.com/v1/forecast"

# 72 h of history, plus the current hour. Open-Meteo counts `past_days` in whole
# days, so 4 covers a 72 h window regardless of what time of day we ask.
PAST_DAYS = 4

# The daily variables that map onto contract section 9.2's day, and nothing else.
FORECAST_DAILY = (
    "precipitation_sum,precipitation_probability_max,"
    "temperature_2m_max,temperature_2m_min,snowfall_sum"
)

# Ask for the provider's maximum and keep what survives the section 9.2 rules.
# Measured 2026-09-17: 16 rows come back starting with today, the last is
# entirely null, and today is excluded -- so 14 days is the usual yield, not 15.
FORECAST_DAYS_REQUESTED = 16

# N2 (contract section 10): a provider timeout, 5xx or 429 is retried with
# bounded backoff before it becomes a ProviderError, the same shape
# TrailheadClient already uses for the ingest path. A malformed payload is
# never retried -- see `_get` for why.
DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_BACKOFF_BASE_SECONDS = 1.0


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_hour(stamp: str) -> datetime:
    """Open-Meteo emits `2026-08-10T06:00` with no zone; with timezone=UTC it is UTC."""
    return datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)


def accumulate(
    times: list[str],
    precipitation: list[float | None],
    hours: int,
    now: datetime,
) -> float:
    """Sum precipitation over the `hours` ending at `now`, inclusive.

    Nulls are treated as zero rather than as a reason to fail: providers leave
    gaps in recent hours routinely, and a missing hour is far more likely to
    mean "no rain recorded" than "this whole reading is void".
    """
    window_start = now - timedelta(hours=hours)
    total = 0.0
    for stamp, value in zip(times, precipitation):
        if value is None:
            continue
        moment = _parse_hour(stamp)
        if window_start < moment <= now:
            total += value
    return round(total, 2)


def _unusable(precipitation: float, probability: int, snowfall: float) -> str | None:
    """Why this day's values cannot be sent, or None if they can.

    Contract guarantee (w4) constrains a forecast's SHAPE -- completeness, count,
    uniqueness, dates -- and says nothing about the RANGE of the numbers inside
    it. The API rejects a negative measurement or a probability outside 0-100
    with a 422, which the worker would then log as a (w4) violation: the right
    alarm with the wrong explanation, since (w4) does not cover values. So a
    number the API would refuse is dropped here instead, at the point the
    provider's data enters the worker.

    TEMPERATURE IS DELIBERATELY EXEMT FROM "negative is wrong": a sub-zero
    reading is ordinary weather in the places this serves, not a bad
    measurement, and rejecting it would discard exactly the days a walker most
    wants to know about.
    """
    if precipitation < 0:
        return f"precipitation_sum {precipitation} is negative"
    if snowfall < 0:
        return f"snowfall_sum {snowfall} is negative"
    if not 0 <= probability <= 100:
        return f"precipitation_probability_max {probability} is outside 0-100"
    return None


def _latest_complete_hour(
    times: list[str], series: list[list[float | None]], now: datetime
) -> int:
    """Index of the most recent hour at or before `now` where every series has a value.

    `/v1/forecast` returns 168 forecast hours from 0:00 today, and those hours
    carry model values, not nulls. The last complete row is therefore days
    ahead of the present, and contract section 3.2 rejects an `observed_at`
    more than 5 minutes in the future with a 422 -- every post would be refused
    and no trail would ever be derived. The clock decides where the present is,
    not the shape of the data.
    """
    for index in reversed(range(len(times))):
        if _parse_hour(times[index]) > now:
            continue
        if all(s[index] is not None for s in series):
            return index
    raise ProviderError(
        f"no hour at or before {now.isoformat()} has a complete set of readings"
    )


class OpenMeteoProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        endpoint: str = ENDPOINT,
        clock: Callable[[], datetime] = _utc_now,
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        sleep=asyncio.sleep,
    ) -> None:
        self._client = client
        self._endpoint = endpoint
        self._clock = clock
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base_seconds
        self._sleep = sleep

    async def fetch(self, latitude: float, longitude: float) -> WeatherReading:
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": "precipitation,temperature_2m,snow_depth",
            "past_days": PAST_DAYS,
            "timezone": "UTC",
        }
        payload = await self._get(params, what="observation")
        return self._to_reading(payload, self._clock())

    async def fetch_forecast(self, latitude: float, longitude: float) -> Forecast:
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "daily": FORECAST_DAILY,
            "forecast_days": FORECAST_DAYS_REQUESTED,
            "past_days": 0,
            "timezone": "UTC",
        }
        payload = await self._get(params, what="forecast")
        return self._to_forecast(payload, self._clock())

    async def _get(self, params: dict, *, what: str) -> dict:
        """GET the endpoint, retrying a transient failure with bounded backoff.

        N2 (contract section 10): a timeout, a dropped connection, a 5xx or a
        429 is Open-Meteo being transiently unavailable, not a reason to give
        up on this trail for the whole poll interval -- so each is retried up
        to `max_attempts` times before becoming a `ProviderError`.

        A malformed payload is different in kind and is never retried: bad
        JSON, or a response missing the fields this adapter needs, is what the
        provider actually sent, and asking again cannot change that. Raising
        immediately here is what `_to_reading` / `_to_forecast` already assume
        -- they interpret a shape that arrived, not one in flight.
        """
        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await self._client.get(self._endpoint, params=params)
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt == self._max_attempts:
                    logger.warning(
                        "open-meteo %s request failed after %d attempts: %s",
                        what,
                        attempt,
                        exc,
                    )
                    raise ProviderError(
                        f"open-meteo {what} request failed: {exc}"
                    ) from exc
                await self._backoff(attempt)
                continue

            if response.status_code == 429 or 500 <= response.status_code < 600:
                last_exc = None
                if attempt == self._max_attempts:
                    logger.warning(
                        "open-meteo %s request still answering %s after %d attempts",
                        what,
                        response.status_code,
                        attempt,
                    )
                    raise ProviderError(
                        f"open-meteo {what} request failed: "
                        f"HTTP {response.status_code} after {attempt} attempts"
                    )
                await self._backoff(attempt)
                continue

            try:
                response.raise_for_status()
            except httpx.HTTPError as exc:
                # Any other 4xx: the request itself is wrong (bad coordinates,
                # bad params). Retrying an identical request cannot help.
                raise ProviderError(f"open-meteo {what} request failed: {exc}") from exc

            try:
                return response.json()
            except ValueError as exc:
                # Malformed payload: never retried (see docstring above).
                raise ProviderError(
                    f"open-meteo returned invalid JSON for the {what}: {exc}"
                ) from exc

        # Unreachable in practice -- every branch above either returns or raises
        # on the final attempt -- but keeps the method honestly typed.
        raise ProviderError(f"open-meteo {what} request failed: {last_exc}")

    async def _backoff(self, attempt: int) -> None:
        await self._sleep(self._backoff_base * (2 ** (attempt - 1)))

    @staticmethod
    def _to_forecast(payload: dict, now: datetime) -> Forecast:
        """Build a forecast the API will accept, or raise.

        Guarantee (w4), contract section 10: the worker sends only complete
        days, at most MAX_FORECAST_DAYS, with unique UTC dates, none of them
        today or earlier. Every rule is applied here, at the point the data
        enters the worker, so a body the API would answer 422 is never built.
        The all-null last row is the reason the completeness check exists.
        """
        try:
            daily = payload["daily"]
            series = (
                daily["time"],
                daily["precipitation_sum"],
                daily["precipitation_probability_max"],
                daily["temperature_2m_min"],
                daily["temperature_2m_max"],
                daily["snowfall_sum"],
            )
        except (KeyError, TypeError) as exc:
            raise ProviderError(
                f"open-meteo forecast response missing fields: {exc}"
            ) from exc

        stamps = series[0]
        if not stamps:
            raise ProviderError("open-meteo returned an empty daily series")
        if any(len(s) != len(stamps) for s in series):
            raise ProviderError("open-meteo daily series have mismatched lengths")

        today = now.astimezone(timezone.utc).date()
        days: list[ForecastDay] = []
        seen: set[date_type] = set()
        for index, stamp in enumerate(stamps):
            values = [s[index] for s in series[1:]]
            if any(value is None for value in values):
                continue
            try:
                day = date_type.fromisoformat(stamp)
            except (TypeError, ValueError) as exc:
                raise ProviderError(f"open-meteo daily date {stamp!r}: {exc}") from exc
            if day <= today or day in seen:
                continue
            try:
                precipitation = float(values[0])
                probability = int(values[1])
                minimum, maximum = float(values[2]), float(values[3])
                snowfall = float(values[4])
            except (TypeError, ValueError) as exc:
                raise ProviderError(
                    f"open-meteo daily values for {day}: {exc}"
                ) from exc

            reason = _unusable(precipitation, probability, snowfall)
            if reason is not None:
                logger.warning("dropping forecast day %s: %s", day, reason)
                continue

            seen.add(day)
            days.append(
                ForecastDay(
                    date=day,
                    precipitation_mm=precipitation,
                    precipitation_probability_max_pct=probability,
                    temperature_min_c=minimum,
                    temperature_max_c=maximum,
                    snowfall_cm=snowfall,
                )
            )

        if not days:
            raise ProviderError(
                "open-meteo returned no complete forecast day after "
                f"{today.isoformat()}"
            )
        return Forecast(retrieved_at=now, days=tuple(days[:MAX_FORECAST_DAYS]))

    @staticmethod
    def _to_reading(payload: dict, now: datetime) -> WeatherReading:
        try:
            hourly = payload["hourly"]
            times = hourly["time"]
            precipitation = hourly["precipitation"]
            temperature = hourly["temperature_2m"]
            snow_depth = hourly["snow_depth"]
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"open-meteo response missing fields: {exc}") from exc

        if not times:
            raise ProviderError("open-meteo returned an empty series")

        index = _latest_complete_hour(
            times, [precipitation, temperature, snow_depth], now
        )
        observed_at = _parse_hour(times[index])

        # Only hours up to and including the observation count towards rainfall;
        # the tail of the array is forecast, and forecast is not observation.
        observed_times = times[: index + 1]
        observed_precipitation = precipitation[: index + 1]

        return WeatherReading(
            observed_at=observed_at,
            precipitation_mm_24h=accumulate(
                observed_times, observed_precipitation, 24, observed_at
            ),
            precipitation_mm_72h=accumulate(
                observed_times, observed_precipitation, 72, observed_at
            ),
            temperature_c=float(temperature[index]),
            # Open-Meteo reports snow depth in metres; the contract wants cm.
            snow_depth_cm=round(float(snow_depth[index]) * 100.0, 1),
        )
