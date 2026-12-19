"""Wiring: build the pieces, run a cycle every interval."""

from __future__ import annotations

import asyncio
import logging

import httpx

from trailhead_worker.api_client import TrailheadClient
from trailhead_worker.config import Settings
from trailhead_worker.cycle import PollingCycle
from trailhead_worker.providers.open_meteo import OpenMeteoProvider

logger = logging.getLogger(__name__)


def build_cycle(client: httpx.AsyncClient, settings: Settings) -> PollingCycle:
    return PollingCycle(
        client=TrailheadClient(
            client,
            settings.api_base_url,
            max_attempts=settings.max_attempts,
            backoff_base_seconds=settings.backoff_base_seconds,
        ),
        provider=OpenMeteoProvider(
            client,
            max_attempts=settings.max_attempts,
            backoff_base_seconds=settings.backoff_base_seconds,
        ),
    )


async def run_forever(settings: Settings | None = None) -> None:
    settings = settings or Settings.from_env()
    timeout = httpx.Timeout(settings.request_timeout_seconds)

    async with httpx.AsyncClient(timeout=timeout) as client:
        cycle = build_cycle(client, settings)
        while True:
            try:
                report = await cycle.run_once()
                logger.info(
                    "cycle complete: %d posted, %d already recorded, "
                    "%d forecasts replaced, %d trails seen",
                    report.posted,
                    report.already_recorded,
                    report.forecasts_replaced,
                    report.trails_seen,
                )
            except Exception:  # noqa: BLE001 - a cycle must never kill the loop
                logger.exception("polling cycle raised; continuing")
            await asyncio.sleep(settings.poll_interval_seconds)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    asyncio.run(run_forever())


if __name__ == "__main__":
    main()
