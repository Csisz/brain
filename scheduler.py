import asyncio
import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from config.settings import settings
from connectors.discord import DiscordConnector
from connectors.filesystem import FilesystemConnector
from connectors.gmail import GmailConnector
from connectors.google_sheets import GoogleSheetsConnector

log = structlog.get_logger()

last_results: dict = {}

ALL_CONNECTORS = {
    "google_sheets": (GoogleSheetsConnector, "schedule_sheets"),
    "gmail":         (GmailConnector,         "schedule_gmail"),
    "filesystem":    (FilesystemConnector,     "schedule_filesystem"),
    "discord":       (DiscordConnector,        "schedule_discord"),
}


async def run_connector(name: str, connector_class):
    connector = connector_class()
    if not connector.is_configured():
        log.info("Connector not configured, skipping", source=name)
        return
    result = await connector.run()
    last_results[name] = {
        "success": result.success,
        "docs_processed": result.docs_processed,
        "chunks_upserted": result.chunks_upserted,
        "errors": result.errors,
        "duration_seconds": result.duration_seconds,
        "error_message": result.error_message,
        "last_run": __import__("datetime").datetime.utcnow().isoformat(),
    }


def _parse_cron(expr: str) -> dict:
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Invalid cron expression: {expr}")
    return dict(zip(["minute", "hour", "day", "month", "day_of_week"], parts))


def create_scheduler() -> AsyncIOScheduler:
    scheduler = AsyncIOScheduler()
    enabled = settings.enabled_sources

    for name, (cls, schedule_attr) in ALL_CONNECTORS.items():
        if name not in enabled:
            log.info("Source disabled in config, skipping scheduler", source=name)
            continue
        cron = getattr(settings, schedule_attr)
        try:
            scheduler.add_job(
                run_connector,
                trigger=CronTrigger(**_parse_cron(cron)),
                args=[name, cls],
                id=f"ingest_{name}",
                name=f"Ingest {name}",
                replace_existing=True,
                max_instances=1,
            )
            log.info("Scheduled connector", source=name, cron=cron)
        except Exception as e:
            log.error("Failed to schedule connector", source=name, error=str(e))

    return scheduler


async def run_all_now():
    """Run all ENABLED connectors immediately."""
    enabled = settings.enabled_sources
    log.info("Running all enabled sources", sources=enabled)
    tasks = [
        run_connector(name, cls)
        for name, (cls, _) in ALL_CONNECTORS.items()
        if name in enabled
    ]
    await asyncio.gather(*tasks, return_exceptions=True)
