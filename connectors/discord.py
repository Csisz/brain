"""
Discord Connector
- Uses discord.py bot to fetch message history from configured guilds/channels
- Groups messages into daily batches per channel (one doc = one channel/day)
- Re-ingests only channels that have new messages since last run
- Also registers a real-time on_message listener for live ingestion
"""
import asyncio
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import discord
import structlog

from config.settings import settings
from connectors.base import BaseConnector, IngestionResult
from core.chunker import chunk_text
from core.qdrant_store import qdrant
from core.runtime_config import effective

log = structlog.get_logger()


def _batch_messages_by_day(messages: List[discord.Message]) -> dict:
    """Group messages by date (YYYY-MM-DD)."""
    batches = {}
    for msg in messages:
        day = msg.created_at.strftime("%Y-%m-%d")
        batches.setdefault(day, []).append(msg)
    return batches


def _format_messages(messages: List[discord.Message], channel_name: str, guild_name: str, day: str) -> str:
    """Format a day's messages into readable text."""
    lines = [f"Discord | Server: {guild_name} | #{channel_name} | {day}", ""]
    for msg in sorted(messages, key=lambda m: m.created_at):
        author = msg.author.display_name
        ts = msg.created_at.strftime("%H:%M")
        content = msg.content or ""

        # Include embed descriptions
        for embed in msg.embeds:
            if embed.description:
                content += f"\n[Embed: {embed.title or 'untitled'}] {embed.description}"

        # Note attachments
        for att in msg.attachments:
            content += f"\n[Attachment: {att.filename}]"

        if content.strip():
            lines.append(f"[{ts}] {author}: {content}")

    return "\n".join(lines)


class DiscordConnector(BaseConnector):
    source_name = "discord"

    def is_configured(self) -> bool:
        return bool(settings.discord_bot_token)

    async def ingest(self) -> IngestionResult:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.guilds = True

        client = discord.Client(intents=intents)
        result_holder = {"result": None}

        @client.event
        async def on_ready():
            log.info("Discord bot connected", user=str(client.user))
            try:
                result = await _do_ingest(client)
                result_holder["result"] = result
            except Exception as e:
                log.error("Discord ingest error", error=str(e))
                result_holder["result"] = IngestionResult(
                    source="discord", success=False, error_message=str(e)
                )
            finally:
                await client.close()

        await client.start(settings.discord_bot_token)
        return result_holder["result"] or IngestionResult(source="discord", success=False)


async def _do_ingest(client: discord.Client) -> IngestionResult:
    days_back = int(effective("discord_days_back") or settings.discord_days_back)
    since = datetime.now(timezone.utc) - timedelta(days=days_back)

    def _parse_ids(raw: str) -> set:
        result = set()
        for s in raw.split(","):
            s = s.split("#")[0].strip()  # strip inline comments
            if s:
                try:
                    result.add(int(s))
                except ValueError:
                    pass
        return result

    raw_channels = effective("discord_channel_ids") or settings.discord_channel_ids
    channel_filter = _parse_ids(raw_channels)
    raw_guilds = effective("discord_guild_ids") or settings.discord_guild_ids
    guild_filter = _parse_ids(raw_guilds)

    total_docs = 0
    total_chunks = 0
    errors = 0

    guilds = [g for g in client.guilds if not guild_filter or g.id in guild_filter]

    for guild in guilds:
        log.info("Processing Discord guild", guild=guild.name)

        text_channels = [
            c for c in guild.text_channels
            if not channel_filter or c.id in channel_filter
        ]

        for channel in text_channels:
            # Check bot has permission to read
            perms = channel.permissions_for(guild.me)
            if not perms.read_messages or not perms.read_message_history:
                log.info("No permission, skipping channel", channel=channel.name)
                continue

            try:
                messages = []
                async for msg in channel.history(limit=5000, after=since, oldest_first=True):
                    if msg.author.bot:
                        continue  # skip bot messages
                    messages.append(msg)

                if not messages:
                    continue

                # Group by day and ingest each day as a document
                day_batches = _batch_messages_by_day(messages)

                for day, day_msgs in day_batches.items():
                    doc_id = f"discord::{guild.id}::{channel.id}::{day}"
                    text = _format_messages(day_msgs, channel.name, guild.name, day)

                    chunks = chunk_text(text)
                    qdrant.delete_by_doc_id("discord", doc_id)
                    upserted = qdrant.upsert_chunks(
                        source="discord",
                        source_id=doc_id,
                        doc_id=doc_id,
                        title=f"#{channel.name} — {day}",
                        chunks=[c.text for c in chunks],
                        timestamp=f"{day}T00:00:00Z",
                        metadata={
                            "guild_id": str(guild.id),
                            "guild_name": guild.name,
                            "channel_id": str(channel.id),
                            "channel_name": channel.name,
                            "message_count": len(day_msgs),
                            "day": day,
                        },
                    )
                    total_chunks += upserted
                    total_docs += 1

                log.info("Channel ingested", channel=channel.name, messages=len(messages))

            except discord.Forbidden:
                log.warning("Forbidden: no access to channel", channel=channel.name)
                errors += 1
            except Exception as e:
                log.error("Channel ingestion failed", channel=channel.name, error=str(e))
                errors += 1

    return IngestionResult(
        source="discord",
        success=True,
        docs_processed=total_docs,
        chunks_upserted=total_chunks,
        errors=errors,
    )


# ===== REAL-TIME DISCORD BOT =====
# Run this separately for live message ingestion

class DiscordLiveBot(discord.Client):
    """
    Standalone bot that listens for new messages and ingests them immediately.
    Run via: python -m connectors.discord_live
    """

    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.guild_filter = set(settings.discord_guild_id_list)
        self.channel_filter = set(settings.discord_channel_id_list)

    async def on_ready(self):
        log.info("Discord live bot ready", user=str(self.user))

    async def on_message(self, message: discord.Message):
        if message.author.bot:
            return
        if self.guild_filter and message.guild.id not in self.guild_filter:
            return
        if self.channel_filter and message.channel.id not in self.channel_filter:
            return

        day = message.created_at.strftime("%Y-%m-%d")
        doc_id = f"discord::{message.guild.id}::{message.channel.id}::{day}"
        text = f"[{message.created_at.strftime('%H:%M')}] {message.author.display_name}: {message.content}"

        chunks = chunk_text(text)
        # For single messages, upsert without deleting the whole day's doc
        qdrant.upsert_chunks(
            source="discord",
            source_id=f"{doc_id}::{message.id}",
            doc_id=doc_id,
            title=f"#{message.channel.name} — {day}",
            chunks=[c.text for c in chunks],
            timestamp=message.created_at.isoformat(),
            metadata={
                "guild_id": str(message.guild.id),
                "guild_name": message.guild.name,
                "channel_id": str(message.channel.id),
                "channel_name": message.channel.name,
                "message_id": str(message.id),
            },
        )
        log.info("Live message ingested", channel=message.channel.name, author=message.author.display_name)
