"""
discord_bot/bot.py
Discord bot — Second Brain tudásbázis lekérdező.

Parancsok:
  !ask <kérdés>     — Kérdés a tudásbázisnak
  !stats            — Tudásbázis statisztika
  !sync             — Gmail szinkronizálás indítása
  !ingest <source>  — Connector futtatása (gmail/filesystem/google_sheets/discord)
  !help             — Parancsok listája
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import discord
from discord.ext import commands

TOKEN        = os.getenv("DISCORD_BOT_TOKEN")
ALLOWED_USER = int(os.getenv("DISCORD_ALLOWED_USER_ID", "0"))
PREFIX       = "!"

if not TOKEN:
    print("[Hiba] DISCORD_BOT_TOKEN nincs beállítva a .env fájlban!")
    sys.exit(1)

intents = discord.Intents.default()
intents.message_content = True
intents.members = True

bot = commands.Bot(command_prefix=PREFIX, intents=intents, help_command=None)


def is_allowed(ctx) -> bool:
    return ALLOWED_USER == 0 or ctx.author.id == ALLOWED_USER


@bot.event
async def on_ready():
    print(f"[Discord] Bot bejelentkezve: {bot.user} (ID: {bot.user.id})")
    await bot.change_presence(
        activity=discord.Activity(type=discord.ActivityType.watching, name="a tudásbázisodat 🧠")
    )


@bot.command(name="help")
async def help_cmd(ctx):
    if not is_allowed(ctx):
        return
    embed = discord.Embed(title="🧠 Second Brain Bot", color=discord.Color.blue())
    embed.add_field(name="!ask <kérdés>", value="Kérdés a tudásbázisnak", inline=False)
    embed.add_field(name="!stats", value="Tudásbázis statisztika", inline=False)
    embed.add_field(name="!sync", value="Gmail szinkronizálás indítása", inline=False)
    embed.add_field(name="!ingest <source>", value="Connector futtatása: gmail / filesystem / google_sheets / discord", inline=False)
    embed.set_footer(text="Brain v2.0 — RAG + Claude")
    await ctx.send(embed=embed)


@bot.command(name="ask")
async def ask_cmd(ctx, *, question: str):
    if not is_allowed(ctx):
        await ctx.send("⛔ Hozzáférés megtagadva.")
        return
    if not question.strip():
        await ctx.send("❓ Adj meg egy kérdést!")
        return

    async with ctx.typing():
        try:
            import asyncio
            from query.engine import query as _query
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, _query, question)
            embed = discord.Embed(
                title=f"❓ {question[:100]}",
                description=result.answer[:4000],
                color=discord.Color.green()
            )
            if result.sources:
                embed.add_field(
                    name="📎 Források",
                    value="\n".join(f"• {s[:100]}" for s in result.sources[:5]),
                    inline=False
                )
            embed.set_footer(text=f"Modell: {result.model} | Chunk-ok: {result.chunks_used}")
            await ctx.send(embed=embed)
        except Exception as e:
            await ctx.send(f"❌ Hiba: `{str(e)[:200]}`")


@bot.command(name="stats")
async def stats_cmd(ctx):
    if not is_allowed(ctx):
        return
    async with ctx.typing():
        try:
            import asyncio
            from query.engine import get_collection_stats
            loop = asyncio.get_event_loop()
            s = await loop.run_in_executor(None, get_collection_stats)
            embed = discord.Embed(title="📊 Tudásbázis statisztika", color=discord.Color.blue())
            embed.add_field(name="Kollekció", value=s["collection"], inline=True)
            embed.add_field(name="Vektorok",  value=str(s["total_vectors"]), inline=True)
            embed.add_field(name="Státusz",   value=s["status"], inline=True)
            await ctx.send(embed=embed)
        except Exception as e:
            await ctx.send(f"❌ Hiba: `{str(e)[:200]}`")


@bot.command(name="sync")
async def sync_cmd(ctx):
    """Gmail szinkronizálás indítása a Gmail connectorral."""
    if not is_allowed(ctx):
        return
    await ctx.send("📧 Gmail szinkronizálás indul...")
    async with ctx.typing():
        try:
            from connectors.gmail import GmailConnector
            connector = GmailConnector()
            result = await connector.run()
            embed = discord.Embed(title="✅ Gmail szinkronizálás kész", color=discord.Color.green())
            embed.add_field(name="Dokumentumok", value=str(result.docs_processed), inline=True)
            embed.add_field(name="Chunk-ok",     value=str(result.chunks_upserted), inline=True)
            embed.add_field(name="Hibák",        value=str(result.errors), inline=True)
            await ctx.send(embed=embed)
        except Exception as e:
            await ctx.send(f"❌ Hiba: `{str(e)[:200]}`")


@bot.command(name="ingest")
async def ingest_cmd(ctx, source: str = ""):
    """Connector futtatása: gmail / filesystem / google_sheets / discord"""
    if not is_allowed(ctx):
        return
    from connectors.gmail import GmailConnector
    from connectors.filesystem import FilesystemConnector
    from connectors.google_sheets import GoogleSheetsConnector
    from connectors.discord import DiscordConnector
    connectors = {
        "gmail": GmailConnector,
        "filesystem": FilesystemConnector,
        "google_sheets": GoogleSheetsConnector,
        "discord": DiscordConnector,
    }
    if source not in connectors:
        await ctx.send(f"❓ Érvényes source-ok: {', '.join(connectors.keys())}")
        return
    await ctx.send(f"⚙️ {source} connector indul...")
    async with ctx.typing():
        try:
            result = await connectors[source]().run()
            embed = discord.Embed(title=f"✅ {source} kész", color=discord.Color.green())
            embed.add_field(name="Dokumentumok", value=str(result.docs_processed), inline=True)
            embed.add_field(name="Chunk-ok",     value=str(result.chunks_upserted), inline=True)
            embed.add_field(name="Hibák",        value=str(result.errors), inline=True)
            await ctx.send(embed=embed)
        except Exception as e:
            await ctx.send(f"❌ Hiba: `{str(e)[:200]}`")


if __name__ == "__main__":
    print("[Discord] Bot indul...")
    bot.run(TOKEN)
