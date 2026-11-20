"""The Phone Nerd Mika button handler: grounded re-answer as a Mika embed.

Wired in bot.py. The handler defers (the agent pulls the repo and thinks, up
to ~4 min), asks the NerdClient, and renders the result as a distinct Nerd
Mika embed with the edition, commit and evidence count — visibly a different
persona from Nero's own answer, and visibly grounded.
"""

from __future__ import annotations

import asyncio

import discord

from feedback import FeedbackStore
from src.agent.nerd import NerdClient, NerdResult

NERD_COLOR = 0x7C3AED  # violet: distinct from Nero's brand orange


def nerd_embed(result: NerdResult, question: str) -> discord.Embed:
    if result.status != "ok":
        detail = result.error or result.status
        return discord.Embed(
            title="📞 Nerd Mika couldn't pick up",
            description=f"The grounded answerer is unavailable ({detail}). "
            "Nero's answer above still stands; open a #help post if it is wrong.",
            color=0x9CA3AF,
        )
    embed = discord.Embed(
        title="📞 Nerd Mika — grounded answer",
        description=result.text[:4000],
        color=NERD_COLOR,
    )
    footer = "Nerd Mika • live repo"
    if result.commit:
        footer += f" @ {result.commit[:12]}"
    if result.edition:
        footer += f" • {result.edition}"
    if result.grounded:
        footer += f" • {result.evidence_count} evidence"
    else:
        footer += " • no evidence found, refused to guess"
    embed.set_footer(text=footer)
    return embed


def build_nerd_handler(config, feedback: FeedbackStore, client: discord.Client):
    """Return the button callback, or None when the bridge is unconfigured."""
    if not config.nerd_url or not config.nerd_token:
        return None
    nerd = NerdClient(config.nerd_url, config.nerd_token, timeout=config.nerd_timeout)

    async def handler(interaction: discord.Interaction) -> None:
        message = interaction.message
        if message is None:
            await interaction.response.send_message(
                "That answer is no longer available.", ephemeral=True
            )
            return
        # Only the asker may phone nerd about their own answer (same rule as
        # feedback voting); staff can always phone.
        row = feedback.answer_row(message.id)
        asker_id = row["requester_id"] if row else None
        is_staff = bool(
            getattr(interaction.user.guild_permissions, "manage_guild", False)
        )
        if asker_id is not None and interaction.user.id != asker_id and not is_staff:
            await interaction.response.send_message(
                "Only the person who asked can phone Nerd Mika about this answer.",
                ephemeral=True,
            )
            return
        await interaction.response.defer()
        question = ""
        if row:
            try:
                request = await message.channel.fetch_message(row["request_message_id"])
                question = request.content
            except (discord.HTTPException, discord.NotFound):
                question = ""
        if not question:
            # fall back to the embed's own title/description context
            question = message.embeds[0].description if message.embeds else ""
        result = await asyncio.to_thread(
            nerd.ask,
            question or "(the original question could not be retrieved)",
            edition_hint="",
            actor=f"discord:{interaction.user.id}",
        )
        await interaction.followup.send(
            embed=nerd_embed(result, question),
            allowed_mentions=discord.AllowedMentions.none(),
        )

    return handler
