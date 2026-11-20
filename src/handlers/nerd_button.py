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
    """Return the button callback, or None when the bridge is unconfigured.

    One persistent Nerd Mika reply per Nero answer: the first press posts a
    public "answering…" message, then EDITS it with the result. Later presses
    edit that same message instead of stacking new ones, and a press while an
    answer is already in flight is acknowledged privately rather than spawning
    a duplicate. The reply is always public so others with the same issue see it.
    """
    if not config.nerd_url or not config.nerd_token:
        return None
    nerd = NerdClient(config.nerd_url, config.nerd_token, timeout=config.nerd_timeout)
    # answer_message_id -> the single public Nerd Mika reply message id
    nerd_replies: dict[int, int] = {}
    # answer_message_id currently being answered (in-flight guard)
    in_flight: set[int] = set()

    async def _edit_or_send(
        channel, reply_id: int | None, embed: discord.Embed, reference=None
    ) -> int | None:
        """Edit the existing Nerd Mika reply in place, or send the first one as a
        reply to the asker. Returns its id."""
        if reply_id is not None:
            try:
                existing = await channel.fetch_message(reply_id)
                await existing.edit(embed=embed, allowed_mentions=discord.AllowedMentions.none())
                return reply_id
            except (discord.HTTPException, discord.NotFound):
                pass  # deleted or unreachable: fall through to a fresh send
        sent = await channel.send(
            embed=embed, reference=reference, allowed_mentions=discord.AllowedMentions.none()
        )
        return sent.id

    async def handler(interaction: discord.Interaction) -> None:
        message = interaction.message
        if message is None:
            await interaction.response.send_message(
                "That answer is no longer available.", ephemeral=True
            )
            return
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
        if message.id in in_flight:
            await interaction.response.send_message(
                "📞 Nerd Mika is already answering this one — watch the reply above.",
                ephemeral=True,
            )
            return

        # Acknowledge privately; the public "researching code…" message is the indicator.
        await interaction.response.defer(ephemeral=True)
        in_flight.add(message.id)
        try:
            question = ""
            request = None
            if row:
                try:
                    request = await message.channel.fetch_message(row["request_message_id"])
                    question = request.content
                except (discord.HTTPException, discord.NotFound):
                    request = None
            if not question:
                question = message.embeds[0].description if message.embeds else ""

            answering = discord.Embed(
                title="📞 Nerd Mika is researching code…",
                description="Pulling the live Ryoku repo and reading the real source. "
                "This message will update with the answer.",
                color=NERD_COLOR,
            )
            reply_id = await _edit_or_send(
                message.channel, nerd_replies.get(message.id), answering, reference=request
            )
            if reply_id is not None:
                nerd_replies[message.id] = reply_id

            result = await asyncio.to_thread(
                nerd.ask,
                question or "(the original question could not be retrieved)",
                edition_hint="",
                actor=f"discord:{interaction.user.id}",
            )
            await _edit_or_send(
                message.channel, nerd_replies.get(message.id), nerd_embed(result, question)
            )
        finally:
            in_flight.discard(message.id)

    return handler
