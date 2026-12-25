"""Song names that viewers give in a TikTok post's public comments.

They are only believed when the real recording matches the clip.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_WORD = r"(?:song|sound|audio|music|track|m[uú]sica|som|canci[oó]n|lied|musique)"
_ASKS = re.compile(
    rf"\b(?:name|what|whats|what's|which|need|nome|qual|nombre|cu[aá]l|id)\b.{{0,25}}\b{_WORD}\b"
    rf"|\b{_WORD}\b.{{0,12}}\b(?:name|nome|nombre|id|pls|plz|please)\b|^\W*{_WORD}\W*\?*$",
    re.IGNORECASE,
)
_TELLS = re.compile(
    rf"^\W*(?:the\s+)?{_WORD}(?:\s+(?:name|is|nome))*\s*(?:[:=]|\bis\b)\s*(.+)$", re.IGNORECASE
)
_CHATTER = re.compile(
    r"^(?:same|idk|i need|me too|following|please|pls|dm|check|found|thanks?|ty|bump|fr|real|did you|lol)\b",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    text = re.sub(r"@\S+", " ", text or "")
    text = " ".join(re.sub(r"[^\w\s&'’.,!:()/+×-]", " ", text).split())
    if not 3 <= len(text) <= 90 or not re.search(r"[^\W\d_]{2}", text) or _CHATTER.search(text):
        return ""
    return text


def song_hints(comments: list[dict[str, Any]], limit: int = 5) -> list[str]:
    """Answers to "song name?" comments, and comments that state a song."""
    found: dict[str, tuple[int, str]] = {}

    def add(text: str, likes: Any) -> None:
        hint = _clean(text)
        if hint:
            count, first = found.get(hint.casefold(), (0, hint))
            found[hint.casefold()] = (count + 1 + int(likes or 0), first)

    for comment in comments:
        text = str(comment.get("text") or "")
        told = _TELLS.search(text)
        if told and "?" not in text:
            add(told[1], comment.get("digg_count"))
        elif _ASKS.search(text):
            for reply in comment.get("reply_comment") or []:
                answer = str(reply.get("text") or "")
                if "?" not in answer:
                    told = _TELLS.search(answer)
                    add(told[1] if told else answer, reply.get("digg_count"))
    ranked = sorted(found.values(), key=lambda item: -item[0])
    return [hint for _, hint in ranked[:limit]]


def _get_json(post: str) -> Callable[[str, dict[str, Any]], Any]:
    from curl_cffi import requests

    session = requests.Session(impersonate="chrome")
    session.get(post, timeout=15)
    return lambda url, params: session.get(
        url, params=params, headers={"Referer": post}, timeout=15
    ).json()


def read_hints(video_id: str, post: str, get: Callable[[str, dict[str, Any]], Any] | None = None) -> list[str]:
    """Best effort: any network or format problem just means no hints."""
    if not re.fullmatch(r"\d{5,25}", video_id or ""):
        return []
    comments: list[dict[str, Any]] = []
    try:
        get = get or _get_json(post)
        cursor: Any = 0
        for _ in range(4):
            page = get(
                "https://www.tiktok.com/api/comment/list/",
                {"aid": 1988, "aweme_id": video_id, "count": 50, "cursor": cursor},
            )
            comments += page.get("comments") or []
            if not page.get("has_more"):
                break
            cursor = page.get("cursor")
        return song_hints(comments)
    except Exception:
        try:
            return song_hints(comments)
        except Exception:
            return []
