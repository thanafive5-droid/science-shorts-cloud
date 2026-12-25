"""Diverse, AI-verified real video & photo fetcher: Wikimedia, Wikipedia, Openverse, Archive, NASA."""

import asyncio
import logging
import math
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional
import httpx

from src.safety_filter import VisualSafetyFilter

logger = logging.getLogger(__name__)

USER_AGENT = "ScienceShortsBot/1.0 (https://github.com/thanafive5-droid/science-shorts-cloud; educational science)"
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _is_valid_media_file(path: Path) -> bool:
    """Fast local integrity check so corrupt/CRC-broken .ogv files never reach Vision or FFmpeg trim."""
    if not path.exists() or path.stat().st_size < 2000:
        return False
    if shutil.which("ffmpeg") is None:
        return True
    try:
        if path.suffix.lower() in _IMAGE_EXTS:
            proc = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "null", "-"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return proc.returncode == 0
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-err_detect", "ignore_err", "-fflags", "+discardcorrupt+genpts",
                "-i", str(path), "-map", "0:v:0", "-t", "1.5", "-an", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        err_low = (proc.stderr or "").lower()
        return (
            proc.returncode == 0
            and "crc mismatch" not in err_low
            and "invalid data" not in err_low
        )
    except Exception:
        return False

# Strict safety + quality blocklist (zero NSFW, nudity, gore, violence, or talk/slide videos)
BLOCKED_WORDS = (
    # Safety / NSFW / graphic / sensitive
    "nude", "nudity", "naked", "sex", "sexual", "erotic", "porn", "nsfw", "xxx",
    "breast", "genital", "lingerie", "bikini", "fetish", "strip", "adult",
    "gore", "blood", "bloody", "surgery", "autopsy", "corpse", "dead body",
    "violence", "violent", "weapon", "gun", "shooting", "war", "kill", "murder",
    "drug", "cocaine", "heroin", "suicide", "self-harm",
    # Non-visual / talk / slide / logo / political
    "president", "senate", "congress", "parliament", "speech", "interview",
    "press", "ceremony", "election", "trump", "biden", "lecture", "presentation",
    "slide", "tutorial", "webinar", "panel", "briefing", "conference", "talk",
    "podcast", "news", "report", "logo", "intro", "title", "credits", "text",
    "chart", "graph", "diagram", "infographic", "document", "book", "screen",
    "recording", "wikipedia", "promo", "trailer", "announcement", "q&a",
    "town hall", "remarks", "keynote", "awards", "commencement", "stadium",
    "commercial", "advertisement", "cartoon", "wireframe", "fractal",
    "geometric", "abstract", "kaleidoscope", "screensaver", "visualizer",
    "oscilloscope",
    # Wikimedia / Wikipedia noisy textbook/document/building/game/diagram filenames
    "map", "page", "scan", "pdf", "poster", "flag", "coat_of_arms",
    "signature", "portrait", "museum", "building", "street", "table",
    "schema", "schematic", "illustration", "drawing", "sketch", "game", "gameplay",
    "collage", "holotype", "specimen", "distribution", "range_map", "radar",
    "screenshot", "settings", "menu", "icon", "button", "packaging", "board_game",
    "cruise", "ship_port", "reproductive",
    # Captive/food/vintage noise
    "cage", "zoo", "captive", "seafood", "chopped", "cooked", "recipe",
    "food", "meal", "dish", "vintage", "menu", "restaurant", "market",
)

ANIMATION_ONLY_BLOCKED = ("animation", "animated", "simulation", "cgi", "render")

FILLER_QUERY_WORDS = frozenset({
    "dark", "endless", "giant", "tiny", "super", "extreme", "close", "closeup",
    "macro", "slow", "motion", "style", "view", "camera", "x-ray", "xray",
    "animated", "animation", "dramatic", "real", "footage", "high", "ultra",
    "the", "and", "with", "from", "into", "over", "under", "very", "most",
})

GENERIC_VIDEO_STOPWORDS = frozenset({
    "water", "high", "low", "clear", "solid", "liquid", "deep", "dark", "bright",
    "inside", "outside", "turning", "hitting", "being", "point", "effect",
    "process", "structure", "reading", "light", "color", "surface", "object",
    "system", "level", "speed", "power", "energy", "field", "force", "diagram",
    "illustration", "chart", "graph", "animation", "macro", "close", "slow",
    "fast", "real", "huge", "tiny", "giant", "massive", "extreme", "super", "ultra",
})

VIDEO_NOISE_WORDS = (
    "boat", "car", "auto_show", "autoshow", "airplane", "cockpit", "siren",
    "classroom", "traffic", "train", "bus", "truck", "harbor", "beach",
    "vacation", "wedding", "concert", "parade", "football", "soccer",
    "basketball", "highway", "parking", "lawn", "dig", "asl", "sign_language",
    "meeting", "guitar", "pedal", "sailboat", "playground", "194", "195", "196",
    "weather_map", "satellite_view",
)

QUERY_STRIP_WORDS = frozenset({
    "diagram", "diagrams", "illustration", "illustrations", "chart", "charts",
    "graph", "infographic", "schematic", "schema", "animation", "animated",
    "text", "equation",
})


def _sanitize_search_query(query: str) -> str:
    """Strip diagram/slide trigger words while keeping concrete visible nouns."""
    words = [w for w in str(query or "").split() if w.lower().strip(".,!?;:\"'") not in QUERY_STRIP_WORDS]
    return " ".join(words).strip() or str(query or "").strip()

SAFE_NASA_FALLBACK_QUERIES = (
    "earth from space timelapse",
    "aurora borealis space",
    "solar flare sun",
    "nebula galaxy stars",
)


def _is_safe_text(text: str, allow_animations: bool = False) -> bool:
    lower = text.lower()
    if any(bad in lower for bad in BLOCKED_WORDS):
        return False
    if not allow_animations and any(bad in lower for bad in ANIMATION_ONLY_BLOCKED):
        return False
    return True


def _relevance_score(text: str, query_terms: list[str]) -> int:
    lower = text.lower()
    return sum(1 for term in query_terms if term in lower)


def _simplify_query(query: str, max_terms: int = 3) -> str:
    """Strip poetic/camera filler adjectives while preserving core concrete subject/habitat nouns."""
    words = [w.strip(".,!?;:\"'") for w in query.lower().split()]
    kept = [w for w in words if len(w) > 2 and w not in FILLER_QUERY_WORDS]
    if not kept:
        kept = [w for w in words if len(w) > 2][:max_terms]
    return " ".join(kept[:max_terms]) or query.strip()


class MediaFetcher:
    """Downloads diverse, AI-verified safe real HD clips & sharp topic-matched photos."""

    def __init__(
        self,
        pexels_api_key: str = "",
        pixabay_api_key: str = "",
        safety_filter: Optional[VisualSafetyFilter] = None,
    ) -> None:
        self.pexels_api_key = pexels_api_key
        self.pixabay_api_key = pixabay_api_key
        self.safety_filter = safety_filter
        self._pexels_disabled = not bool(pexels_api_key)
        self._openverse_failures = 0
        self._search_cache: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self._wm_cooldown_until: float = 0.0
        self._wp_cooldown_until: float = 0.0

    async def _search_pexels(
        self, client: httpx.AsyncClient, query: str, orientation: Optional[str] = "portrait"
    ) -> list[dict]:
        if self._pexels_disabled or not self.pexels_api_key:
            return []
        params: dict[str, str | int] = {"query": query, "per_page": 10}
        if orientation:
            params["orientation"] = orientation
        try:
            resp = await client.get(
                "https://api.pexels.com/videos/search",
                headers={"Authorization": self.pexels_api_key},
                params=params,
                timeout=10.0,
            )
            if resp.status_code == 401:
                logger.info("Pexels API key rejected (401); disabling Pexels for this run.")
                self._pexels_disabled = True
                return []
            resp.raise_for_status()
            return resp.json().get("videos", [])
        except Exception as exc:
            logger.warning("Pexels search failed for '%s': %s", query, exc)
            return []

    async def _search_pixabay(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        if not self.pixabay_api_key:
            return []
        try:
            resp = await client.get(
                "https://pixabay.com/api/videos/",
                params={"key": self.pixabay_api_key, "q": query, "safesearch": "true", "per_page": 10},
                timeout=12.0,
            )
            resp.raise_for_status()
            results: list[tuple[str, str]] = []
            for h in resp.json().get("hits", []):
                if not _is_safe_text(str(h.get("tags", ""))):
                    continue
                url = (h.get("videos", {}).get("medium") or {}).get("url")
                if url:
                    results.append((f"pixabay_{h.get('id')}", url))
            return results
        except Exception as exc:
            logger.warning("Pixabay search failed for '%s': %s", query, exc)
            return []

    async def _search_wikimedia(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        """Search Wikimedia Commons for diverse real science/nature videos (.mp4, .webm, .ogv)."""
        cache_key = ("wm_vid", query.lower().strip())
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]
        if time.monotonic() < self._wm_cooldown_until:
            return []
        try:
            await asyncio.sleep(0.12)
            resp = await client.get(
                "https://commons.wikimedia.org/w/api.php",
                headers={"User-Agent": USER_AGENT},
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrnamespace": "6",
                    "gsrsearch": f"filetype:video {query}",
                    "gsrlimit": "24",
                    "prop": "videoinfo",
                    "viprop": "url|mime|size|duration",
                    "format": "json",
                },
                timeout=12.0,
            )
            if getattr(resp, "status_code", 200) == 429:
                self._wm_cooldown_until = time.monotonic() + 8.0
                logger.warning("Wikimedia video search hit 429 for '%s'; entering 8s cooldown.", query)
                return []
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            scored: list[tuple[int, str, str]] = []
            query_terms = [t.lower() for t in query.split() if len(t) > 2]
            core_terms = [t for t in query_terms if t not in GENERIC_VIDEO_STOPWORDS]
            match_terms = core_terms or query_terms
            allowed_mimes = ("video/webm", "video/mp4", "video/ogg", "application/ogg")
            for page_id, page in pages.items():
                title_lower = str(page.get("title", "")).lower()
                if not _is_safe_text(title_lower):
                    continue
                if any(bad in title_lower for bad in VIDEO_NOISE_WORDS):
                    continue
                score = _relevance_score(title_lower, match_terms)
                if match_terms and score == 0:
                    continue
                info = (page.get("videoinfo") or [{}])[0]
                url = info.get("url")
                mime = str(info.get("mime", "")).lower()
                size = info.get("size") or 0
                raw_dur = info.get("duration")
                if raw_dur is not None:
                    try:
                        if float(raw_dur) < 2.0:
                            continue
                    except (TypeError, ValueError):
                        pass
                if url and mime in allowed_mimes and 100_000 < size < 45_000_000:
                    scored.append((score, f"wm_{page_id}", url))
            scored.sort(key=lambda x: (x[0], random.random()), reverse=True)
            out = [(vid, url) for _, vid, url in scored[:10]]
            self._search_cache[cache_key] = out
            return out
        except Exception as exc:
            logger.warning("Wikimedia search failed for '%s': %s", query, exc)
            return []

    async def _search_wikimedia_videos_smart(
        self,
        client: httpx.AsyncClient,
        query: str,
        used_ids: set[str],
    ) -> list[tuple[str, str]]:
        """Search Wikimedia videos with exact query and automatically broaden to 2 core nouns when sparse."""
        results: list[tuple[str, str]] = []
        seen: set[str] = set()
        for vid, url in await self._search_wikimedia(client, query):
            if vid not in used_ids and vid not in seen:
                seen.add(vid)
                results.append((vid, url))
        if len(results) < 3:
            broad_q = _simplify_query(query, max_terms=2)
            if broad_q and broad_q.lower() != query.strip().lower():
                for vid, url in await self._search_wikimedia(client, broad_q):
                    if vid not in used_ids and vid not in seen:
                        seen.add(vid)
                        results.append((vid, url))
        return results

    async def _search_wikimedia_photos(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        """Search Wikimedia Commons for high-resolution (2400px+), sharp, topic-relevant scientific photos."""
        cache_key = ("wm_img", query.lower().strip())
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]
        if time.monotonic() < self._wm_cooldown_until:
            return []
        try:
            await asyncio.sleep(0.12)
            resp = await client.get(
                "https://commons.wikimedia.org/w/api.php",
                headers={"User-Agent": USER_AGENT},
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrnamespace": "6",
                    "gsrsearch": f"filetype:bitmap {query}",
                    "gsrlimit": "30",
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size|dimensions",
                    "iiurlwidth": "2400",
                    "format": "json",
                },
                timeout=12.0,
            )
            if getattr(resp, "status_code", 200) == 429:
                self._wm_cooldown_until = time.monotonic() + 8.0
                logger.warning("Wikimedia photo search hit 429 for '%s'; entering 8s cooldown.", query)
                return []
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            scored: list[tuple[int, str, str]] = []
            query_terms = [t.lower() for t in query.split() if len(t) > 2]
            for page_id, page in pages.items():
                title_lower = str(page.get("title", "")).lower()
                if not _is_safe_text(title_lower, allow_animations=False):
                    continue
                score = _relevance_score(title_lower, query_terms)
                if query_terms and score == 0:
                    continue
                info = (page.get("imageinfo") or [{}])[0]
                url = info.get("thumburl") or info.get("url")
                mime = info.get("mime", "")
                w = info.get("width") or 0
                h = info.get("height") or 0
                if url and mime in ("image/jpeg", "image/png") and w >= 720 and h >= 540:
                    # Smart 2-tier quality ranking: crisp >= 1600px/1000px wins first without starving niche topics
                    res_bonus = 4 if (w >= 1600 and h >= 1100) else (2 if (w >= 1000 and h >= 750) else 0)
                    aspect_bonus = 2 if (h / max(w, 1) >= 0.75) else 0
                    scored.append((score + res_bonus + aspect_bonus, f"wmimg_{page_id}", url))
            scored.sort(key=lambda x: (x[0], random.random()), reverse=True)
            out = [(vid, url) for _, vid, url in scored[:12]]
            self._search_cache[cache_key] = out
            return out
        except Exception as exc:
            logger.warning("Wikimedia photo search failed for '%s': %s", query, exc)
            return []

    async def _search_wikipedia_images(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        """Search English Wikipedia article lead images (2000px / original) for scientific accuracy."""
        cache_key = ("wp_img", query.lower().strip())
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]
        if time.monotonic() < self._wp_cooldown_until:
            return []
        try:
            await asyncio.sleep(0.12)
            resp = await client.get(
                "https://en.wikipedia.org/w/api.php",
                headers={"User-Agent": USER_AGENT},
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrlimit": "8",
                    "prop": "pageimages",
                    "piprop": "original|thumbnail",
                    "pithumbsize": "2000",
                    "format": "json",
                },
                timeout=10.0,
            )
            if getattr(resp, "status_code", 200) == 429:
                self._wp_cooldown_until = time.monotonic() + 8.0
                logger.warning("Wikipedia image search hit 429 for '%s'; entering 8s cooldown.", query)
                return []
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            scored: list[tuple[int, str, str]] = []
            query_terms = [t.lower() for t in query.split() if len(t) > 2]
            for page_id, page in pages.items():
                title_lower = str(page.get("title", "")).lower()
                if not _is_safe_text(title_lower, allow_animations=False):
                    continue
                orig = page.get("original") or {}
                thumb = page.get("thumbnail") or {}
                orig_w = orig.get("width") or 0
                orig_url = str(orig.get("source") or "")
                if orig_url and any(ext in orig_url.lower() for ext in (".jpg", ".jpeg", ".png")) and 1000 <= orig_w <= 4500:
                    chosen = orig
                else:
                    chosen = thumb or orig
                url = str(chosen.get("source") or "")
                low_url = url.lower()
                if not url or not any(ext in low_url for ext in (".jpg", ".jpeg", ".png")):
                    continue
                if not _is_safe_text(low_url, allow_animations=False):
                    continue
                w = chosen.get("width") or 0
                h = chosen.get("height") or 0
                if w < 720 or h < 540:
                    continue
                score = _relevance_score(f"{title_lower} {low_url}", query_terms)
                if query_terms and score == 0:
                    continue
                res_bonus = 4 if (w >= 1600 and h >= 1100) else (2 if (w >= 1000 and h >= 750) else 0)
                scored.append((score + res_bonus, f"wpimg_{page_id}", url))
            scored.sort(key=lambda x: (x[0], random.random()), reverse=True)
            out = [(vid, url) for _, vid, url in scored[:6]]
            self._search_cache[cache_key] = out
            return out
        except Exception as exc:
            logger.warning("Wikipedia image search failed for '%s': %s", query, exc)
            return []

    async def _search_inaturalist_photos(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        """Search keyless iNaturalist Research-Grade observations for ultra-sharp wildlife & plant macro photography."""
        cache_key = ("inat", query.lower().strip())
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]
        try:
            resp = await client.get(
                "https://api.inaturalist.org/v1/observations",
                headers={"User-Agent": USER_AGENT},
                params={
                    "q": query,
                    "quality_grade": "research",
                    "photos": "true",
                    "per_page": "10",
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            out: list[tuple[str, str]] = []
            query_terms = [t.lower() for t in query.split() if len(t) > 2]
            scored: list[tuple[int, str, str]] = []
            for obs in results:
                obs_id = obs.get("id")
                photos = obs.get("photos") or []
                if not obs_id or not photos:
                    continue
                ph = photos[0]
                dims = ph.get("original_dimensions") or {}
                w = dims.get("width") or 0
                h = dims.get("height") or 0
                if w and h and (w < 720 or h < 540):
                    continue
                raw_url = str(ph.get("url") or "")
                if not raw_url:
                    continue
                large_url = raw_url.replace("square.", "large.").replace("medium.", "large.")
                species_txt = f"{obs.get('species_guess') or ''} {(obs.get('taxon') or {}).get('name') or ''}"
                if not _is_safe_text(species_txt, allow_animations=False):
                    continue
                res_bonus = 4 if (w >= 1600 and h >= 1100) else (2 if (w >= 1000 and h >= 750) else 1)
                score = _relevance_score(species_txt, query_terms) + res_bonus
                scored.append((score, f"inat_{obs_id}", large_url))
            scored.sort(key=lambda x: (x[0], random.random()), reverse=True)
            for _, vid, url in scored[:6]:
                out.append((vid, url))
            self._search_cache[cache_key] = out
            return out
        except Exception as exc:
            logger.warning("iNaturalist search failed for '%s': %s", query, exc)
            return []

    async def _search_nasa_images(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        """Search keyless NASA Image Library for high-resolution telescope & Earth observation photography."""
        try:
            resp = await client.get(
                "https://images-api.nasa.gov/search",
                params={"q": query, "media_type": "image", "page_size": "10"},
                timeout=10.0,
            )
            resp.raise_for_status()
            items = resp.json().get("collection", {}).get("items", [])
            query_terms = [t.lower() for t in query.split() if len(t) > 2]
            scored: list[tuple[int, str, str]] = []
            for item in items:
                meta = (item.get("data") or [{}])[0]
                nasa_id = meta.get("nasa_id")
                links = item.get("links") or []
                href = str((links[0] if links else {}).get("href") or "")
                title_desc = f"{meta.get('title', '')} {meta.get('description', '')}"
                if not nasa_id or not href or not _is_safe_text(title_desc):
                    continue
                med_url = href.replace("~thumb.", "~medium.").replace("http://", "https://")
                score = _relevance_score(title_desc, query_terms)
                if query_terms and score == 0:
                    continue
                scored.append((score, f"nasaimg_{nasa_id}", med_url))
            scored.sort(key=lambda x: (x[0], random.random()), reverse=True)
            return [(vid, url) for _, vid, url in scored[:6]]
        except Exception as exc:
            logger.warning("NASA image search failed for '%s': %s", query, exc)
            return []

    async def _search_openverse_photos(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        """Search keyless Openverse CC photo API with fast timeout and per-job circuit breaker."""
        cache_key = ("ov", query.lower().strip())
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]
        if self._openverse_failures >= 3:
            return []
        try:
            resp = await client.get(
                "https://api.openverse.org/v1/images/",
                headers={"User-Agent": USER_AGENT},
                params={
                    "q": query,
                    "category": "photograph",
                    "mature": "false",
                    "page_size": "15",
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            items = resp.json().get("results", [])
            scored: list[tuple[int, str, str]] = []
            query_terms = [t.lower() for t in query.split() if len(t) > 2]
            for item in items:
                oid = item.get("id")
                title = str(item.get("title") or "")
                if not oid or not _is_safe_text(title, allow_animations=False):
                    continue
                w = item.get("width") or 0
                h = item.get("height") or 0
                if w < 720 or h < 540:
                    continue
                raw_url = str(item.get("url") or "")
                thumb_url = str(item.get("thumbnail") or "")
                low_url = raw_url.lower()
                if any(ext in low_url for ext in (".jpg", ".jpeg", ".png")):
                    img_url = raw_url
                elif thumb_url.startswith("http"):
                    img_url = thumb_url
                else:
                    continue
                score = _relevance_score(title, query_terms)
                if query_terms and score == 0:
                    continue
                res_bonus = 4 if (w >= 1600 and h >= 1100) else (2 if (w >= 1000 and h >= 750) else 0)
                scored.append((score + res_bonus, str(oid), img_url))
            scored.sort(key=lambda x: (x[0], random.random()), reverse=True)
            out = [(f"ov_{oid}", img_url) for _, oid, img_url in scored[:8]]
            self._search_cache[cache_key] = out
            return out
        except Exception as exc:
            self._openverse_failures += 1
            if self._openverse_failures >= 3:
                logger.warning(
                    "Openverse failed %d times (%s); tripping circuit breaker for this job.",
                    self._openverse_failures,
                    exc,
                )
            else:
                logger.warning("Openverse photo search failed for '%s': %s", query, exc)
            return []

    async def _search_archive(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        """Search Internet Archive (archive.org) for diverse free MP4 videos (AI-verified before use)."""
        cache_key = ("arch", query.lower().strip())
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]
        try:
            resp = await client.get(
                "https://archive.org/advancedsearch.php",
                headers={"User-Agent": USER_AGENT},
                params={
                    "q": f"({query}) AND mediatype:movies",
                    "fl[]": ["identifier", "title", "description"],
                    "rows": "8",
                    "output": "json",
                },
                timeout=12.0,
            )
            resp.raise_for_status()
            docs = resp.json().get("response", {}).get("docs", [])
            query_terms = [t.lower() for t in query.split() if len(t) > 2]
            candidates: list[tuple[int, str]] = []
            for doc in docs:
                ident = doc.get("identifier")
                title_desc = f"{doc.get('title', '')} {doc.get('description', '')}"
                if not ident or not _is_safe_text(title_desc):
                    continue
                if any(bad in title_desc.lower() for bad in VIDEO_NOISE_WORDS):
                    continue
                score = _relevance_score(title_desc, query_terms)
                candidates.append((score, ident))

            candidates.sort(key=lambda x: (x[0], random.random()), reverse=True)
            results: list[tuple[str, str]] = []
            for _, ident in candidates[:4]:
                meta_resp = await client.get(
                    f"https://archive.org/metadata/{ident}/files",
                    headers={"User-Agent": USER_AGENT},
                    timeout=10.0,
                )
                if meta_resp.status_code != 200:
                    continue
                files = meta_resp.json().get("result", [])
                mp4s = [
                    f for f in files
                    if str(f.get("name", "")).lower().endswith(".mp4")
                    and 200_000 < int(f.get("size") or 0) < 35_000_000
                ]
                mp4s.sort(key=lambda f: int(f.get("size") or 0))
                if mp4s:
                    fname = mp4s[0]["name"]
                    url = f"https://archive.org/download/{ident}/{fname}"
                    results.append((f"ia_{ident}", url))
            self._search_cache[cache_key] = results
            return results
        except Exception as exc:
            logger.warning("Internet Archive search failed for '%s': %s", query, exc)
            return []

    async def _search_nasa(self, client: httpx.AsyncClient, query: str) -> list[tuple[str, str]]:
        """Search NASA Image & Video Library (used ONLY for Astronomy up to max_nasa)."""
        try:
            resp = await client.get(
                "https://images-api.nasa.gov/search",
                params={"q": query, "media_type": "video", "page_size": "10"},
                timeout=12.0,
            )
            resp.raise_for_status()
            items = resp.json().get("collection", {}).get("items", [])
            query_terms = [t.lower() for t in query.split() if len(t) > 2]
            candidates: list[tuple[int, str, str]] = []
            for item in items:
                meta = (item.get("data") or [{}])[0]
                nasa_id = meta.get("nasa_id")
                href = item.get("href")
                title_desc = f"{meta.get('title', '')} {meta.get('description', '')}"
                if not nasa_id or not href or not _is_safe_text(title_desc):
                    continue
                score = _relevance_score(title_desc, query_terms)
                candidates.append((score, nasa_id, href))

            candidates.sort(key=lambda x: x[0], reverse=True)
            results: list[tuple[str, str]] = []
            for _, nasa_id, href in candidates[:4]:
                assets_resp = await client.get(href, timeout=10.0)
                if assets_resp.status_code != 200:
                    continue
                assets = assets_resp.json()
                mp4s = [a for a in assets if isinstance(a, str) and a.endswith(".mp4")]
                preferred = sorted(
                    mp4s,
                    key=lambda u: 0 if "~medium." in u else (1 if "~mobile." in u else 2),
                )
                if preferred:
                    results.append((f"nasa_{nasa_id}", preferred[0].replace("http://", "https://")))
            return results
        except Exception as exc:
            logger.warning("NASA search failed for '%s': %s", query, exc)
            return []

    @staticmethod
    def _pick_pexels_url(video_obj: dict) -> Optional[str]:
        files = video_obj.get("video_files", [])
        mp4s = [f for f in files if f.get("file_type") == "video/mp4" and f.get("link")]
        if not mp4s:
            return None
        mp4s.sort(key=lambda f: abs((f.get("height") or 720) - 1080))
        return mp4s[0]["link"]

    async def _download_file(self, client: httpx.AsyncClient, url: str, dest: Path) -> Path:
        async with client.stream(
            "GET", url, headers={"User-Agent": USER_AGENT}, timeout=45.0, follow_redirects=True
        ) as resp:
            resp.raise_for_status()
            with dest.open("wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    f.write(chunk)
        return dest

    def _validate_media_file(self, path: Path) -> bool:
        return _is_valid_media_file(path)

    async def fetch_clips_for_beats(
        self,
        queries: list[str],
        output_dir: Path,
        fallback_query: str = "nature science",
        fallback_queries: tuple[str, ...] = (),
        nasa_ratio: float = 0.2,
        allow_animations: bool = True,
        previously_used_ids: Optional[set[str]] = None,
        video_topic: str = "",
        topic_fallback_queries: list[str] | tuple[str, ...] = (),
        target_duration_sec: float = 0.0,
        cut_max_sec: float = 2.5,
    ) -> tuple[list[Path], list[str]]:
        """Fetch diverse, topic-anchored unique visuals so every cut fits cut_max_sec with zero repeats."""
        output_dir.mkdir(parents=True, exist_ok=True)
        self._openverse_failures = 0
        self._search_cache = {}
        self._wm_cooldown_until = 0.0
        self._wp_cooldown_until = 0.0

        # Ensure enough beat slots so average cut length never exceeds cut_max_sec (e.g. 2.5s)
        min_required = (
            max(6, math.ceil(target_duration_sec / max(1.0, cut_max_sec)))
            if target_duration_sec > 0
            else min(len(queries), 6)
        )
        working_queries = list(queries)
        extra_pool = [_sanitize_search_query(q) for q in topic_fallback_queries if q]
        extra_idx = 0
        while len(working_queries) < min_required and extra_pool:
            working_queries.append(extra_pool[extra_idx % len(extra_pool)])
            extra_idx += 1

        used_ids: set[str] = set(previously_used_ids or set())
        max_nasa = 0 if nasa_ratio <= 0 else max(1, round(len(working_queries) * nasa_ratio))
        nasa_count = 0
        topic_only = video_topic.split("—")[-1].strip() if "—" in video_topic else video_topic
        is_bio_topic = any(
            k in f"{fallback_query} {topic_only}".lower()
            for k in (
                "biology", "animal", "fish", "bird", "insect", "plant", "jellyfish",
                "octopus", "coral", "fungus", "frog", "spider", "shrimp", "snail",
                "slime", "algae", "shark", "whale", "beetle", "organism", "wildlife", "nature",
            )
        )

        # Unified Vision-verified pipeline (1-3 API calls total per Short, targeting 50%-100% real videos):
        #   Pass 1: For every beat, find & locally validate 1 candidate (exact video -> 2-noun/fallback video -> video+photo), then run 1 check_batch
        #   Pass 2: Up to 3 fallback rounds (round 0 same-topic videos+photos -> round 1 crisp interleaved photos -> round 2 emergency channel photos)
        video_exts = {".mp4", ".webm", ".ogv", ".ogg", ".mov", ".mkv"}

        def _ext_from_url(u: str) -> str:
            low_u = u.lower().split("?")[0]
            if any(k in low_u for k in (".jpg", ".jpeg", ".png", ".webp")):
                return ".jpg"
            if low_u.endswith(".ogv") or low_u.endswith(".ogg") or ".ogv" in low_u or ".ogg" in low_u:
                return ".ogv"
            if ".webm" in low_u:
                return ".webm"
            return ".mp4"

        chosen: list[Optional[tuple[Path, bool, str, bool]]] = [None] * len(working_queries)
        async with httpx.AsyncClient() as client:
            batch_downloads: list[tuple[int, Path, str, bool, str]] = []
            for idx, raw_q in enumerate(working_queries):
                cleaned_q = _sanitize_search_query(raw_q)
                safe_q = cleaned_q if _is_safe_text(cleaned_q, allow_animations=allow_animations) else fallback_query
                simple_q = _simplify_query(safe_q, max_terms=2)
                if simple_q.lower() == safe_q.lower():
                    broad_q = extra_pool[idx % len(extra_pool)] if extra_pool else ""
                else:
                    broad_q = simple_q

                search_specs: list[tuple[str, bool]] = [(safe_q, True)]
                if broad_q and broad_q.lower() != safe_q.lower():
                    search_specs.append((broad_q, True))
                search_specs.append((safe_q, False))

                prefer_nasa = nasa_ratio >= 0.4 and (idx % 2 == 0) and (nasa_count < max_nasa)
                allow_nasa = nasa_count < max_nasa
                picked = False
                for search_q, videos_only in search_specs:
                    cands = await self._collect_candidates(
                        client,
                        search_q,
                        used_ids,
                        allow_nasa=allow_nasa,
                        prefer_nasa=prefer_nasa,
                        allow_animations=allow_animations,
                        include_photos=(not videos_only),
                        photos_only=False,
                        videos_only=videos_only,
                        include_inaturalist=is_bio_topic,
                    )
                    for vid, url, is_nasa in cands:
                        if vid in used_ids:
                            continue
                        used_ids.add(vid)
                        ext = _ext_from_url(url)
                        temp_path = output_dir / f"cand_p1_{idx:02d}_{vid}{ext}"
                        try:
                            await self._download_file(client, url, temp_path)
                            ok_file = await asyncio.to_thread(self._validate_media_file, temp_path)
                            if not ok_file:
                                logger.warning("Discarding corrupt/unreadable candidate %s (%s)", vid, ext)
                                temp_path.unlink(missing_ok=True)
                                continue
                            batch_downloads.append((idx, temp_path, raw_q, is_nasa, vid))
                            picked = True
                            break
                        except Exception as exc:
                            logger.warning("Download failed for %s: %s", vid, exc)
                            temp_path.unlink(missing_ok=True)
                    if picked:
                        break

            if batch_downloads:
                if self.safety_filter is not None:
                    verdicts = await asyncio.to_thread(
                        self.safety_filter.check_batch,
                        [(p, q) for _, p, q, _, _ in batch_downloads],
                        output_dir,
                        allow_animations=allow_animations,
                        video_topic=video_topic,
                    )
                else:
                    verdicts = [(True, "ok")] * len(batch_downloads)

                for (idx, temp_path, raw_q, is_nasa, vid), (ok, reason) in zip(batch_downloads, verdicts):
                    if ok:
                        final_path = output_dir / f"raw_{idx:02d}{temp_path.suffix}"
                        temp_path.replace(final_path)
                        chosen[idx] = (final_path, is_nasa, vid, True)
                        if is_nasa:
                            nasa_count += 1
                    else:
                        logger.warning("REJECTED clip %s for '%s': %s", vid, raw_q, reason)
                        temp_path.unlink(missing_ok=True)

            # Emergency safe NASA fallback only up to max_nasa (Astronomy only)
            fb_list = list(SAFE_NASA_FALLBACK_QUERIES)
            random.shuffle(fb_list)
            for idx, item in enumerate(chosen):
                if item is not None or nasa_count >= max_nasa:
                    continue
                for fb in fb_list:
                    for vid, url in await self._search_nasa(client, fb):
                        if vid not in used_ids:
                            used_ids.add(vid)
                            final_path = output_dir / f"raw_{idx:02d}.mp4"
                            try:
                                await self._download_file(client, url, final_path)
                                if not await asyncio.to_thread(self._validate_media_file, final_path):
                                    final_path.unlink(missing_ok=True)
                                    continue
                                chosen[idx] = (final_path, True, vid, False)
                                nasa_count += 1
                                break
                            except Exception as exc:
                                logger.warning("NASA fallback download failed for %s: %s", vid, exc)
                                final_path.unlink(missing_ok=True)
                    if chosen[idx] is not None:
                        break

            # Stage A (same-topic pool) + Stage B (channel pool only if short)
            topic_fb_pool: list[str] = []
            seen_fb: set[str] = set()
            for candidate_q in [
                *[_sanitize_search_query(q) for q in topic_fallback_queries],
                _simplify_query(topic_only, max_terms=3) if topic_only else "",
                *[_simplify_query(_sanitize_search_query(q), max_terms=2) for q in working_queries],
            ]:
                cq = _sanitize_search_query(str(candidate_q).strip())
                if cq and cq.lower() not in seen_fb and _is_safe_text(cq, allow_animations=False):
                    seen_fb.add(cq.lower())
                    topic_fb_pool.append(cq)

            channel_fb_pool = [
                _sanitize_search_query(q)
                for q in (list(fallback_queries) if fallback_queries else [fallback_query])
                if q and q.lower() not in seen_fb
            ]

            min_unique = min(len(working_queries), 5)
            for fb_round in range(4):
                if not any(c is None for c in chosen):
                    break
                current_ready = sum(1 for c in chosen if c is not None)
                if fb_round == 1 and current_ready >= max(min_required, 8):
                    break
                if fb_round == 2 and current_ready >= min_required:
                    break
                if fb_round == 3 and current_ready >= min_unique:
                    break

                if fb_round in (0, 1):
                    active_pool = list(topic_fb_pool) or list(channel_fb_pool)
                elif fb_round == 2:
                    active_pool = list(dict.fromkeys([*channel_fb_pool, *topic_fb_pool]))
                else:
                    active_pool = list(dict.fromkeys([
                        *channel_fb_pool,
                        "science laboratory glass",
                        "crystal mineral macro",
                        "prism light spectrum",
                        "liquid droplets macro",
                        *topic_fb_pool,
                    ]))
                if not active_pool:
                    break

                fb_downloads: list[tuple[int, Path, str, str]] = []
                ready_items = [c for c in chosen if c is not None]
                cur_vid_cnt = sum(1 for p, _, _, _ in ready_items if p.suffix.lower() in video_exts)
                need_more_video = (not ready_items) or (cur_vid_cnt * 2 < len(ready_items))
                query_limit = len(active_pool) if fb_round >= 2 else 4
                for idx, item in enumerate(chosen):
                    if item is not None:
                        continue
                    offset = (idx + fb_round * 2) % len(active_pool)
                    rotated_queries = (active_pool[offset:] + active_pool[:offset])[:query_limit]
                    downloaded_fb = False
                    for fb_q in rotated_queries:
                        ov_cands = await self._search_openverse_photos(client, fb_q)
                        inat_cands = await self._search_inaturalist_photos(client, fb_q) if is_bio_topic else []
                        wp_cands = await self._search_wikipedia_images(client, fb_q)
                        wm_cands = await self._search_wikimedia_photos(client, fb_q)
                        interleaved_photos: list[tuple[str, str]] = []
                        if fb_round >= 1:
                            # Crisp non-Wikimedia sources first in photo fallback rounds to beat Wikimedia 429s & video noise
                            max_len = max(len(ov_cands), len(inat_cands), len(wp_cands), len(wm_cands), 0)
                            for k in range(max_len):
                                if k < len(ov_cands):
                                    interleaved_photos.append(ov_cands[k])
                                if k < len(inat_cands):
                                    interleaved_photos.append(inat_cands[k])
                                if k < len(wp_cands):
                                    interleaved_photos.append(wp_cands[k])
                                if k < len(wm_cands):
                                    interleaved_photos.append(wm_cands[k])
                            if nasa_count < max_nasa:
                                interleaved_photos.extend(await self._search_nasa_images(client, fb_q))
                            if fb_round == 3:
                                wm_vid_cands = await self._search_wikimedia_videos_smart(client, fb_q, used_ids)
                                cand_stream = [*interleaved_photos, *wm_vid_cands]
                            else:
                                cand_stream = interleaved_photos
                        else:
                            max_len = max(len(wm_cands), len(wp_cands), len(inat_cands), len(ov_cands), 0)
                            for k in range(max_len):
                                if k < len(wm_cands):
                                    interleaved_photos.append(wm_cands[k])
                                if k < len(wp_cands):
                                    interleaved_photos.append(wp_cands[k])
                                if k < len(inat_cands):
                                    interleaved_photos.append(inat_cands[k])
                                if k < len(ov_cands):
                                    interleaved_photos.append(ov_cands[k])
                            wm_vid_cands = await self._search_wikimedia_videos_smart(client, fb_q, used_ids)
                            arch_cands = [
                                (v, u) for v, u in await self._search_archive(client, fb_q) if v not in used_ids
                            ]
                            video_cands = [*wm_vid_cands, *arch_cands]
                            cand_stream = (
                                [*video_cands, *interleaved_photos]
                                if need_more_video
                                else [*wm_vid_cands, *interleaved_photos, *arch_cands]
                            )
                        for vid, url in cand_stream:
                            if vid not in used_ids:
                                used_ids.add(vid)
                                ext = _ext_from_url(url)
                                temp_path = output_dir / f"fb_r{fb_round}_{idx:02d}_{vid}{ext}"
                                try:
                                    await self._download_file(client, url, temp_path)
                                    if not await asyncio.to_thread(self._validate_media_file, temp_path):
                                        logger.warning("Discarding corrupt fallback %s (%s)", vid, ext)
                                        temp_path.unlink(missing_ok=True)
                                        continue
                                    fb_downloads.append((idx, temp_path, fb_q, vid))
                                    downloaded_fb = True
                                    break
                                except Exception as exc:
                                    logger.warning("Fallback media download failed for %s: %s", vid, exc)
                                    temp_path.unlink(missing_ok=True)
                        if downloaded_fb:
                            break

                if fb_downloads:
                    fb_anchor_topic = (
                        f"{fallback_query} visual experiment" if fb_round >= 2 else video_topic
                    )
                    if self.safety_filter is not None:
                        fb_verdicts = await asyncio.to_thread(
                            self.safety_filter.check_batch,
                            [(p, q) for _, p, q, _ in fb_downloads],
                            output_dir,
                            allow_animations=allow_animations,
                            video_topic=fb_anchor_topic,
                        )
                    else:
                        fb_verdicts = [(True, "ok")] * len(fb_downloads)

                    for (idx, temp_path, fb_q, vid), (ok, reason) in zip(fb_downloads, fb_verdicts):
                        if ok:
                            final_path = output_dir / f"raw_{idx:02d}{temp_path.suffix}"
                            temp_path.replace(final_path)
                            chosen[idx] = (final_path, False, vid, False)
                        else:
                            logger.warning("REJECTED fallback clip %s for '%s': %s", vid, fb_q, reason)
                            temp_path.unlink(missing_ok=True)

        # Beat 0 (Cover / Opening Hook) protection: prefer a primary real video at position 0, else first primary clip
        ordered_items = [item for item in chosen if item is not None]
        topic_video_items = [item for item in ordered_items if item[0].suffix.lower() in video_exts]
        if len(topic_video_items) >= max(min_required, 10):
            # Auto 100% Video Mode when >=10 strictly on-topic real videos were found
            ordered_items = topic_video_items
        if ordered_items:
            first_is_primary_video = ordered_items[0][3] and (ordered_items[0][0].suffix.lower() in video_exts)
            if not first_is_primary_video:
                best_pos: Optional[int] = None
                for pos, item in enumerate(ordered_items):
                    if item[3] and (item[0].suffix.lower() in video_exts):
                        best_pos = pos
                        break
                if best_pos is None and not ordered_items[0][3]:
                    for pos, item in enumerate(ordered_items):
                        if item[3]:
                            best_pos = pos
                            break
                if best_pos is not None and best_pos != 0:
                    ordered_items.insert(0, ordered_items.pop(best_pos))
                    logger.info("Promoted %s to Beat 0 (cover frame).", ordered_items[0][2])

        # Strict zero-duplicate enforcement: drop unfilled beats rather than ever reusing a clip
        downloaded: list[Path] = []
        newly_used_ids: list[str] = []
        seen_paths: set[Path] = set()
        seen_vids: set[str] = set()
        for path, _is_nasa, vid, _is_primary in ordered_items:
            if path in seen_paths or vid in seen_vids:
                continue
            seen_paths.add(path)
            seen_vids.add(vid)
            downloaded.append(path)
            newly_used_ids.append(vid)

        min_unique = min(len(working_queries), 5)
        if len(downloaded) < min_unique:
            raise RuntimeError(
                f"Only {len(downloaded)} unique safe visuals found (minimum {min_unique} required to prevent repetition)"
            )

        assert len(downloaded) == len(set(downloaded))
        assert len(newly_used_ids) == len(set(newly_used_ids))
        total_cnt = len(downloaded)
        video_cnt = sum(1 for p in downloaded if p.suffix.lower() in video_exts)
        photo_cnt = total_cnt - video_cnt
        logger.info(
            "Downloaded %d unique AI-verified visuals: %d real videos (%.0f%%) / %d crisp photos (%.0f%%) [%d NASA / %d non-NASA, skipped %d past clips]",
            total_cnt,
            video_cnt,
            (100.0 * video_cnt / total_cnt) if total_cnt else 0.0,
            photo_cnt,
            (100.0 * photo_cnt / total_cnt) if total_cnt else 0.0,
            nasa_count,
            total_cnt - nasa_count,
            len(previously_used_ids or ()),
        )
        return downloaded, newly_used_ids

    async def _collect_candidates(
        self,
        client: httpx.AsyncClient,
        query: str,
        used_ids: set[str],
        allow_nasa: bool,
        prefer_nasa: bool = False,
        allow_animations: bool = True,
        include_photos: bool = True,
        photos_only: bool = False,
        videos_only: bool = False,
        include_inaturalist: bool = True,
    ) -> list[tuple[str, str, bool]]:
        """Return prioritized list of (vid, url, is_nasa): real videos first, then interleaved crisp science photos."""
        if photos_only and not videos_only:
            wm = [(v, u, False) for v, u in await self._search_wikimedia_photos(client, query) if v not in used_ids]
            wp = [(v, u, False) for v, u in await self._search_wikipedia_images(client, query) if v not in used_ids]
            inat = (
                [(v, u, False) for v, u in await self._search_inaturalist_photos(client, query) if v not in used_ids]
                if include_inaturalist
                else []
            )
            ov = [(v, u, False) for v, u in await self._search_openverse_photos(client, query) if v not in used_ids]
            interleaved: list[tuple[str, str, bool]] = []
            max_len = max(len(wm), len(wp), len(inat), len(ov), 0)
            for k in range(max_len):
                if k < len(wm):
                    interleaved.append(wm[k])
                if k < len(wp):
                    interleaved.append(wp[k])
                if k < len(inat):
                    interleaved.append(inat[k])
                if k < len(ov):
                    interleaved.append(ov[k])
            if allow_nasa:
                for vid, url in await self._search_nasa_images(client, query):
                    if vid not in used_ids:
                        interleaved.append((vid, url, True))
            return interleaved

        non_nasa: list[tuple[str, str, bool]] = []
        nasa_list: list[tuple[str, str, bool]] = []

        if not self._pexels_disabled and self.pexels_api_key:
            for orientation in ("portrait", None):
                if self._pexels_disabled:
                    break
                videos = await self._search_pexels(client, query, orientation=orientation)
                for v in videos:
                    vid = f"pexels_{v.get('id')}"
                    if vid in used_ids or (v.get("duration") or 0) < 2:
                        continue
                    url = self._pick_pexels_url(v)
                    if url:
                        non_nasa.append((vid, url, False))

        for vid, url in await self._search_pixabay(client, query):
            if vid not in used_ids:
                non_nasa.append((vid, url, False))

        for vid, url in await self._search_wikimedia_videos_smart(client, query, used_ids):
            if vid not in used_ids:
                non_nasa.append((vid, url, False))

        for vid, url in await self._search_archive(client, query):
            if vid not in used_ids:
                non_nasa.append((vid, url, False))

        if include_photos and not videos_only:
            wm = [(v, u, False) for v, u in await self._search_wikimedia_photos(client, query) if v not in used_ids]
            wp = [(v, u, False) for v, u in await self._search_wikipedia_images(client, query) if v not in used_ids]
            inat = (
                [(v, u, False) for v, u in await self._search_inaturalist_photos(client, query) if v not in used_ids]
                if include_inaturalist
                else []
            )
            ov = [(v, u, False) for v, u in await self._search_openverse_photos(client, query) if v not in used_ids]
            max_len = max(len(wm), len(wp), len(inat), len(ov), 0)
            for k in range(max_len):
                if k < len(wm):
                    non_nasa.append(wm[k])
                if k < len(wp):
                    non_nasa.append(wp[k])
                if k < len(inat):
                    non_nasa.append(inat[k])
                if k < len(ov):
                    non_nasa.append(ov[k])

        if allow_nasa:
            for vid, url in await self._search_nasa(client, query):
                if vid not in used_ids:
                    nasa_list.append((vid, url, True))
            if include_photos and not videos_only:
                for vid, url in await self._search_nasa_images(client, query):
                    if vid not in used_ids:
                        nasa_list.append((vid, url, True))

        if prefer_nasa:
            return nasa_list + non_nasa
        return non_nasa + nasa_list
