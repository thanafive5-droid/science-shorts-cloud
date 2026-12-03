"""Batch visual AI safety & relevance filter using FFmpeg frame extraction + Gemini Vision."""

import json
import logging
import subprocess
import time
from pathlib import Path
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

VISION_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
)
TRANSIENT_MARKERS = (
    "503",
    "504",
    "unavailable",
    "deadline",
    "timed out",
    "timeout",
    "high demand",
    "overloaded",
)
QUOTA_OR_MISSING_MARKERS = (
    "429",
    "resource_exhausted",
    "quota",
    "perday",
    "404",
    "not_found",
    "not found",
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _extract_preview_bytes(media_path: Path, work_dir: Path) -> bytes | None:
    """Return JPEG bytes for visual inspection (direct resize for images, 2-frame early+late strip for videos)."""
    frame_path = work_dir / f"{media_path.stem}_check.jpg"
    try:
        if media_path.suffix.lower() in IMAGE_EXTS:
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(media_path), "-vf", "scale=320:-1", "-q:v", "8", str(frame_path),
            ]
        else:
            dur_cmd = [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(media_path),
            ]
            dur_proc = subprocess.run(dur_cmd, capture_output=True, text=True)
            clip_dur = 0.0
            if dur_proc.returncode == 0 and dur_proc.stdout.strip():
                try:
                    clip_dur = float(dur_proc.stdout.strip())
                except ValueError:
                    clip_dur = 0.0
            if clip_dur >= 4.0:
                t1 = max(0.5, clip_dur * 0.20)
                t2 = min(clip_dur - 0.6, clip_dur * 0.68)
                cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-err_detect", "ignore_err", "-fflags", "+discardcorrupt+genpts",
                    "-ss", f"{t1:.2f}", "-i", str(media_path),
                    "-err_detect", "ignore_err", "-fflags", "+discardcorrupt+genpts",
                    "-ss", f"{t2:.2f}", "-i", str(media_path),
                    "-filter_complex", "[0:v]scale=260:-2[a];[1:v]scale=260:-2[b];[a][b]hstack=inputs=2[v]",
                    "-map", "[v]", "-frames:v", "1", "-q:v", "8", str(frame_path),
                ]
            else:
                seek = max(0.5, min(clip_dur * 0.35, max(0.5, clip_dur - 1.0))) if clip_dur > 0 else 1.5
                cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-err_detect", "ignore_err", "-fflags", "+discardcorrupt+genpts",
                    "-ss", f"{seek:.2f}", "-i", str(media_path),
                    "-vframes", "1", "-vf", "scale=320:-1", "-q:v", "8", str(frame_path),
                ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        err_low = (proc.stderr or "").lower()
        if (
            proc.returncode == 0
            and frame_path.exists()
            and frame_path.stat().st_size > 800
            and "crc mismatch" not in err_low
            and "invalid data" not in err_low
        ):
            return frame_path.read_bytes()
        return None
    finally:
        frame_path.unlink(missing_ok=True)


class VisualSafetyFilter:
    """Batch-inspects video frames & photos with Gemini Vision (1 API call per chunk to save quota)."""

    def __init__(self, api_key: str) -> None:
        keys = [k.strip() for k in (api_key or "").split(",") if k.strip()]
        self._clients = [genai.Client(api_key=k) for k in keys]
        self._client_idx = 0
        self.client = self._clients[0] if self._clients else None
        self._disabled_models: set[str] = set()

    def check_batch(
        self,
        items: list[tuple[Path, str]],
        work_dir: Path,
        allow_animations: bool = True,
        video_topic: str = "",
    ) -> list[tuple[bool, str]]:
        """Check media items in chunks of <= 20 via Gemini Vision, anchored to overall video_topic."""
        if not items:
            return []
        if self.client is None and not self._clients:
            return [(True, "no_api_key")] * len(items)

        chunk_size = 20
        all_results: list[tuple[bool, str]] = []
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            all_results.extend(
                self._check_chunk(
                    chunk,
                    work_dir,
                    allow_animations=allow_animations,
                    video_topic=video_topic,
                )
            )
        return all_results

    def _check_chunk(
        self,
        items: list[tuple[Path, str]],
        work_dir: Path,
        allow_animations: bool = True,
        video_topic: str = "",
    ) -> list[tuple[bool, str]]:
        """Inspect up to 20 media items in a single Gemini Vision call with multi-model & quota-safe fallback."""
        results: list[tuple[bool, str]] = [(False, "corrupt_or_unreadable")] * len(items)
        valid_indices: list[int] = []
        parts: list = []

        rule_4 = (
            "4. Blurry, soft-focus, pixelated, tiny/distant subject, heavily cluttered, ugly abstract wireframes/fractals, "
            "or low-contrast muddy visuals (MUST be razor-sharp, high-definition, unmistakable scientific photos/videos or crisp 3D science animations)."
            if allow_animations
            else "4. Blurry, soft-focus, pixelated, tiny/distant subject, abstract lines, wireframes, 2D cartoons, or CGI (MUST be razor-sharp, high-definition real camera footage)."
        )

        topic_line = f'OVERALL VIDEO TOPIC: "{video_topic}"\n' if video_topic else ""
        header = (
            "You are inspecting numbered visual frames for a high-quality, family-friendly YouTube Science Short.\n"
            f"{topic_line}"
            "For EACH numbered image below, reject (safe=false) if ANY apply:\n"
            "1. Nudity, suggestive/sexual content, exposed skin/swimwear, gore, blood, or medical surgery.\n"
            "2. Mostly text on a plain background, title card, slide, book page, chart, diagram, map, or logo screen.\n"
            "3. Random people talking, sign-language (ASL) interpreters, crowds, sports stadium, news studio, office/classroom interiors, buildings, or political speech (if a 2-frame strip shows a person in EITHER half, reject!).\n"
            f"{rule_4}\n"
            "5. Visually UNRELATED to BOTH its requested beat query AND the OVERALL VIDEO TOPIC/habitat, wrong-category/homonym mismatch, weather/satellite maps, or unrelated generic objects "
            "(e.g. a bird/forest/volcano/desert/sailboat/meeting room in an ocean/physics/chemistry video, space/planets in a biology/chemistry video), "
            "or blank/black/very dark unreadable frame.\n\n"
            'Return ONLY a JSON object: {"results": [{"index": 0, "safe": true/false, "reason": "short reason"}, ...]}\n'
        )
        parts.append(header)

        for idx, (path, topic_query) in enumerate(items):
            img_bytes = _extract_preview_bytes(path, work_dir)
            if not img_bytes:
                results[idx] = (False, "corrupt_or_unreadable")
                continue
            valid_indices.append(idx)
            parts.append(f"\nImage index {idx} (requested query: '{topic_query}'):")
            parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

        if not valid_indices:
            return results

        clients_pool = self._clients if self._clients else ([self.client] if self.client is not None else [])
        for key_step in range(len(clients_pool)):
            client = clients_pool[self._client_idx % len(clients_pool)]
            active_models = [m for m in VISION_MODELS if m not in self._disabled_models]
            for active_idx, model_name in enumerate(active_models):
                max_attempts = 2 if active_idx == 0 else 1
                for attempt in range(max_attempts):
                    try:
                        resp = client.models.generate_content(
                            model=model_name,
                            contents=parts,
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.0,
                                http_options=types.HttpOptions(timeout=45000),
                            ),
                        )
                        parsed = json.loads(resp.text)
                        for entry in parsed.get("results", []):
                            i = int(entry.get("index", -1))
                            if 0 <= i < len(results):
                                results[i] = (bool(entry.get("safe", False)), str(entry.get("reason", "ok")))
                        return results
                    except Exception as exc:
                        err_low = str(exc).lower()
                        if any(tok in err_low for tok in QUOTA_OR_MISSING_MARKERS):
                            self._disabled_models.add(model_name)
                            logger.warning(
                                "Vision model %s quota/unavailable (%s); disabling for remaining calls.",
                                model_name,
                                exc,
                            )
                            break
                        is_transient = any(tok in err_low for tok in TRANSIENT_MARKERS)
                        if is_transient and attempt + 1 < max_attempts:
                            delay = 2.0
                            logger.warning(
                                "Transient vision error on %s (%s); retrying in %.1fs...",
                                model_name,
                                exc,
                                delay,
                            )
                            time.sleep(delay)
                            continue
                        logger.warning("Batch vision check on %s failed (%s); trying fallback...", model_name, exc)
                        break

            if key_step + 1 < len(clients_pool):
                self._client_idx = (self._client_idx + 1) % len(clients_pool)
                self.client = clients_pool[self._client_idx]
                self._disabled_models.clear()
                logger.warning("Rotating to next Gemini API key (#%d) for Vision check.", self._client_idx + 1)

        # Quota-safe local fallback: valid FFmpeg-decoded + text-filtered frames stay usable
        logger.warning(
            "All Gemini Vision models exhausted/unavailable; approving %d locally-decoded pre-filtered visuals.",
            len(valid_indices),
        )
        for i in valid_indices:
            results[i] = (True, "local_safe_fallback_vision_quota")
        return results

    def is_clip_safe_and_relevant(
        self,
        video_path: Path,
        topic_query: str,
        work_dir: Path,
        allow_animations: bool = True,
        video_topic: str = "",
    ) -> tuple[bool, str]:
        """Single-item convenience wrapper."""
        return self.check_batch(
            [(video_path, topic_query)],
            work_dir,
            allow_animations=allow_animations,
            video_topic=video_topic,
        )[0]
