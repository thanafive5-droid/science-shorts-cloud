"""Text-to-speech synthesis with word-level timestamps and exact ffprobe duration."""

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
import edge_tts
from tenacity import retry, stop_after_attempt, wait_exponential


def _smooth_narration_for_tts(text: str) -> str:
    """Normalize punctuation and dashes so Edge Neural TTS speaks smoothly without glitchy pauses."""
    cleaned = text.replace("—", ", ").replace("–", ", ").replace("--", ", ")
    cleaned = re.sub(r'["()\[\]]+', "", cleaned)
    cleaned = re.sub(r"\s*,\s*\.", ".", cleaned)
    cleaned = re.sub(r"\.\s*,", ".", cleaned)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\s+([,!?.;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

logger = logging.getLogger(__name__)


@dataclass
class WordTiming:
    """Exact start/end time in seconds for a spoken word."""

    text: str
    start_sec: float
    end_sec: float


@dataclass
class TTSResult:
    """Synthesized audio file plus word timings, narrative cue timestamps, and total duration."""

    audio_path: Path
    duration_sec: float
    words: list[WordTiming]
    twist_sec: float = 0.0
    payoff_sec: float = 0.0


def _split_into_sentences(text: str) -> list[str]:
    """Split narration into natural complete sentences, merging tiny (<3 word) fragments."""
    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    if not raw_parts:
        return [text.strip()] if text.strip() else []
    merged: list[str] = []
    for part in raw_parts:
        if merged and len(part.split()) < 3:
            merged[-1] = f"{merged[-1]} {part}".strip()
        else:
            merged.append(part)
    if len(merged) >= 2 and len(merged[0].split()) < 3:
        merged[1] = f"{merged[0]} {merged[1]}".strip()
        merged.pop(0)
    return merged


def _prosody_for_sentence(
    idx: int, total: int, sentence: str, base_rate_pct: int = 5
) -> tuple[str, str]:
    """Compute natural Grova/Zack-D style (rate, pitch) contour across hook -> setup -> twist -> payoff."""
    s = sentence.strip()
    is_question = s.endswith("?")
    is_exclaim = s.endswith("!")
    twist_idx = max(1, int(total * 0.55)) if total >= 4 else -1

    if idx == 0:
        # Hook: lifted curiosity inflection & slightly brisker draw-in
        pitch_hz = 5 if is_question else 4
        rate_pct = base_rate_pct + 2
    elif idx == twist_idx:
        # Turning point / twist: slightly lower pitch & measured pause-like pace to lean viewer in
        pitch_hz = -3
        rate_pct = base_rate_pct - 2
    elif idx == total - 1 and total >= 2:
        # Final payoff: warm punchy upward release
        pitch_hz = 4 if (is_question or is_exclaim) else 3
        rate_pct = base_rate_pct + 1
    else:
        pitch_hz = 2 if is_question else (1 if is_exclaim else 0)
        rate_pct = base_rate_pct

    clamped_rate = max(2, min(9, rate_pct))
    clamped_pitch = max(-4, min(5, pitch_hz))
    return f"{clamped_rate:+d}%", f"{clamped_pitch:+d}Hz"


def _probe_audio_duration(audio_path: Path) -> float:
    """Measure exact audio duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            return float(proc.stdout.strip())
        except ValueError:
            pass
    return 0.0


def _estimate_word_timings(text: str, total_audio_sec: float) -> list[WordTiming]:
    """Fallback proportional word timings if Edge TTS omits WordBoundary events."""
    raw_words = [w for w in text.split() if w.strip()]
    if not raw_words or total_audio_sec <= 0:
        return []
    total_chars = sum(max(len(w), 1) for w in raw_words)
    timings: list[WordTiming] = []
    cursor = 0.0
    for w in raw_words:
        dur = total_audio_sec * (max(len(w), 1) / total_chars)
        timings.append(WordTiming(text=w, start_sec=cursor, end_sec=cursor + dur))
        cursor += dur
    return timings


FALLBACK_VOICES = (
    "en-US-AndrewMultilingualNeural",
    "en-US-BrianNeural",
    "en-US-AvaMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
)


class TTSEngine:
    """Synthesizes English voiceovers and extracts word boundaries + exact duration."""

    def __init__(self, voice: str = "en-US-AndrewMultilingualNeural", rate: str = "+5%") -> None:
        self.voice = voice
        self.rate = rate

    async def synthesize(
        self,
        text: str,
        output_audio_path: Path,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSResult:
        """Try primary voice then fallback voices if Microsoft Edge TTS returns NoAudioReceived."""
        chosen_voice = voice or self.voice
        chosen_rate = rate or self.rate
        candidate_voices = list(dict.fromkeys([chosen_voice, *FALLBACK_VOICES]))
        last_err: Exception | None = None
        for voice_name in candidate_voices:
            try:
                return await self._synthesize_with_voice(text, output_audio_path, voice_name, chosen_rate)
            except Exception as exc:
                logger.warning("Edge TTS voice %s failed (%s); trying next voice...", voice_name, exc)
                last_err = exc
        raise RuntimeError(f"All Edge TTS voices failed: {last_err}") from last_err

    async def _synthesize_single_pass(
        self,
        clean_text: str,
        output_path: Path,
        voice_name: str,
        rate_str: str,
        pitch_str: str = "+1Hz",
    ) -> tuple[float, list[WordTiming]]:
        """Synthesize one text chunk via Edge TTS with WordBoundary timestamps."""
        try:
            communicate = edge_tts.Communicate(
                text=clean_text,
                voice=voice_name,
                rate=rate_str,
                pitch=pitch_str,
                boundary="WordBoundary",
            )
        except TypeError:
            try:
                communicate = edge_tts.Communicate(
                    text=clean_text, voice=voice_name, rate=rate_str, pitch=pitch_str
                )
            except TypeError:
                communicate = edge_tts.Communicate(text=clean_text, voice=voice_name, rate=rate_str)

        words: list[WordTiming] = []
        audio_chunks = bytearray()
        max_end_sec = 0.0

        async for chunk in communicate.stream():
            chunk_type = chunk.get("type")
            if chunk_type == "audio":
                audio_chunks.extend(chunk["data"])
            elif chunk_type in ("WordBoundary", "SentenceBoundary"):
                start_sec = chunk["offset"] / 10_000_000.0
                dur_sec = chunk["duration"] / 10_000_000.0
                end_sec = start_sec + dur_sec
                word_text = str(chunk.get("text", "")).strip()
                if word_text and chunk_type == "WordBoundary":
                    words.append(WordTiming(text=word_text, start_sec=start_sec, end_sec=end_sec))
                if end_sec > max_end_sec:
                    max_end_sec = end_sec

        if not audio_chunks:
            raise RuntimeError("Edge TTS returned empty audio")

        output_path.write_bytes(bytes(audio_chunks))
        probed_sec = _probe_audio_duration(output_path)
        actual_sec = max(probed_sec, max_end_sec)
        if not words and actual_sec > 0:
            words = _estimate_word_timings(clean_text, actual_sec)
        return actual_sec, words

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=6))
    async def _synthesize_with_voice(
        self, text: str, output_audio_path: Path, voice_name: str, rate: str | None = None
    ) -> TTSResult:
        """Generate expressive multi-sentence voiceover with natural intonation contour + word timings."""
        effective_rate = rate or self.rate
        m_rate = re.search(r"([+-]?\d+)", effective_rate)
        base_rate_pct = int(m_rate.group(1)) if m_rate else 5

        clean_text = _smooth_narration_for_tts(text) or text
        output_audio_path.parent.mkdir(parents=True, exist_ok=True)
        sentences = _split_into_sentences(clean_text)

        words: list[WordTiming] = []
        twist_sec = 0.0
        payoff_sec = 0.0
        actual_audio_sec = 0.0
        seg_paths: list[Path] = []

        if len(sentences) >= 2:
            try:
                cursor_sec = 0.0
                twist_idx = max(1, int(len(sentences) * 0.55)) if len(sentences) >= 4 else -1
                for idx, sent in enumerate(sentences):
                    seg_rate, seg_pitch = _prosody_for_sentence(idx, len(sentences), sent, base_rate_pct)
                    seg_path = output_audio_path.parent / f"_tts_seg_{idx:02d}.mp3"
                    seg_paths.append(seg_path)
                    seg_dur, seg_words = await self._synthesize_single_pass(
                        sent, seg_path, voice_name, seg_rate, seg_pitch
                    )
                    if idx == twist_idx:
                        twist_sec = round(cursor_sec, 3)
                    if idx == len(sentences) - 1:
                        payoff_sec = round(cursor_sec, 3)
                    for w in seg_words:
                        words.append(
                            WordTiming(
                                text=w.text,
                                start_sec=w.start_sec + cursor_sec,
                                end_sec=w.end_sec + cursor_sec,
                            )
                        )
                    cursor_sec += seg_dur

                # Concatenate sentence MP3 segments seamlessly via FFmpeg filter_complex
                ff_cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
                for sp in seg_paths:
                    ff_cmd.extend(["-i", str(sp)])
                concat_in = "".join(f"[{i}:a]" for i in range(len(seg_paths)))
                ff_cmd.extend([
                    "-filter_complex",
                    f"{concat_in}concat=n={len(seg_paths)}:v=0:a=1[aout]",
                    "-map",
                    "[aout]",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    str(output_audio_path),
                ])
                proc = subprocess.run(ff_cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(f"FFmpeg TTS stitch failed: {proc.stderr.strip()}")
                probed_sec = _probe_audio_duration(output_audio_path)
                actual_audio_sec = max(probed_sec, cursor_sec)
            except Exception as exc:
                logger.warning("Multi-segment expressive TTS fallback to single pass (%s)", exc)
                words = []
                twist_sec = 0.0
                payoff_sec = 0.0
                actual_audio_sec = 0.0
            finally:
                for sp in seg_paths:
                    sp.unlink(missing_ok=True)

        if actual_audio_sec <= 0.0:
            actual_audio_sec, words = await self._synthesize_single_pass(
                clean_text, output_audio_path, voice_name, effective_rate, "+1Hz"
            )

        if actual_audio_sec < 5.0:
            raise RuntimeError(f"Audio duration unexpectedly short ({actual_audio_sec:.2f}s)")

        if not words:
            logger.warning("No WordBoundary events received; using proportional fallback captions")
            words = _estimate_word_timings(clean_text, actual_audio_sec)

        # Add +0.30s tail pad so the final sentence finishes cleanly with tight Shorts loop energy
        total_duration = actual_audio_sec + 0.30
        logger.info(
            "Synthesized TTS: voice=%s, rate=%s, segs=%d, twist=%.2fs, payoff=%.2fs, total=%.2fs, %d words -> %s",
            voice_name,
            effective_rate,
            max(1, len(sentences)),
            twist_sec,
            payoff_sec,
            total_duration,
            len(words),
            output_audio_path.name,
        )
        return TTSResult(
            audio_path=output_audio_path,
            duration_sec=total_duration,
            words=words,
            twist_sec=twist_sec,
            payoff_sec=payoff_sec,
        )
