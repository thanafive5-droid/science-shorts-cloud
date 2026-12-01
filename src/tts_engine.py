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
    "en-US-AvaMultilingualNeural",
    "en-US-AndrewMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
)


class TTSEngine:
    """Synthesizes English voiceovers and extracts word boundaries + exact duration."""

    def __init__(self, voice: str = "en-US-AvaMultilingualNeural", rate: str = "+11%") -> None:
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
        pitch_str: str = "+0Hz",
    ) -> tuple[float, list[WordTiming]]:
        """Synthesize the full cohesive script in one Edge Neural pass for continuous natural intonation."""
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

    @staticmethod
    def _derive_narrative_cues(
        sentences: list[str], words: list[WordTiming], total_audio_sec: float
    ) -> tuple[float, float]:
        """Locate twist and payoff timestamps cleanly from single-pass word boundaries."""
        if not sentences or total_audio_sec <= 0:
            return 0.0, 0.0
        twist_idx = max(1, int(len(sentences) * 0.55)) if len(sentences) >= 4 else -1
        payoff_idx = len(sentences) - 1 if len(sentences) >= 2 else -1

        twist_word_offset = sum(len(s.split()) for s in sentences[:twist_idx]) if twist_idx >= 0 else -1
        payoff_word_offset = sum(len(s.split()) for s in sentences[:payoff_idx]) if payoff_idx >= 0 else -1

        twist_sec = 0.0
        payoff_sec = 0.0
        if words:
            if 0 <= twist_word_offset < len(words):
                twist_sec = round(words[twist_word_offset].start_sec, 3)
            if 0 <= payoff_word_offset < len(words):
                payoff_sec = round(words[payoff_word_offset].start_sec, 3)
        if twist_sec <= 0.0 and len(sentences) >= 4:
            twist_sec = round(total_audio_sec * 0.52, 3)
        if payoff_sec <= 0.0 and len(sentences) >= 2:
            payoff_sec = round(total_audio_sec * 0.82, 3)
        return twist_sec, payoff_sec

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=6))
    async def _synthesize_with_voice(
        self, text: str, output_audio_path: Path, voice_name: str, rate: str | None = None
    ) -> TTSResult:
        """Synthesize full narration in one pass so Edge Multilingual voices carry natural cross-sentence intonation."""
        effective_rate = rate or self.rate
        clean_text = _smooth_narration_for_tts(text) or text
        output_audio_path.parent.mkdir(parents=True, exist_ok=True)
        sentences = _split_into_sentences(clean_text)

        actual_audio_sec, words = await self._synthesize_single_pass(
            clean_text, output_audio_path, voice_name, effective_rate, "+0Hz"
        )

        if actual_audio_sec < 5.0:
            raise RuntimeError(f"Audio duration unexpectedly short ({actual_audio_sec:.2f}s)")

        if not words:
            logger.warning("No WordBoundary events received; using proportional fallback captions")
            words = _estimate_word_timings(clean_text, actual_audio_sec)

        twist_sec, payoff_sec = self._derive_narrative_cues(sentences, words, actual_audio_sec)

        # Add +0.25s tail pad so the final sentence finishes cleanly with tight Shorts loop energy
        total_duration = actual_audio_sec + 0.25
        logger.info(
            "Synthesized TTS: voice=%s, rate=%s, sents=%d, twist=%.2fs, payoff=%.2fs, total=%.2fs, %d words -> %s",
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
