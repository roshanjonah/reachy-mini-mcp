#!/usr/bin/env python3
"""
Text-to-speech queue manager using Supertonic and the Reachy daemon media API.

The Reachy daemon owns the robot audio device, so this module never opens ALSA
directly. It synthesizes a WAV, uploads it to the daemon, and asks the daemon to
play it through its verified HTTP media surface.
"""

import asyncio
import os
import re
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path
from queue import Empty, Queue

import httpx
from dotenv import load_dotenv

# Load environment variables from .env file if available
load_dotenv()


DEFAULT_SUPERTONIC_URL = "http://myai.tail8657db.ts.net:8031/v1/tts"
DEFAULT_SUPERTONIC_VOICE = "M5"
DEFAULT_SUPERTONIC_STEPS = 8
DEFAULT_DAEMON_URL = "http://localhost:8000"
KNOWN_TAGS = {"laugh", "sigh", "breath"}


def clean_for_tts(text: str) -> str:
    """Prepare a model-generated reply for Supertonic synthesis."""
    if not text:
        return ""

    # 1. Strip italic asterisk spans - these are Telegram-only action cues.
    text = re.sub(r"\*[^*]+\*", "", text)

    # 2. Preserve known expression tags; strip unknown <...> spans so Supertonic
    #    doesn't read them as literal words.
    def _filter_tag(m: re.Match[str]) -> str:
        tag = m.group(1).strip().lower()
        return m.group(0) if tag in KNOWN_TAGS else ""

    text = re.sub(r"<([^<>]+)>", _filter_tag, text)

    # 3. Collapse whitespace.
    text = re.sub(r"\s+", " ", text).strip()
    return text


class TTSQueue:
    """Manages text-to-speech conversion and daemon-backed playback."""

    def __init__(
        self,
        supertonic_url: str | None = None,
        voice: str | None = None,
        steps: int | None = None,
        daemon_url: str | None = None,
        request_timeout: float = 30.0,
    ):
        self.supertonic_url = (
            os.environ.get("SUPERTONIC_URL")
            or supertonic_url
            or DEFAULT_SUPERTONIC_URL
        )
        self.voice = os.environ.get("SUPERTONIC_VOICE") or voice or DEFAULT_SUPERTONIC_VOICE
        self.steps = self._resolve_steps(steps)
        self.daemon_url = (
            os.environ.get("REACHY_DAEMON_URL")
            or daemon_url
            or DEFAULT_DAEMON_URL
        ).rstrip("/")
        self.request_timeout = request_timeout

        self.audio_queue = Queue()
        self.playback_thread = None
        self.is_playing = False
        self.should_stop = False
        self._cancel_generation = 0
        self._state_lock = threading.Lock()
        self._playback_lock = threading.Lock()
        self._temp_paths: set[Path] = set()

        self._start_playback_thread()

    def _resolve_steps(self, steps: int | None) -> int:
        env_steps = os.environ.get("SUPERTONIC_STEPS")
        if env_steps:
            return int(env_steps)
        if steps is not None:
            return int(steps)
        return DEFAULT_SUPERTONIC_STEPS

    def _start_playback_thread(self):
        """Start the background playback thread."""
        self.playback_thread = threading.Thread(target=self._playback_worker, daemon=True)
        self.playback_thread.start()

    def _playback_worker(self):
        """Background worker that processes queued speech sequentially."""
        while not self.should_stop:
            try:
                queue_item = self.audio_queue.get(timeout=0.5)

                if queue_item is None:  # Poison pill to stop
                    self.audio_queue.task_done()
                    break

                text, generation = queue_item
                try:
                    self.text_to_speech_via_daemon(text, generation)
                finally:
                    self.audio_queue.task_done()

            except Empty:
                continue
            except Exception as e:
                print(f"Warning: error in TTS playback worker: {e}")

    def _next_generation(self) -> int:
        with self._state_lock:
            self._cancel_generation += 1
            return self._cancel_generation

    def _current_generation(self) -> int:
        with self._state_lock:
            return self._cancel_generation

    def _is_cancelled(self, generation: int) -> bool:
        return self.should_stop or generation != self._current_generation()

    def text_to_speech_via_daemon(self, text: str, generation: int):
        """Synthesize speech with Supertonic, then upload and play through Reachy."""
        if self._is_cancelled(generation):
            return

        wav_bytes = self._synthesize(text)
        if not wav_bytes or self._is_cancelled(generation):
            return

        filename = f"walle_{uuid.uuid4().hex}.wav"
        temp_path = Path(tempfile.gettempdir()) / filename

        try:
            temp_path.write_bytes(wav_bytes)
            self._track_temp_path(temp_path)

            duration = self._wav_duration(temp_path)
            if duration is None or self._is_cancelled(generation):
                return

            self._upload_wav(filename, wav_bytes)
            if self._is_cancelled(generation):
                return

        except Exception as e:
            print(f"Warning: TTS item skipped before playback: {e}")
            return
        finally:
            self._delete_temp_path(temp_path)

        try:
            with self._playback_lock:
                if self._is_cancelled(generation):
                    return
                self.is_playing = True
                self._play_uploaded_wav(filename)
                if self._is_cancelled(generation):
                    self._stop_daemon_playback()
                    return

            self._sleep_for_playback(duration + 0.05, generation)
        except Exception as e:
            print(f"Warning: daemon playback skipped: {e}")
        finally:
            self.is_playing = False

    def _synthesize(self, text: str) -> bytes | None:
        try:
            response = httpx.post(
                self.supertonic_url,
                headers={"Content-Type": "application/json"},
                json={
                    "text": text,
                    "voice": self.voice,
                    "lang": "en",
                    "response_format": "wav",
                    "steps": self.steps,
                },
                timeout=self.request_timeout,
            )
            response.raise_for_status()
        except Exception as e:
            print(f"Warning: Supertonic synth failed: {e}")
            return None

        if not response.content:
            print("Warning: Supertonic synth returned an empty response")
            return None

        return response.content

    def _wav_duration(self, temp_path: Path) -> float | None:
        try:
            with wave.open(str(temp_path), "rb") as wav_file:
                frame_rate = wav_file.getframerate()
                if frame_rate <= 0:
                    raise ValueError("invalid WAV frame rate")
                return wav_file.getnframes() / float(frame_rate)
        except Exception as e:
            print(f"Warning: unable to read WAV duration: {e}")
            return None

    def _upload_wav(self, filename: str, wav_bytes: bytes):
        response = httpx.post(
            f"{self.daemon_url}/api/media/sounds/upload",
            files={"file": (filename, wav_bytes, "audio/wav")},
            timeout=10,
        )
        response.raise_for_status()

    def _play_uploaded_wav(self, filename: str):
        response = httpx.post(
            f"{self.daemon_url}/api/media/play_sound",
            json={"file": filename},
            timeout=5,
        )
        response.raise_for_status()

    def _stop_daemon_playback(self):
        try:
            response = httpx.post(f"{self.daemon_url}/api/media/stop_sound", timeout=2)
            response.raise_for_status()
        except Exception as e:
            print(f"Warning: daemon stop_sound failed: {e}")

    def _sleep_for_playback(self, seconds: float, generation: int):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._is_cancelled(generation):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.1, remaining))

    def _track_temp_path(self, temp_path: Path):
        with self._state_lock:
            self._temp_paths.add(temp_path)

    def _delete_temp_path(self, temp_path: Path):
        try:
            temp_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"Warning: error deleting temp WAV {temp_path}: {e}")
        finally:
            with self._state_lock:
                self._temp_paths.discard(temp_path)

    def _drain_queue(self):
        while True:
            try:
                queue_item = self.audio_queue.get_nowait()
                self.audio_queue.task_done()
            except Empty:
                break

    def enqueue_text(self, text: str):
        """
        Clean and enqueue text for TTS playback.

        Args:
            text: Text to vocalize. The full text is used; quoted-only extraction is removed.
        """
        cleaned = clean_for_tts(text)
        if not cleaned:
            return

        generation = self._current_generation()
        self.audio_queue.put((cleaned, generation))
        print(
            f"Queued TTS: \"{cleaned[:50]}...\""
            if len(cleaned) > 50
            else f"Queued TTS: \"{cleaned}\""
        )

    def clear_queue(self):
        """Clear pending speech and stop daemon playback."""
        self._next_generation()
        self._drain_queue()
        with self._playback_lock:
            self._stop_daemon_playback()
        print("TTS queue cleared")

    def cleanup(self):
        """Clean up resources."""
        self.should_stop = True
        self._next_generation()
        self._drain_queue()
        with self._playback_lock:
            self._stop_daemon_playback()
        self.audio_queue.put(None)  # Poison pill

        if self.playback_thread and self.playback_thread.is_alive():
            self.playback_thread.join(timeout=2)

        self._cleanup_temp_files()

    def _cleanup_temp_files(self):
        with self._state_lock:
            tracked_paths = list(self._temp_paths)
            self._temp_paths.clear()

        for temp_path in tracked_paths:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

        for temp_path in Path(tempfile.gettempdir()).glob("walle_*.wav"):
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass


class AsyncTTSQueue:
    """Async wrapper for TTSQueue."""

    def __init__(
        self,
        supertonic_url: str | None = None,
        voice: str | None = None,
        steps: int | None = None,
        daemon_url: str | None = None,
        request_timeout: float = 30.0,
    ):
        self.tts_queue = TTSQueue(
            supertonic_url=supertonic_url,
            voice=voice,
            steps=steps,
            daemon_url=daemon_url,
            request_timeout=request_timeout,
        )

    async def enqueue_text(self, text: str):
        """Enqueue text for TTS (async version)."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.tts_queue.enqueue_text, text)

    async def clear_queue(self):
        """Clear the queue (async version)."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.tts_queue.clear_queue)

    def cleanup(self):
        """Clean up resources."""
        self.tts_queue.cleanup()


async def test_tts():
    """Test the TTS queue."""
    print("Testing TTS Queue...")

    tts = AsyncTTSQueue()
    await tts.enqueue_text(
        "Oh, hello! <laugh> WALL-E is happy to see you. *small welcoming wave*"
    )

    print("Waiting for playback to complete...")
    await asyncio.sleep(10)

    print("Clearing queue...")
    await tts.clear_queue()

    tts.cleanup()
    print("Test complete")


if __name__ == "__main__":
    asyncio.run(test_tts())
