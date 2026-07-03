"""
FeedbackEngine — manages visual + audio feedback delivery.

Key logic:
  - Debounce: only trigger feedback if same correction persists for N frames
  - Cooldown: don't repeat the same audio message within X seconds
  - Priority: only speak the highest-priority correction to avoid noise
  - Audio runs in a background thread (non-blocking)
"""

import time
import threading
from collections import defaultdict, deque
from utils.logger import log


class FeedbackEngine:
    DEBOUNCE_FRAMES = 12    # correction must persist this many frames to trigger
    AUDIO_COOLDOWN  = 4.0   # seconds between repeating the same audio message
    MAX_DISPLAY     = 3     # max corrections shown on screen at once

    def __init__(self, audio_enabled: bool = True):
        self.audio_enabled = audio_enabled
        self.tts_engine = None

        if audio_enabled:
            self._init_tts()

        # Debounce tracking: correction text → deque of recent frames where it appeared
        self.correction_frames: dict = defaultdict(lambda: deque(maxlen=self.DEBOUNCE_FRAMES))

        # Cooldown tracking: correction text → last time it was spoken
        self.last_spoken: dict = {}

        # Currently active (debounced) corrections for display
        self.active_corrections: list = []

    def _init_tts(self):
        try:
            import pyttsx3
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty("rate", 160)   # words per minute
            self.tts_engine.setProperty("volume", 0.9)
            log.info("TTS engine initialized.")
        except Exception as e:
            log.warning(f"TTS unavailable: {e}. Audio feedback disabled.")
            self.audio_enabled = False

    def update(self, corrections: list[str], rep_state):
        """
        Call every frame with the current list of corrections.
        Updates internal state and fires audio if needed.
        """
        now = time.time()
        current_set = set(corrections)

        # Update debounce counters
        for c in list(self.correction_frames.keys()):
            self.correction_frames[c].append(1 if c in current_set else 0)

        for c in current_set:
            if c not in self.correction_frames:
                self.correction_frames[c].append(1)

        # Determine active corrections (debounced: appeared in most recent N frames)
        self.active_corrections = [
            c for c, frames in self.correction_frames.items()
            if len(frames) == self.DEBOUNCE_FRAMES and sum(frames) >= self.DEBOUNCE_FRAMES * 0.7
        ][:self.MAX_DISPLAY]

        # Rep completion audio
        if rep_state.just_completed and self.audio_enabled:
            self._speak_async(f"Rep {rep_state.total_reps}")

        # Speak highest-priority correction (first one)
        if self.active_corrections and self.audio_enabled:
            top = self.active_corrections[0]
            last = self.last_spoken.get(top, 0)
            if now - last > self.AUDIO_COOLDOWN:
                self._speak_async(top)
                self.last_spoken[top] = now

    def _speak_async(self, text: str):
        """Run TTS in a daemon thread so it doesn't block the video loop."""
        if not self.tts_engine:
            return
        def _speak():
            try:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except Exception as e:
                log.warning(f"TTS error: {e}")
        t = threading.Thread(target=_speak, daemon=True)
        t.start()
