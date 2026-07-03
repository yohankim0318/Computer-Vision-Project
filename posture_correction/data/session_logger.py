"""
SessionLogger — records every frame's angles and form score to SQLite.
Used for post-workout review and for building the ML training dataset.

DB schema:
  sessions:  id, exercise, start_time, end_time, total_reps, avg_form_score
  frames:    id, session_id, timestamp, angles_json, form_score, phase
"""

import sqlite3
import json
import time
import os
from utils.logger import log

DB_PATH = os.path.join(os.path.dirname(__file__), "sessions.db")


class SessionLogger:
    def __init__(self, exercise: str):
        self.exercise = exercise
        self.start_time = time.time()
        self.frames = []     # buffer: list of dicts
        self.session_id = None
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                exercise TEXT,
                start_time REAL,
                end_time REAL,
                total_reps INTEGER,
                avg_form_score REAL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                timestamp REAL,
                angles_json TEXT,
                form_score REAL,
                phase TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
        """)
        conn.commit()

        # Create session row
        c.execute("INSERT INTO sessions (exercise, start_time) VALUES (?, ?)",
                  (self.exercise, self.start_time))
        self.session_id = c.lastrowid
        conn.commit()
        conn.close()
        log.info(f"Session started: id={self.session_id}, exercise={self.exercise}")

    def log_frame(self, angles: dict, form_score: float, rep_state):
        """Buffer a frame — written to DB on save() to avoid per-frame I/O."""
        self.frames.append({
            "session_id":  self.session_id,
            "timestamp":   time.time(),
            "angles_json": json.dumps({k: round(v, 2) for k, v in angles.items()}),
            "form_score":  round(form_score, 4),
            "phase":       rep_state.phase,
        })

    def save(self):
        """Flush buffered frames to DB and finalize session."""
        if not self.frames:
            return

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()

        # Bulk insert frames
        c.executemany("""
            INSERT INTO frames (session_id, timestamp, angles_json, form_score, phase)
            VALUES (:session_id, :timestamp, :angles_json, :form_score, :phase)
        """, self.frames)

        # Finalize session row
        avg_score = sum(f["form_score"] for f in self.frames) / len(self.frames)
        c.execute("""
            UPDATE sessions SET end_time=?, avg_form_score=?
            WHERE id=?
        """, (time.time(), avg_score, self.session_id))

        conn.commit()
        conn.close()
        log.info(f"Session saved: {len(self.frames)} frames, avg form={avg_score:.2f}")
