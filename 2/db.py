# db.py
import sqlite3
from datetime import datetime

def init_db(path="events.db"):
    conn = sqlite3.connect(path, check_same_thread=False)
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT,
        camera_id TEXT,
        activity TEXT,
        start_ts TEXT,
        end_ts TEXT,
        confidence REAL
    )
    ''')
    conn.commit()
    return conn

def log_event(conn, student_id, camera_id, activity, start_ts=None, end_ts=None, confidence=1.0):
    if start_ts is None:
        start_ts = datetime.utcnow().isoformat()
    if end_ts is None:
        end_ts = start_ts
    c = conn.cursor()
    c.execute('INSERT INTO events(student_id, camera_id, activity, start_ts, end_ts, confidence) VALUES (?,?,?,?,?,?)',
              (student_id, camera_id, activity, start_ts, end_ts, confidence))
    conn.commit()
