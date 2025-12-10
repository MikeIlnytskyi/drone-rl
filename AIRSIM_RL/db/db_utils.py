# db/db_utils.py
import sqlite3
from datetime import datetime

DB_PATH = "autonav.db"

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_schema():
    conn = get_connection()
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS drone_model (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        description TEXT,
        max_velocity REAL,
        max_altitude REAL
    );

    CREATE TABLE IF NOT EXISTS rl_training_run (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        start_time TEXT,
        end_time TEXT,
        drone_model_id INTEGER,
        env_type TEXT,
        algo TEXT,
        total_timesteps INTEGER,
        best_reward REAL,
        avg_reward_last_n REAL,
        checkpoint_path TEXT,
        notes TEXT,
        FOREIGN KEY(drone_model_id) REFERENCES drone_model(id)
    );

    CREATE TABLE IF NOT EXISTS flight_session (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        start_time TEXT,
        end_time TEXT,
        drone_model_id INTEGER,
        rl_model_id INTEGER,
        mode TEXT,
        environment TEXT,
        target_description TEXT,
        success INTEGER,
        collisions INTEGER,
        notes TEXT,
        FOREIGN KEY(drone_model_id) REFERENCES drone_model(id),
        FOREIGN KEY(rl_model_id) REFERENCES rl_training_run(id)
    );
    """)
    conn.commit()
    conn.close()

def log_training_run(drone_model_id, env_type, algo, total_timesteps,
                     best_reward, avg_reward_last_n, checkpoint_path, notes=""):
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.utcnow().isoformat()
    cur.execute("""
        INSERT INTO rl_training_run
        (start_time, end_time, drone_model_id, env_type, algo,
         total_timesteps, best_reward, avg_reward_last_n, checkpoint_path, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (now, now, drone_model_id, env_type, algo,
          total_timesteps, best_reward, avg_reward_last_n, checkpoint_path, notes))
    conn.commit()
    conn.close()
