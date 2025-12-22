# AIRSIM_RL/db_manager.py

import sqlite3
import json
import time
import os

class DroneDBManager:
    def __init__(self, db_path="drone_experiments.db"):
        # Забезпечуємо, що шлях коректний, навіть якщо запускаємо з іншої папки
        base_dir = os.path.dirname(os.path.abspath(__file__))
        full_db_path = os.path.join(base_dir, db_path)

        # Створюємо папку для БД, якщо її немає
        os.makedirs(base_dir, exist_ok=True)

        self.conn = sqlite3.connect(full_db_path, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self._create_tables()
        print(f"[DBManager] Connected to SQLite database: {full_db_path}")

    def _create_tables(self):
        """Створює структуру таблиць відповідно до опису в ПЗ."""

        # 1. Таблиця episodes (загальна інформація про епізод)
        # ВИПРАВЛЕНО: Прибрано коментарі з SQL запиту
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TEXT,
                end_time TEXT,
                duration_sec REAL,
                total_steps INTEGER,
                total_reward REAL,
                success BOOLEAN,
                termination_reason TEXT,
                reward_time REAL,
                reward_progress REAL,
                reward_obstacle REAL,
                reward_head_on REAL,
                reward_sprint REAL,
                reward_backward REAL,
                reward_collision REAL,
                reward_goal REAL
            )
        ''')

        # 2. Таблиця episode_metrics (покрокові дані)
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS episode_metrics (
                metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                step_num INTEGER,
                pos_x REAL,
                pos_y REAL,
                pos_z REAL,
                vx_cmd REAL,
                vy_cmd REAL,
                min_dist_to_obstacle REAL,
                instant_reward REAL,
                FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
            )
        ''')

        # 3. Таблиця agent_params (параметри навчання)
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS agent_params (
                param_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                experiment_name TEXT,
                total_timesteps INTEGER,
                model_type TEXT,
                hyperparameters_json TEXT
            )
        ''')

        # 4. Таблиця crash_events (журнал колізій)
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS crash_events (
                crash_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                step_num INTEGER,
                pos_x REAL,
                pos_y REAL,
                pos_z REAL,
                obstacle_distance_at_crash REAL,
                FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
            )
        ''')
        self.conn.commit()

    # --- Методи для запису даних ---

    def log_agent_params(self, experiment_name, total_timesteps, model_type, params_dict):
        """Записує параметри перед початком навчання."""
        try:
            self.cursor.execute('''
                INSERT INTO agent_params (timestamp, experiment_name, total_timesteps, model_type, hyperparameters_json)
                VALUES (?, ?, ?, ?, ?)
            ''', (time.strftime("%Y-%m-%d %H:%M:%S"), experiment_name, total_timesteps, model_type, json.dumps(params_dict)))
            self.conn.commit()
            print("[DBManager] Agent parameters logged.")
        except sqlite3.Error as e:
            print(f"[DBManager ERROR] Could not log agent params: {e}")

    def log_episode_summary(self, episode_data):
        """Записує підсумки епізоду і повертає його ID."""
        try:
            duration = 0.0
            if 'start_time_ts' in episode_data and 'end_time_ts' in episode_data:
                 duration = episode_data['end_time_ts'] - episode_data['start_time_ts']

            self.cursor.execute('''
                INSERT INTO episodes (
                    start_time, end_time, duration_sec, total_steps, total_reward, success, termination_reason,
                    reward_time, reward_progress, reward_obstacle, reward_head_on, reward_sprint, reward_backward, reward_collision, reward_goal
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                episode_data.get('start_time_str'),
                episode_data.get('end_time_str'),
                duration,
                episode_data['total_steps'],
                episode_data['total_reward'],
                episode_data['success'],
                episode_data['termination_reason'],
                episode_data['rewards']['time_penalty'],
                episode_data['rewards']['progress'],
                episode_data['rewards']['obstacle'],
                episode_data['rewards']['head_on'],
                episode_data['rewards']['sprint'],
                episode_data['rewards']['backward'],
                episode_data['rewards']['collision'],
                episode_data['rewards']['goal']
            ))
            self.conn.commit()
            return self.cursor.lastrowid # Повертаємо ID створеного епізоду
        except sqlite3.Error as e:
            print(f"[DBManager ERROR] Could not log episode summary: {e}")
            return None

    def log_steps_batch(self, steps_data_list):
        """Масовий запис покрокових метрик для швидкодії."""
        if not steps_data_list:
            return
        try:
            self.cursor.executemany('''
                INSERT INTO episode_metrics (
                    episode_id, step_num, pos_x, pos_y, pos_z, vx_cmd, vy_cmd, min_dist_to_obstacle, instant_reward
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', steps_data_list)
            self.conn.commit()
        except sqlite3.Error as e:
            print(f"[DBManager ERROR] Could not log steps batch: {e}")

    def log_crash_event(self, crash_data):
        """Записує подію зіткнення."""
        try:
            self.cursor.execute('''
                INSERT INTO crash_events (episode_id, step_num, pos_x, pos_y, pos_z, obstacle_distance_at_crash)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                crash_data['episode_id'],
                crash_data['step_num'],
                crash_data['pos_x'],
                crash_data['pos_y'],
                crash_data['pos_z'],
                crash_data['min_dist']
            ))
            self.conn.commit()
            print(f"[DBManager] Crash event logged for episode {crash_data['episode_id']}")
        except sqlite3.Error as e:
             print(f"[DBManager ERROR] Could not log crash event: {e}")

    def close(self):
        if self.conn:
            self.conn.close()
            print("[DBManager] Database connection closed.")