#!/usr/bin/env python3
"""جدولة دائمة محلية للأوامر المؤجلة والتذكيرات والمؤقتات.

تغلق حدّ طبقة التنفيذ الموثق في EXECUTOR_AR.md: الأوامر المؤجلة
والتذكيرات كانت في الذاكرة فقط، فإعادة تشغيل الـPi تضيّعها بصمت.
هنا تُحفظ في SQLite (مكتبة قياسية، بلا إنترنت، بلا خدمة خارجية):

- كل مهمة: intent + slots + وقت استحقاق (UTC epoch) + حالة.
- ``claim_due`` يطالب بالمهام المستحقة ذريًا (pending -> firing)
  فلا تُطلق مهمة مرتين من مسارين.
- مهمة استحقت أثناء إطفاء الجهاز لا تختفي: تبقى pending وتُطالب
  بها عند أول فحص بعد الإقلاع (متأخرة، لا ضائعة).
- لو وقع الجهاز أثناء إطلاق مهمة (firing)، ``recover_firing``
  يعيدها pending عند الإقلاع: إطلاق مرة على الأقل (at-least-once).
  أوامر الأجهزة هنا idempotent (تشغيل/إطفاء لحالة مطلقة) فتكرارها
  آمن؛ التذكير قد يُقال مرتين في أسوأ حالة انهيار، وهو أهون من ضياعه.
- مهمة بلا وقت معروف (تذكير مشتريات بلا موعد) تُحفظ due=NULL:
  لا تُطلق تلقائيًا ولا تضيع، وتظهر في ``pending()``.
"""
from __future__ import annotations

import datetime
import json
import sqlite3
import threading
import time


class PersistentScheduler:
    """مخزن مهام مجدولة في ملف SQLite واحد على الـPi."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS jobs (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       intent TEXT NOT NULL,
                       slots TEXT NOT NULL,
                       due_epoch REAL,
                       status TEXT NOT NULL DEFAULT 'pending',
                       created_epoch REAL NOT NULL,
                       detail TEXT NOT NULL DEFAULT ''
                   )""")
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS jobs_due "
                "ON jobs(status, due_epoch)")

    # -- كتابة ------------------------------------------------------------
    def schedule(self, intent: str, slots: dict,
                 due_at: datetime.datetime | None) -> int:
        """احفظ مهمة وارجع برقمها. due_at واعٍ بالمنطقة الزمنية أو None."""
        due_epoch = due_at.timestamp() if due_at is not None else None
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO jobs (intent, slots, due_epoch, created_epoch)"
                " VALUES (?, ?, ?, ?)",
                (intent, json.dumps(slots, ensure_ascii=False),
                 due_epoch, time.time()))
            return int(cur.lastrowid)

    def cancel(self, job_id: int) -> bool:
        """ألغِ مهمة لم تُطلق بعد. True لو أُلغيت فعلًا."""
        with self._lock, self._db:
            cur = self._db.execute(
                "UPDATE jobs SET status='cancelled'"
                " WHERE id=? AND status='pending'", (job_id,))
            return cur.rowcount == 1

    def complete(self, job_id: int, ok: bool, detail: str = "") -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE jobs SET status=?, detail=? WHERE id=?",
                ("done" if ok else "failed", detail, job_id))

    def release_firing(self, job_id: int) -> bool:
        """أعد مهمة firing واحدة إلى pending (فشل حفظ إعلانها مثلًا)
        لتُعاد محاولتها في الفحص التالي بدل أن تعلق حتى إعادة التشغيل."""
        with self._lock, self._db:
            cur = self._db.execute(
                "UPDATE jobs SET status='pending'"
                " WHERE id=? AND status='firing'", (job_id,))
            return cur.rowcount == 1

    def recover_firing(self) -> int:
        """عند الإقلاع: مهام علقت في firing تعود pending. ارجع بعددها."""
        with self._lock, self._db:
            cur = self._db.execute(
                "UPDATE jobs SET status='pending' WHERE status='firing'")
            return cur.rowcount

    # -- قراءة/مطالبة ------------------------------------------------------
    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict:
        # slots تالفة في القاعدة (JSON غير صالح أو ليست dict) لا يجب
        # أن ترفع هنا: claim_due يكون قد علّم الدفعة كلها firing
        # والتزم، فالرفع يعلّق السليم مع المسموم حتى إعادة التشغيل
        # ثم يتكرر للأبد. نعيد الخطأ مع المهمة ليعزلها المنفّذ وحده.
        try:
            slots = json.loads(row["slots"])
            if not isinstance(slots, dict):
                raise TypeError("slots is not a dict")
            slots_error = None
        except (ValueError, TypeError) as e:
            slots, slots_error = {}, f"corrupt slots: {e}"
        due = row["due_epoch"]
        return {
            "id": row["id"], "intent": row["intent"],
            "slots": slots, "slots_error": slots_error,
            "due_at": (datetime.datetime.fromtimestamp(
                due, datetime.timezone.utc) if due is not None else None),
            "status": row["status"], "detail": row["detail"],
        }

    def pending(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM jobs WHERE status='pending'"
                " ORDER BY due_epoch IS NULL, due_epoch, id").fetchall()
        return [self._row_to_job(r) for r in rows]

    def claim_due(self, now: datetime.datetime) -> list[dict]:
        """طالب ذريًا بكل مهمة مستحقة الآن (pending -> firing)."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                rows = self._db.execute(
                    "SELECT * FROM jobs WHERE status='pending'"
                    " AND due_epoch IS NOT NULL AND due_epoch <= ?"
                    " ORDER BY due_epoch, id",
                    (now.timestamp(),)).fetchall()
                for r in rows:
                    self._db.execute(
                        "UPDATE jobs SET status='firing' WHERE id=?",
                        (r["id"],))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        jobs = [self._row_to_job(r) for r in rows]
        for j in jobs:
            j["status"] = "firing"
        return jobs

    def close(self) -> None:
        with self._lock:
            self._db.close()
