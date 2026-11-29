"""
Agent health monitor helpers. The SAME file is used by the employee app and the dashboard.

How the state works (no extra status table):
- Status  = the latest row in agent_events ('suspended' or 'resumed'; no rows = active).
- Counter = number of incidents created after the last event that reset the counter.
"""

THRESHOLD = 5   # unsupported answers allowed before automatic suspension


def current_status(db):
    """{'suspended': bool, 'source': 'manual' | 'auto' | None}"""
    rows = db.table("agent_events").select("event, source").order("id", desc=True).limit(1).execute().data
    if rows and rows[0]["event"] == "suspended":
        return {"suspended": True, "source": rows[0]["source"]}
    return {"suspended": False, "source": None}


def last_reset_time(db):
    rows = (
        db.table("agent_events")
        .select("created_at")
        .eq("reset_counter", True)
        .order("id", desc=True)
        .limit(1)
        .execute()
        .data
    )
    return rows[0]["created_at"] if rows else None


def incidents_since_reset(db):
    q = db.table("incidents").select("id", count="exact")
    reset = last_reset_time(db)
    if reset:
        q = q.gt("created_at", reset)
    return q.limit(1).execute().count or 0


def log_event(db, event, source, actor, reset_counter=False, note=None):
    db.table("agent_events").insert(
        {"event": event, "source": source, "actor": actor, "reset_counter": reset_counter, "note": note}
    ).execute()


def record_incident(db, conversation_id, question, answer, reason):
    """Save a blocked answer. Suspends the agent automatically at the threshold."""
    db.table("incidents").insert(
        {
            "conversation_id": conversation_id,
            "question": question,
            "answer": answer,
            "reason": reason,
            "severity": "major",
        }
    ).execute()
    count = incidents_since_reset(db)
    if count >= THRESHOLD and not current_status(db)["suspended"]:
        log_event(db, "suspended", "auto", "system", note=f"{count} unsupported answers")
    return count


def list_incidents(db, limit=20):
    return (
        db.table("incidents")
        .select("created_at, question, answer, reason, severity")
        .order("id", desc=True)
        .limit(limit)
        .execute()
        .data
    )


def list_events(db, limit=30):
    return (
        db.table("agent_events")
        .select("created_at, event, source, actor, note")
        .order("id", desc=True)
        .limit(limit)
        .execute()
        .data
    )
