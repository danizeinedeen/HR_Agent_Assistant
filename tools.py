"""
The three tools the agent can call.
make_tools() is a factory so the employee id comes from the login session,
NOT from the LLM. The LLM can never book on behalf of someone else.
"""
from langchain_core.tools import tool
from sentence_transformers import SentenceTransformer

# Must be the SAME model used in ingest.py
_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def make_tools(db, employee_id: str, sources_log: list, retrieved_log: list):
    """db = Supabase client, sources_log = list that collects cited sources,
    retrieved_log = list that collects the retrieved policy text (used by the checker)."""

    @tool
    def search_policies(query: str) -> str:
        """Search the company HR policy documents. Use this for ANY question
        about HR policies, leave, benefits, conduct, or regulations."""
        vector = _embedder.encode(query, normalize_embeddings=True).tolist()
        rows = db.rpc(
            "match_policy_chunks", {"query_embedding": vector, "match_count": 5}
        ).execute().data

        if not rows:
            return "No relevant policy text found."

        parts = []
        for r in rows:
            ref = f'{r["document"]}, section "{r["section"]}", p. {r["page"]}'
            parts.append(f"[{ref}]\n{r['content']}")
            retrieved_log.append(r["content"])
            src = {"document": r["document"], "section": r["section"], "page": r["page"]}
            if src not in sources_log:
                sources_log.append(src)
        return "\n\n---\n\n".join(parts)

    @tool
    def check_availability(date: str) -> str:
        """List free HR meeting slots for a date. date must be YYYY-MM-DD."""
        rows = (
            db.table("slots")
            .select("id, start_time")
            .eq("slot_date", date)
            .eq("is_booked", False)
            .order("start_time")
            .execute()
            .data
        )
        if not rows:
            return f"No free slots on {date}."
        return "Free slots:\n" + "\n".join(
            f'slot_id={r["id"]}  time={r["start_time"][:5]}' for r in rows
        )

    @tool
    def book_meeting(slot_id: int, reason: str) -> str:
        """Book an HR meeting for the current employee. Use a slot_id returned
        by check_availability. Only call after the employee confirmed the
        date and time."""
        ok = db.rpc(
            "book_slot",
            {"p_slot_id": slot_id, "p_employee_id": employee_id, "p_reason": reason},
        ).execute().data
        if ok:
            return "Booked successfully."
        return "That slot was just taken. Please check availability again."

    return [search_policies, check_availability, book_meeting]
