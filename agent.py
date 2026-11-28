"""
LangGraph HR agent + login + logging.

Env vars (Space secrets on Hugging Face, .env on your PC):
  SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_SERVICE_KEY
  LLM_MODEL        e.g. "google_genai:gemini-3.5-flash"
  GOOGLE_API_KEY   the key from Google AI Studio

pip install langgraph langchain langchain-google-genai supabase sentence-transformers python-dotenv
"""
import os
from datetime import date

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from supabase import create_client

from tools import make_tools

load_dotenv(override=True)
URL = os.environ["SUPABASE_URL"]
# Used only to check passwords
auth_client = create_client(URL, os.environ["SUPABASE_ANON_KEY"])
# Used by the app's backend for data (stays in Space secrets, never shown to users)
db = create_client(URL, os.environ["SUPABASE_SERVICE_KEY"])


# ---------- Login ----------
def login(email: str, password: str):
    """Returns {'id', 'name'} if the login is valid, otherwise None."""
    try:
        res = auth_client.auth.sign_in_with_password({"email": email, "password": password})
    except Exception:
        return None
    emp = db.table("employees").select("id, full_name").eq("id", res.user.id).execute().data
    if not emp:
        return None
    return {"id": emp[0]["id"], "name": emp[0]["full_name"]}


# ---------- Agent ----------
SYSTEM_PROMPT = """You are the HR Assistant of the company. You are talking with {name}.
Today's date is {today}.

Rules:
- For any question about HR policies or regulations, call search_policies first and
  answer ONLY from what it returns.
- Cite your sources like (Leave Policy, "Annual Leave", p. 4).
- If the policies do not contain the answer, say: "I couldn't find this in the policies."
  Do not guess.
- To book an HR meeting: ask for the date, call check_availability, let {name} pick a
  time, ask for a short reason, confirm the date and time, and only then call book_meeting.
- Keep answers short and clear."""


def _text(content):
    """LLM replies can be a string or a list of blocks."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


class HRAgent:
    """One instance per logged-in employee chat session."""

    def __init__(self, employee_id: str, employee_name: str):
        self.sources = []
        tools = make_tools(db, employee_id, self.sources)
        llm = init_chat_model(os.environ.get("LLM_MODEL", "google_genai:gemini-3.5-flash"))

        self.graph = create_react_agent(
            llm,
            tools,
            prompt=SYSTEM_PROMPT.format(name=employee_name, today=date.today().isoformat()),
            checkpointer=MemorySaver(),   # remembers the conversation inside this session
        )
        # one row per chat session, linked to the employee
        self.conversation_id = (
            db.table("conversations").insert({"employee_id": employee_id}).execute().data[0]["id"]
        )

    def _log(self, role, content, sources=None):
        db.table("messages").insert(
            {
                "conversation_id": self.conversation_id,
                "role": role,
                "content": content,
                "sources": sources,
            }
        ).execute()

    def ask(self, question: str) -> str:
        self.sources.clear()
        self._log("user", question)

        result = self.graph.invoke(
            {"messages": [("user", question)]},
            config={"configurable": {"thread_id": self.conversation_id}},
        )
        answer = _text(result["messages"][-1].content)

        self._log("assistant", answer, list(self.sources) or None)
        return answer


# Quick test in the terminal:  python agent.py
if __name__ == "__main__":
    user = login(input("Email: "), input("Password: "))
    if not user:
        raise SystemExit("Login failed")
    bot = HRAgent(user["id"], user["name"])
    while True:
        q = input("\nYou: ")
        if q.lower() in {"quit", "exit"}:
            break
        print("\nAssistant:", bot.ask(q))
