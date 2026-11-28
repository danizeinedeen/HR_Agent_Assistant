"""
LangGraph HR agent + login + logging, with automatic API-key fallback.

Env vars (Streamlit Secrets online, .env on your PC):
  SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_SERVICE_KEY
  LLM_MODEL        e.g. "google_genai:gemini-3.5-flash"
  GOOGLE_API_KEY, GOOGLE_API_KEY_2, GOOGLE_API_KEY_3 ...   (up to _10; extra ones are optional)

If one key hits its limit or fails, the agent switches to the next key and retries.
"""
import os
from datetime import date

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent
from supabase import create_client

from tools import make_tools

load_dotenv()

URL = os.environ["SUPABASE_URL"]
# Used only to check passwords
auth_client = create_client(URL, os.environ["SUPABASE_ANON_KEY"])
# Used by the app's backend for data (stays in secrets, never shown to users)
db = create_client(URL, os.environ["SUPABASE_SERVICE_KEY"])

MODEL = os.environ.get("LLM_MODEL", "google_genai:gemini-3.5-flash")


# ---------- API keys with fallback ----------
def load_api_keys():
    names = ["GOOGLE_API_KEY"] + [f"GOOGLE_API_KEY_{i}" for i in range(2, 11)]
    keys = [os.environ[n].strip() for n in names if os.environ.get(n)]
    if not keys:
        raise RuntimeError("No GOOGLE_API_KEY found. Add it to your .env file or Secrets.")
    return keys


API_KEYS = load_api_keys()
_state = {"key": 0}   # shared by all chats: start with the key that worked last

# Words in an error message that mean "this key has a problem" (limit reached, invalid, overloaded)
_KEY_PROBLEMS = (
    "429", "resource_exhausted", "quota", "rate limit", "rate_limit",
    "401", "403", "unauthenticated", "permission_denied", "api key",
    "503", "unavailable", "overloaded",
)


def is_key_problem(error: Exception) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    return any(word in text for word in _KEY_PROBLEMS)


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
        self.tools = make_tools(db, employee_id, self.sources)
        self.prompt = SYSTEM_PROMPT.format(name=employee_name, today=date.today().isoformat())
        self.graphs = {}      # one agent per API key, built when first needed
        self.history = []     # the conversation so far (kept here so a retry never duplicates it)

        # one row per chat session, linked to the employee
        self.conversation_id = (
            db.table("conversations").insert({"employee_id": employee_id}).execute().data[0]["id"]
        )

    def _graph(self, key_index: int):
        if key_index not in self.graphs:
            # timeout + only 1 retry: a slow or rate-limited key fails fast, so the next key is tried
            llm = init_chat_model(MODEL, api_key=API_KEYS[key_index], timeout=60, max_retries=1)
            self.graphs[key_index] = create_react_agent(llm, self.tools, prompt=self.prompt)
        return self.graphs[key_index]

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
        self._log("user", question)
        messages = self.history + [("user", question)]

        last_error = None
        result = None
        for _ in range(len(API_KEYS)):          # try each key at most once
            key_index = _state["key"]
            self.sources.clear()
            try:
                result = self._graph(key_index).invoke({"messages": messages})
                break
            except Exception as e:
                if not is_key_problem(e):
                    raise                        # a different kind of error: do not hide it
                print(f"API key #{key_index + 1} failed ({type(e).__name__}); trying the next key")
                last_error = e
                _state["key"] = (key_index + 1) % len(API_KEYS)

        if result is None:
            raise last_error                     # every key failed

        self.history = result["messages"]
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
