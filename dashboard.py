"""
CEO dashboard (Streamlit).  Local test:  streamlit run dashboard.py
A separate app from the employee chat. Only users with role = 'ceo' can log in.
Uses the same Supabase keys + GOOGLE_API_KEY + LLM_MODEL as the employee app.
"""
import os
import re

import pandas as pd
import streamlit as st

# On Streamlit Community Cloud, copy the "Secrets" into environment variables.
# On your PC this does nothing: the .env file is used instead.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

from dotenv import load_dotenv  # noqa: E402
from supabase import create_client  # noqa: E402

import monitor  # noqa: E402

load_dotenv()

st.set_page_config(page_title="HR Assistant - CEO Dashboard", page_icon="📊", layout="wide")


@st.cache_resource
def get_clients():
    url = os.environ["SUPABASE_URL"]
    auth = create_client(url, os.environ["SUPABASE_ANON_KEY"])      # only checks passwords
    db = create_client(url, os.environ["SUPABASE_SERVICE_KEY"])     # reads the data
    return auth, db


auth_client, db = get_clients()


def show_demo_box():
    """Shows a demo login under the form (only if DEMO_EMAIL and DEMO_PASSWORD are set)."""
    demo_email = os.environ.get("DEMO_EMAIL")
    demo_password = os.environ.get("DEMO_PASSWORD")
    if demo_email and demo_password:
        with st.container(border=True):
            st.markdown("**🔑 Demo CEO account (for testing)**")
            st.caption("Copy these into the form above to log in:")
            st.code(demo_email, language=None)
            st.code(demo_password, language=None)


# ---------------- Login (CEO only) ----------------
def ceo_login(email, password):
    try:
        res = auth_client.auth.sign_in_with_password({"email": email, "password": password})
    except Exception:
        return None
    rows = db.table("employees").select("id, full_name, role").eq("id", res.user.id).execute().data
    if rows and rows[0]["role"] == "ceo":
        return rows[0]
    return None


if "ceo" not in st.session_state:
    st.session_state.ceo = None

if st.session_state.ceo is None:
    st.title("📊 CEO Dashboard")
    with st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        ok = st.form_submit_button("Log in")
    if ok:
        user = ceo_login(email.strip(), password)
        if user:
            st.session_state.ceo = user
            st.rerun()
        else:
            st.error("Wrong login, or this account has no access.")
    show_demo_box()
    st.stop()


# ---------------- Helpers ----------------
def fmt(ts):
    return pd.to_datetime(ts, utc=True).strftime("%d %b %Y, %H:%M")


def text_of(content):
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


# Matches replies like "I couldn't find this in the policies" (also curly apostrophe).
# Requires "polic/document/handbook" so "couldn't find any free slots" is NOT counted.
UNANSWERED_RE = re.compile(
    r"(couldn.?t|could not|cannot|can.?t|unable to|didn.?t|did not) find[^.]{0,80}(polic|document|handbook)",
    re.IGNORECASE,
)


def is_unanswered(text):
    return bool(UNANSWERED_RE.search(text or ""))


def days_ago(n):
    return pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=n)


# ---------------- Data loading ----------------
@st.cache_data(ttl=30)
def load_employees():
    return db.table("employees").select("id, full_name, email, role").execute().data


@st.cache_data(ttl=30)
def load_conversations():
    return (
        db.table("conversations")
        .select("id, employee_id, started_at")
        .order("started_at", desc=True)
        .limit(1000)
        .execute()
        .data
    )


@st.cache_data(ttl=30)
def load_previews():
    """First question of each conversation (used as a title). Limited to 1000 rows."""
    rows = (
        db.table("messages")
        .select("conversation_id, content")
        .eq("role", "user")
        .order("created_at")
        .limit(1000)
        .execute()
        .data
    )
    previews = {}
    for r in rows:
        previews.setdefault(r["conversation_id"], r["content"])
    return previews


@st.cache_data(ttl=30)
def load_messages(conversation_id):
    return (
        db.table("messages")
        .select("role, content, sources, created_at")
        .eq("conversation_id", conversation_id)
        .order("created_at")
        .execute()
        .data
    )


@st.cache_data(ttl=30)
def count_rows(table, column=None, value=None):
    q = db.table(table).select("id", count="exact")
    if column:
        q = q.eq(column, value)
    return q.limit(1).execute().count


@st.cache_data(ttl=30)
def load_unanswered():
    """Questions the assistant could not answer (all employees, no names).
    Looks at the most recent 1000 messages."""
    rows = (
        db.table("messages")
        .select("conversation_id, role, content, created_at")
        .order("created_at", desc=True)
        .limit(1000)
        .execute()
        .data
    )
    rows.reverse()                       # oldest first, so each answer follows its question
    last_question = {}
    found = []
    for r in rows:
        if r["role"] == "user":
            last_question[r["conversation_id"]] = r["content"]
        elif is_unanswered(r["content"]) and r["conversation_id"] in last_question:
            found.append({"date": r["created_at"], "question": last_question[r["conversation_id"]]})
    found.reverse()                      # newest first
    return found


def employee_activity(emp_convs):
    """Questions of one employee in the last 30 days (+ whether each was answered)."""
    cutoff = days_ago(30)
    recent = [c for c in emp_convs if pd.to_datetime(c["started_at"], utc=True) >= cutoff]
    ids = [c["id"] for c in recent]

    msgs = []
    for i in range(0, len(ids), 40):     # small batches keep the request short
        msgs += (
            db.table("messages")
            .select("conversation_id, role, content, created_at")
            .in_("conversation_id", ids[i:i + 40])
            .order("created_at")
            .execute()
            .data
        )

    by_conv = {}
    for m in sorted(msgs, key=lambda m: m["created_at"]):
        by_conv.setdefault(m["conversation_id"], []).append(m)

    questions = []
    for ms in by_conv.values():
        for idx, m in enumerate(ms):
            if m["role"] != "user":
                continue
            nxt = ms[idx + 1] if idx + 1 < len(ms) else None
            flag = " [NOT ANSWERED]" if nxt and nxt["role"] == "assistant" and is_unanswered(nxt["content"]) else ""
            questions.append((m["created_at"], m["content"][:300] + flag))
    questions.sort()
    return len(recent), questions[:150]


# ---------------- LLM (one plain call, no agent) ----------------
def api_keys():
    """GOOGLE_API_KEY, GOOGLE_API_KEY_2, GOOGLE_API_KEY_3 ... (extra ones are optional)."""
    names = ["GOOGLE_API_KEY"] + [f"GOOGLE_API_KEY_{i}" for i in range(2, 11)]
    return [os.environ[n].strip() for n in names if os.environ.get(n)]


@st.cache_resource
def get_llm(api_key):
    from langchain.chat_models import init_chat_model

    # timeout + only 1 retry: a slow or rate-limited key fails fast, so the next key is tried
    return init_chat_model(
        os.environ.get("LLM_MODEL", "google_genai:gemini-3.6-flash"),
        api_key=api_key,
        timeout=60,
        max_retries=1,
    )


@st.cache_resource
def key_state():
    return {"i": 0}      # remembers which key worked last


def ask_llm(prompt):
    keys = api_keys()
    state = key_state()
    for _ in range(len(keys)):                  # try each key at most once
        i = state["i"] % len(keys)
        try:
            return text_of(get_llm(keys[i]).invoke(prompt).content)
        except Exception as e:
            print(f"API key #{i + 1} failed ({type(e).__name__}); trying the next key")
            state["i"] = (i + 1) % len(keys)
    st.error("Could not generate this right now. Try again in a moment.")
    return None


CONVERSATION_PROMPT = """You are helping a CEO review one conversation between an employee and the
company's HR assistant. Write a short, neutral summary with three parts:
1. Topics the employee asked about.
2. Whether the assistant could answer from the policies (mention any "couldn't find" answers).
3. Any action taken (for example, an HR meeting booked).
Describe only what is written. Do NOT guess the employee's feelings, intentions,
motives, or personality."""

EMPLOYEE_PROMPT = """You are helping a CEO see how one employee used the company's HR assistant
over the last 30 days. You get their questions (some marked [NOT ANSWERED] when the assistant
could not find the answer in the policies) and any HR meetings they booked.
Write a short, neutral summary with three parts:
1. Main topics they asked about (group similar questions).
2. Questions the assistant could not answer.
3. HR meetings booked.
Describe only what is written. Do NOT guess the employee's feelings, intentions, motives,
personality, or what they are "thinking", and do not suggest any action against the employee.
If there is very little activity, just say so."""

TOPICS_PROMPT = """Below are questions that the company's HR assistant could not answer from the
policy documents. Group them into 3 to 8 themes. For each theme give a short name, the number of
questions, and one example question. This shows which policies may be missing or unclear.
Do not mention any individual people."""


def summarize_conversation(conv_id, msgs):
    transcript = "\n".join(f'{m["role"].upper()}: {m["content"]}' for m in msgs)
    reply = ask_llm(f"{CONVERSATION_PROMPT}\n\nConversation:\n{transcript}")
    if reply:
        st.session_state.setdefault("summaries", {})[conv_id] = reply


def summarize_employee(emp_id, emp_convs):
    n_convs, questions = employee_activity(emp_convs)
    bookings = (
        db.table("slots").select("slot_date, start_time, reason").eq("booked_by", emp_id).execute().data
    )
    if not questions and not bookings:
        st.session_state.setdefault("emp_summaries", {})[emp_id] = "No activity in the last 30 days."
        return
    q_text = "\n".join(f"- ({pd.to_datetime(t, utc=True).strftime('%d %b')}) {q}" for t, q in questions) or "(none)"
    b_text = "\n".join(
        f'- {b["slot_date"]} {b["start_time"][:5]}: {b.get("reason") or ""}' for b in bookings
    ) or "(none)"
    # The employee's name is NOT sent to the model.
    prompt = (
        f"{EMPLOYEE_PROMPT}\n\nConversations in the last 30 days: {n_convs}"
        f"\n\nQuestions:\n{q_text}\n\nHR meetings booked:\n{b_text}"
    )
    reply = ask_llm(prompt)
    if reply:
        st.session_state.setdefault("emp_summaries", {})[emp_id] = reply


# ---------------- Page ----------------
employees = {e["id"]: e for e in load_employees()}
convs = load_conversations()
previews = load_previews()

with st.sidebar:
    st.write(f"Signed in as **{st.session_state.ceo['full_name']}**")
    if st.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()
    if st.button("Log out"):
        st.session_state.clear()
        st.rerun()
    st.caption("Times are shown in UTC.")

st.title("📊 HR Assistant Dashboard")
tab_overview, tab_health, tab_unanswered, tab_convs = st.tabs(
    ["Overview", "Agent health", "Unanswered questions", "Conversations"]
)

# ----- Overview -----
with tab_overview:
    staff = [e for e in employees.values() if e["role"] == "employee"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employees", len(staff), border=True)
    c2.metric("Conversations", count_rows("conversations"), border=True)
    c3.metric("Messages", count_rows("messages"), border=True)
    c4.metric("HR meetings booked", count_rows("slots", "is_booked", True), border=True)

    if convs:
        df = pd.DataFrame(convs)
        df["started_at"] = pd.to_datetime(df["started_at"], utc=True)

        st.subheader("Conversations per day")
        st.bar_chart(df.groupby(df["started_at"].dt.date).size())

        st.subheader("Employees")
        table = df.groupby("employee_id").agg(
            Conversations=("id", "count"), last=("started_at", "max")
        ).reset_index()
        table["Employee"] = table["employee_id"].map(
            lambda i: employees.get(i, {}).get("full_name", "Unknown")
        )
        table["Last active"] = table["last"].dt.strftime("%d %b %Y, %H:%M")
        st.dataframe(
            table[["Employee", "Conversations", "Last active"]].sort_values("Conversations", ascending=False),
            hide_index=True,
        )
    else:
        st.info("No conversations yet.")

# ----- Agent health -----
with tab_health:
    status = monitor.current_status(db)
    used = monitor.incidents_since_reset(db)
    remaining = max(monitor.THRESHOLD - used, 0)
    ceo_name = st.session_state.ceo["full_name"]

    st.subheader("HR Agent - Health Monitor")
    if status["suspended"]:
        how = "automatic" if status["source"] == "auto" else "manual"
        st.error(f"🔴 Suspended ({how})")
    else:
        st.success("🟢 Active")

    st.metric("Unsupported answers", f"{used} / {monitor.THRESHOLD}", border=True)
    st.progress(min(used / monitor.THRESHOLD, 1.0))
    st.caption(
        f"{used} detected incidents out of {monitor.THRESHOLD} allowed. "
        f"Remaining incidents before suspension: {remaining}"
    )

    # --- Suspend now / Resume (undo) ---
    if not status["suspended"]:
        if not st.session_state.get("confirm_suspend"):
            if st.button("⏸ Suspend now", type="primary"):
                st.session_state["confirm_suspend"] = True
                st.rerun()
        else:
            st.warning("Suspend the agent? Employees cannot use it until you resume it.")
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button("Yes, suspend"):
                monitor.log_event(db, "suspended", "manual", ceo_name)
                st.session_state["confirm_suspend"] = False
                st.rerun()
            if b2.button("Cancel"):
                st.session_state["confirm_suspend"] = False
                st.rerun()
    else:
        if st.button("▶ Resume (undo)", type="primary"):
            reset = status["source"] == "auto"     # after an automatic suspension the counter restarts at 0
            monitor.log_event(
                db, "resumed", "manual", ceo_name, reset_counter=reset,
                note="counter reset to 0" if reset else None,
            )
            st.rerun()
        if status["source"] == "auto":
            st.caption("Resuming after an automatic suspension resets the counter to 0.")

    # --- Incident history ---
    st.subheader("Incident history")
    incidents = monitor.list_incidents(db)
    reset_time = monitor.last_reset_time(db)
    if not incidents:
        st.info("No incidents so far.")
    for inc in incidents:
        when = pd.to_datetime(inc["created_at"], utc=True)
        counted = reset_time is None or when > pd.to_datetime(reset_time, utc=True)
        title = f"{when.strftime('%d %b %H:%M')} - {inc['reason'] or 'Unsupported answer'}  |  {inc['severity'].capitalize()}"
        if not counted:
            title += "  (before last reset)"
        with st.expander(title):
            st.markdown(f"**Question:** {inc['question']}")
            st.markdown(f"**Blocked answer:** {inc['answer']}")

    # --- Event log ---
    st.subheader("Event log")
    events = monitor.list_events(db)
    if events:
        log = pd.DataFrame(events)
        log["Time"] = pd.to_datetime(log["created_at"], utc=True).dt.strftime("%d %b %Y, %H:%M")
        st.dataframe(
            log[["Time", "event", "source", "actor", "note"]].rename(
                columns={"event": "Event", "source": "Source", "actor": "By", "note": "Note"}
            ),
            hide_index=True,
        )
    else:
        st.caption("No suspend or resume events yet.")

# ----- Unanswered questions (all employees, no names) -----
with tab_unanswered:
    st.caption(
        "Questions where the assistant said it couldn't find the answer in the policies. "
        "Covers the most recent 1000 messages. No employee names are shown here."
    )
    items = load_unanswered()
    if not items:
        st.success("No unanswered questions found.")
    else:
        udf = pd.DataFrame(items)
        udf["when"] = pd.to_datetime(udf["date"], utc=True)
        m1, m2 = st.columns(2)
        m1.metric("Unanswered (recent messages)", len(udf), border=True)
        m2.metric("In the last 30 days", int((udf["when"] >= days_ago(30)).sum()), border=True)

        if st.button("🧩 Group into topics"):
            with st.spinner("Grouping..."):
                qs = "\n".join(f"- {q[:300]}" for q in udf["question"].head(150))
                reply = ask_llm(f"{TOPICS_PROMPT}\n\nQuestions:\n{qs}")
            if reply:
                st.session_state["topics"] = reply
        if st.session_state.get("topics"):
            st.info(st.session_state["topics"])

        shown = pd.DataFrame(
            {"Date": udf["when"].dt.strftime("%d %b %Y, %H:%M"), "Question": udf["question"]}
        )
        st.dataframe(shown, hide_index=True)

# ----- Conversations -----
with tab_convs:
    if not convs:
        st.info("No conversations yet.")
    else:
        left, right = st.columns([1, 2], gap="large")

        with left:
            emp_ids = sorted(
                {c["employee_id"] for c in convs},
                key=lambda i: employees.get(i, {}).get("full_name", ""),
            )
            emp_id = st.selectbox(
                "Employee", emp_ids, format_func=lambda i: employees.get(i, {}).get("full_name", "Unknown")
            )
            emp_convs = [c for c in convs if c["employee_id"] == emp_id]

            if st.button("📝 Summarize this employee (last 30 days)"):
                with st.spinner("Summarizing..."):
                    summarize_employee(emp_id, emp_convs)

            st.caption(f"{len(emp_convs)} conversation(s)")

            def label(cid):
                c = next(x for x in emp_convs if x["id"] == cid)
                p = previews.get(cid, "(no messages)")
                p = p if len(p) <= 45 else p[:45] + "..."
                return f"{fmt(c['started_at'])}  -  {p}"

            conv_id = st.radio("Conversations", [c["id"] for c in emp_convs], format_func=label,
                               label_visibility="collapsed")

        with right:
            emp = employees.get(emp_id, {})
            conv = next(c for c in emp_convs if c["id"] == conv_id)
            st.subheader(emp.get("full_name", "Unknown"))
            st.caption(f"{emp.get('email', '')}  |  Started {fmt(conv['started_at'])}")

            emp_summary = st.session_state.get("emp_summaries", {}).get(emp_id)
            if emp_summary:
                with st.expander("Employee summary (last 30 days)", expanded=True):
                    st.markdown(emp_summary)

            msgs = load_messages(conv_id)

            if st.button("📝 Summarize this conversation"):
                with st.spinner("Summarizing..."):
                    summarize_conversation(conv_id, msgs)
            conv_summary = st.session_state.get("summaries", {}).get(conv_id)
            if conv_summary:
                st.info(conv_summary)

            st.divider()
            for m in msgs:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
                    st.caption(fmt(m["created_at"]))
                    if m["role"] == "assistant" and m.get("sources"):
                        with st.expander("Sources used"):
                            for s in m["sources"]:
                                st.write(f'• {s["document"]} - {s["section"]} (p. {s["page"]})')
