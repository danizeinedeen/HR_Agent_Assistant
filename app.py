"""
Employee chat app (Streamlit).
Local test:  streamlit run app.py
On Hugging Face it is started by the Dockerfile.
"""
import os

import streamlit as st

# On Streamlit Community Cloud, the keys you paste in "Secrets" are read here and
# copied into environment variables (agent.py reads them from there).
# On your PC this does nothing: it just uses your .env file.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

from agent import HRAgent, login  # noqa: E402

st.set_page_config(page_title="HR Assistant", page_icon="💼")

if "user" not in st.session_state:
    st.session_state.user = None


def start_chat(user):
    """Start a fresh conversation (creates a new row in the conversations table)."""
    st.session_state.user = user
    st.session_state.bot = HRAgent(user["id"], user["name"])
    st.session_state.history = []


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.write(f'• {s["document"]} - {s["section"]} (p. {s["page"]})')


def show_demo_box():
    """Shows a demo login under the form (only if DEMO_EMAIL and DEMO_PASSWORD are set)."""
    demo_email = os.environ.get("DEMO_EMAIL")
    demo_password = os.environ.get("DEMO_PASSWORD")
    if demo_email and demo_password:
        with st.container(border=True):
            st.markdown("**🔑 Demo account (for testing)**")
            st.caption("Copy these into the form above to log in:")
            st.code(demo_email, language=None)
            st.code(demo_password, language=None)


# ---------- Login screen ----------
if st.session_state.user is None:
    st.title("💼 HR Assistant")
    st.caption("Log in with your work account.")
    with st.form("login_form"):
        email = st.text_input("Work email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")
    if submitted:
        with st.spinner("Signing in..."):
            user = login(email.strip(), password)
        if user:
            start_chat(user)
            st.rerun()
        else:
            st.error("Wrong email or password.")
    show_demo_box()
    st.stop()

# ---------- Chat screen ----------
user = st.session_state.user
bot = st.session_state.bot

with st.sidebar:
    st.write(f"Signed in as **{user['name']}**")
    if st.button("New chat"):
        start_chat(user)
        st.rerun()
    if st.button("Log out"):
        st.session_state.clear()
        st.rerun()
    st.caption("Conversations with this assistant are logged.")

st.title("💼 HR Assistant")

if not st.session_state.history:
    with st.chat_message("assistant"):
        first_name = user["name"].split()[0]
        st.write(f"Hi {first_name}! Ask me about company HR policies, or I can book a meeting with HR for you.")

for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources"))

question = st.chat_input("Ask a question...")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = bot.ask(question)
                sources = list(bot.sources)
            except Exception as e:
                print("Agent error:", repr(e))   # visible in the Space logs
                answer = "Sorry, something went wrong. Please try again in a moment."
                sources = []
        st.markdown(answer)
        show_sources(sources)

    st.session_state.history.append({"role": "user", "content": question})
    st.session_state.history.append({"role": "assistant", "content": answer, "sources": sources})
