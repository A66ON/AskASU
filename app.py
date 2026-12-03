"""AskASU - Streamlit chat interface.

Run with:
    pip install streamlit
    streamlit run app.py

Reuses chat.ask() from chat.py, so any future change to retrieval or the
system prompt automatically applies here too.
"""

import importlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

import chat
import retrieve

APP_DIR = Path(__file__).parent
LOGO_PATH = APP_DIR / "assets" / "asu_logo.png"

# The question-answering pipeline: its code, and the data it loads into
# memory once and then keeps (retrieve.py caches the vector store, chunks,
# glossary, prerequisite map and semester plans at module level).
PIPELINE_FILES = [
    "chat.py",
    "retrieve.py",
    "data/chunks/chunks.jsonl",
    "data/vector_store/embeddings.npy",
    "data/vector_store/metadata.jsonl",
]
USER_AVATAR = ":material/person:"  # a plain person, not a graduation-cap emoji

st.set_page_config(page_title="AskASU", page_icon=str(LOGO_PATH), layout="wide")

# A deliberately quiet look with a single warm accent - no card/bubble
# backgrounds, no borders around messages, nothing competing for attention
# with the text itself.
#
# The background, text and accent colours come from the active Streamlit
# theme (.streamlit/config.toml defines a light and a dark palette), NOT from
# this CSS: hard-coding a dark palette here left Light mode with Streamlit's
# dark text on our dark background. The softer shades below are therefore
# mixed from whatever the current text colour is, so they work in both modes.
TEXT = "inherit"
MUTED = "color-mix(in srgb, currentColor 58%, transparent)"
BORDER = "color-mix(in srgb, currentColor 12%, transparent)"
FIELD_FILL = "color-mix(in srgb, currentColor 5%, transparent)"

CUSTOM_CSS = f"""
<style>

[data-testid="stMainBlockContainer"] {{
    max-width: 760px;
    padding-top: 2rem;
    padding-bottom: 9rem;
    margin: 0 auto;
}}

/* ---- empty-state hero: centered logo + serif title ---- */
.askasu-hero {{
    min-height: 62vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 1rem;
}}
.askasu-hero img {{
    width: 40px;
    height: 40px;
    border-radius: 50%;
    opacity: 0.95;
}}
.askasu-hero-title {{
    font-family: Georgia, "Iowan Old Style", "Palatino Linotype", serif;
    font-size: 2.1rem;
    font-weight: 400;
    color: {TEXT};
    margin: 0;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}}
.askasu-hero-sub {{
    color: {MUTED};
    font-size: 0.95rem;
    max-width: 30rem;
}}

/* ---- compact header once a conversation has started ---- */
.askasu-topbar {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding-bottom: 1.5rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid {BORDER};
}}
.askasu-topbar img {{
    width: 26px;
    height: 26px;
    border-radius: 50%;
}}
.askasu-topbar-title {{
    font-family: Georgia, "Iowan Old Style", "Palatino Linotype", serif;
    font-size: 1.3rem;
    color: {TEXT};
}}

/* "Clear" as a quiet text link, not a filled button */
div[data-testid="stButton"] button {{
    background: transparent !important;
    border: none !important;
    color: {MUTED} !important;
    font-size: 0.85rem !important;
    padding: 0 !important;
    box-shadow: none !important;
}}
div[data-testid="stButton"] button:hover {{
    color: {TEXT} !important;
}}

/* ---- messages: plain flowing text, no bubble / no border ---- */
[data-testid="stChatMessage"] {{
    background: transparent !important;
    border: none !important;
    padding: 0.3rem 0 1.6rem 0 !important;
    gap: 0.9rem;
    align-items: flex-start;
}}
[data-testid="stChatMessageContent"] p {{
    font-size: 1.04rem;
    line-height: 1.7;
    color: {TEXT};
}}
[data-testid="stChatMessage"] img[alt="assistant avatar"] {{
    width: 28px;
    height: 28px;
    border-radius: 50%;
    opacity: 0.95;
    margin-top: 0.2rem;
}}
[data-testid="stChatMessageAvatarCustom"] {{
    width: 28px;
    height: 28px;
    min-width: 28px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    background: {FIELD_FILL};
    color: {MUTED};
    margin-top: 0.2rem;
}}
[data-testid="stChatMessageAvatarCustom"] span[data-testid="stIconMaterial"] {{
    font-size: 17px;
}}

/* sources: a quiet caption-style disclosure, not a bordered box.
   Streamlit puts the actual border on the inner <details> element (and on
   the summary's first-child wrapper), not on the stExpander div itself, so
   that's what needs overriding - the outer div rule alone loses to
   Streamlit's own higher-specificity rule on <details>. */
[data-testid="stExpander"] {{
    border: none !important;
    background: transparent !important;
}}
[data-testid="stExpander"] details {{
    border: none !important;
    background: transparent !important;
}}
[data-testid="stExpander"] summary {{
    color: {MUTED} !important;
    font-size: 0.85rem !important;
    border: none !important;
}}
[data-testid="stExpander"] summary:hover {{
    color: {TEXT} !important;
}}
[data-testid="stExpanderDetails"] {{
    padding-left: 0 !important;
    border: none !important;
}}

/* ---- chat input: quiet pill, no red focus ring ---- */
[data-testid="stChatInput"] {{
    max-width: 760px;
    margin: 0 auto;
}}
[data-testid="stChatInput"] > div {{
    background: {FIELD_FILL} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 26px !important;
    box-shadow: none !important;
}}
[data-testid="stChatInput"] textarea {{
    font-size: 1rem;
    color: {TEXT};
}}
[data-testid="stChatInput"] textarea::placeholder {{
    color: {MUTED};
}}
[data-testid="stChatInputSubmitButton"] {{
    background: transparent !important;
    color: {MUTED} !important;
}}

.askasu-divider {{
    border: none;
    border-top: 1px solid {BORDER};
    margin-bottom: 1.5rem;
}}
</style>
"""


def _pipeline_signature():
    """(path, modified time, size) for each pipeline file - cheap: reads file
    metadata, not contents."""
    signature = []
    for rel in PIPELINE_FILES:
        try:
            info = (APP_DIR / rel).stat()
            signature.append((rel, info.st_mtime_ns, info.st_size))
        except FileNotFoundError:
            signature.append((rel, None, None))
    return tuple(signature)


@st.cache_resource(max_entries=1)
def get_pipeline(signature):
    """The chat module to answer with, reloaded whenever the pipeline files
    change.

    Streamlit reruns app.py on every interaction, but modules it imports stay
    loaded for the life of the server process - and retrieve.py keeps the
    knowledge base it loaded in memory. After several pushes on 2026-12-03,
    the live app kept answering from an older version (it knew the Law
    programmes but not Interior Design, Business Administration or Human
    Resources) until it was rebooted by hand. Keying this cache on the files'
    signature means a changed file gets a fresh retrieve + chat (which also
    clears retrieve.py's in-memory caches) on the next question. retrieve is
    reloaded first because chat imports names from it. This can't help if
    the hosting service never pulls the new files at all - then a reboot is
    still needed."""
    print("[AskASU] pipeline files changed or first load - (re)loading retrieve.py and chat.py", flush=True)
    importlib.reload(retrieve)
    importlib.reload(chat)
    return chat


@st.cache_resource
def get_client():
    # On Streamlit Community Cloud, the key comes from the app's "Secrets"
    # setting (st.secrets). Locally, it comes from the .env file (os.environ,
    # via python-dotenv) - this works in both places without changes.
    load_dotenv()
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        # no secrets.toml configured (e.g. running locally) - that's fine,
        # fall through to the .env file instead
        api_key = None
    if not api_key:
        api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def render_sources(sources):
    if sources:
        with st.expander("Sources"):
            for source, page in sources:
                st.caption(f"{source} (page {page})")


def render_message(role, content, sources=None):
    avatar = str(LOGO_PATH) if role == "assistant" else USER_AVATAR
    with st.chat_message(role, avatar=avatar):
        st.write(content)
        if role == "assistant":
            render_sources(sources)


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    client = get_client()
    if client is None:
        st.error(
            "GROQ_API_KEY not found. Create a .env file in this folder containing:\n\n"
            "GROQ_API_KEY=your_key_here"
        )
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_topic" not in st.session_state:
        st.session_state.current_topic = ""

    # st.chat_input always docks itself to the bottom of the page regardless
    # of where it's called from, so reading it up here (before deciding which
    # layout to draw) doesn't move it - and lets a first-ever question skip
    # straight to the message layout instead of flashing the empty hero and
    # then needing a rerun to get an answer onto the screen.
    question = st.chat_input("Ask a question about ASU Bahrain...")
    show_hero = not st.session_state.messages and not question

    if show_hero:
        # empty state: a single centered hero, like a blank-page "new chat" screen
        st.markdown(
            f"""
            <div class="askasu-hero">
                <img src="data:image/png;base64,{_logo_b64()}" />
                <p class="askasu-hero-title">AskASU</p>
                <p class="askasu-hero-sub">Ask about ASU degree programs, courses, and the Student Handbook.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        col_logo, col_title, col_clear = st.columns([1, 10, 1.3], vertical_alignment="center")
        with col_logo:
            st.image(str(LOGO_PATH), width=26)
        with col_title:
            st.markdown('<p class="askasu-topbar-title">AskASU</p>', unsafe_allow_html=True)
        with col_clear:
            if st.button("Clear", use_container_width=True):
                st.session_state.messages = []
                st.session_state.current_topic = ""
                st.rerun()
        st.markdown('<hr class="askasu-divider">', unsafe_allow_html=True)

        for msg in st.session_state.messages:
            render_message(msg["role"], msg["content"], msg.get("sources"))

    # the user's turn is rendered immediately (before the slow Groq call), so
    # it stays on screen as its own line instead of disappearing while the
    # answer is being looked up; the spinner then runs right where the
    # answer will appear.
    if question:
        history = list(st.session_state.messages)  # prior turns, before this new question
        st.session_state.messages.append({"role": "user", "content": question})
        render_message("user", question)

        with st.chat_message("assistant", avatar=str(LOGO_PATH)):
            with st.spinner("Looking that up..."):
                pipeline = get_pipeline(_pipeline_signature())
                answer, sources, topic, _debug = pipeline.ask(
                    question,
                    client,
                    history=history,
                    current_topic=st.session_state.current_topic,
                )
            st.write(answer)
            render_sources(sources)

        st.session_state.current_topic = topic
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


@st.cache_data
def _logo_b64():
    import base64

    return base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")


if __name__ == "__main__":
    main()
