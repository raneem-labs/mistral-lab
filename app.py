
import os
import re
import json
import streamlit as st
from mistralai import Mistral, UserMessage

# ---------- Mistral helper ----------
def mistral_call(user_message: str, model: str = "mistral-small-latest") -> str:
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("Missing MISTRAL_API_KEY.")
    client = Mistral(api_key=api_key)
    resp = client.chat.complete(
        model=model,
        messages=[UserMessage(content=user_message)],
    )
    return resp.choices[0].message.content

# ---------- Prompts ----------
CLASSIFIER = """
You are a customer support router.
Classify the inquiry into ONE label:
billing, technical, account, refund, shipping, other
Return only the label.
Inquiry: {inquiry}
Label:
""".strip()

def classify(inquiry: str) -> str:
    return mistral_call(CLASSIFIER.format(inquiry=inquiry)).strip().lower()

def draft_reply(inquiry: str, label: str) -> str:
    prompt = f"""
You are a helpful customer support agent.
Customer issue category: {label}

Write a clear, respectful reply:
- Ask 1–2 essential clarifying questions (only if needed)
- Provide immediate steps the customer can try
- End with a warm closing and signature: "Support Team"

Customer message:
{inquiry}
""".strip()
    return mistral_call(prompt)

def summarize_chat(history: str) -> str:
    prompt = f"""
Summarize this customer support conversation in 5 bullet points.
Then output "Next best action:" with one suggested next step.

Conversation:
{history}
""".strip()
    return mistral_call(prompt)

# ---------- UI ----------
st.set_page_config(page_title="Customer Support Chatbot (Mistral)", page_icon="💬")
st.title("💬 Customer Support Chatbot (Mistral)")

mode = st.radio("Mode", ["Chat", "Summarize Conversation"], horizontal=True)

if "history" not in st.session_state:
    st.session_state.history = []

if mode == "Chat":
    inquiry = st.text_area("Customer message", height=120, placeholder="Type the customer's issue...")
    if st.button("Send"):
        if inquiry.strip():
            label = classify(inquiry)
            reply = draft_reply(inquiry, label)
            st.session_state.history.append(("Customer", inquiry))
            st.session_state.history.append(("Bot", f"[{label}] {reply}"))

    st.subheader("Conversation")
    for who, msg in st.session_state.history:
        st.markdown(f"**{who}:** {msg}")

else:
    st.subheader("Conversation summary")
    history_text = "\n".join([f"{w}: {m}" for w, m in st.session_state.history]) or "No conversation yet."
    if st.button("Summarize"):
        st.write(summarize_chat(history_text))
