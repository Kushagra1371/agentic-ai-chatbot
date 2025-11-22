# chatbot_frontend.py
import streamlit as st
import uuid
from chatbot_backend import chatbot, retrieve_all_threads, delete_thread
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage







def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []

def add_thread(thread_id: str):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id: str):
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
        messages = state.values.get("messages", []) if state and hasattr(state, "values") else []
    except Exception:
        messages = []
    temp_messages = []
    for msg in messages:
        try:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        except Exception:
            try:
                content = getattr(msg, "content", str(msg))
                temp_messages.append({"role": "assistant", "content": content})
            except Exception:
                continue
    return temp_messages

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    # fetch from backend
    threads = retrieve_all_threads()
    # ensure current thread is in
    if st.session_state["thread_id"] not in threads:
        threads.append(st.session_state["thread_id"])
    st.session_state["chat_threads"] = threads

add_thread(st.session_state["thread_id"])

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")
# Show reverse order (latest first)
for thread_id in st.session_state["chat_threads"][::-1]:
    cols = st.sidebar.columns([3, 1])
    load_key = f"load_{thread_id}"
    del_key = f"del_{thread_id}"

    # Load conversation button
    if cols[0].button(str(thread_id), key=load_key):
        st.session_state["thread_id"] = thread_id
        st.session_state["message_history"] = load_conversation(thread_id)

    if cols[1].button("Del", key=del_key):
        try:
            deleted = delete_thread(thread_id)
            if deleted:
                st.session_state["chat_threads"] = [t for t in st.session_state["chat_threads"] if t != thread_id]
                # if deleted current thread, reset to new thread
                if str(st.session_state.get("thread_id")) == str(thread_id):
                    reset_chat()
                st.sidebar.success(f"Thread {thread_id} deleted.")
            else:
                st.session_state["chat_threads"] = [t for t in st.session_state["chat_threads"] if t != thread_id]
                if str(st.session_state.get("thread_id")) == str(thread_id):
                    reset_chat()
                st.sidebar.info(f"No saved checkpoint found for {thread_id}; removed from view.")
        except Exception as e:
            st.sidebar.error(f"Error deleting thread: {e}")

st.title("LangGraph Chatbot — Streamlit UI")

message_container = st.container()
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input
user_input = st.chat_input("Type here")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}
        placeholder = st.empty()
        accumulated = ""

        try:
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(f"Using `{tool_name}` …", expanded=True)
                    else:
                        status_holder["box"].update(label=f"Using `{tool_name}` …", state="running", expanded=True)

                if isinstance(message_chunk, AIMessage):
                    # append and render progressively
                    accumulated += message_chunk.content
                    placeholder.markdown(accumulated)

            if status_holder["box"] is not None:
                status_holder["box"].update(label="Tool finished", state="complete", expanded=False)

            ai_message = accumulated or " "
        except Exception as e:
            ai_message = f"Error generating response: {e}"
            placeholder.markdown(ai_message)

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
