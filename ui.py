import streamlit as st
import requests
from streamlit_agraph import agraph, Node, Edge, Config
from streamlit_chat import message

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="CCA Thought Workspace", 
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Cognitive Challenge Agent")
st.caption("Your Personal Intellectual Ecosystem | Phase 1 Prototype")

# --- 1. SIDEBAR: CONTROLS & STATUS ---
with st.sidebar:
    st.header("Cognitive Status")
    if st.button("Clear Session History"):
        st.session_state.messages = []
        st.success("Session history cleared.")
    
    st.divider()
    st.subheader("System Architecture")
    st.info("""
    - **Engine:** Gemini 3 Flash Preview
    - **Memory:** ChromaDB (Semantic)
    - **Search:** Tavily (Real-time)
    - **Logic:** LangGraph Orchestrator
    """)
    
    st.divider()
    st.write("### Knowledge Map Legend")
    st.write("🔵 **Adversarial** (Challenged)")
    st.write("🟣 **Socratic** (Explored)")
    st.write("⚪ **Sequence** (Timeline)")
    st.write("🟦 **Semantic** (Related)")

# --- 2. STATE MANAGEMENT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 3. MAIN INTERFACE TABS ---
tab1, tab2 = st.tabs(["💬 Dialogue", "🕸️ Thought Map"])

# --- TAB 1: CONVERSATIONAL UI ---
with tab1:
    chat_container = st.container()
    
    with chat_container:
        for i, msg in enumerate(st.session_state.messages):
            message(
                msg["content"], 
                is_user=msg["is_user"], 
                key=f"msg_{i}_{hash(msg['content'])}"
            )
            if not msg["is_user"]:
                meta = []
                if msg.get("research") == "Yes": meta.append("🔍 Research used")
                if msg.get("context") != "No prior context.": meta.append("📚 Context retrieved")
                if meta:
                    st.caption(" | ".join(meta))

    if prompt := st.chat_input("State an idea or ask a question..."):
        st.session_state.messages.append({"content": prompt, "is_user": True})
        
        with st.spinner("Agent is reasoning..."):
            try:
                # Use 127.0.0.1 and 120s timeout for stability
                response = requests.post(
                    "http://127.0.0.1:8000/chat", 
                    json={"message": prompt},
                    timeout=120
                )
                data = response.json()
                
                st.session_state.messages.append({
                    "content": data["response"], 
                    "is_user": False,
                    "intent": data["intent"],
                    "research": data.get("research_used"),
                    "context": data.get("context_used")
                })
                st.rerun()
                
            except Exception as e:
                st.error(f"Backend Error: {e}")

# --- TAB 2: INTELLIGENT THOUGHT MAP ---
with tab2:
    st.subheader("Semantic Idea Graph")
    
    # We use a button to prevent background DB locks during chat
    if st.button("Load / Refresh Thought Map"):
        try:
            # Fetch Graph Data from FastAPI
            graph_res = requests.get("http://127.0.0.1:8000/graph", timeout=15).json()
            
            if not graph_res["nodes"]:
                st.info("No thoughts saved yet. Start a conversation first.")
            else:
                # 1. Prepare Nodes
                nodes = [
                    Node(
                        id=n["id"], 
                        label=n["label"], 
                        size=25, 
                        title=n["title"], 
                        color=n["color"]
                    ) for n in graph_res["nodes"]
                ]
                
                # 2. Prepare Edges
                edges = [
                    Edge(
                        source=e["source"], 
                        target=e["target"], 
                        label=e.get("label", ""),
                        color=e["color"],
                        width=e["width"],
                        dashed=e.get("dashes", False)
                    ) for e in graph_res["edges"]
                ]
                
                # 3. Graph Configuration
                config = Config(
                    width=1000, 
                    height=700, 
                    directed=True, 
                    physics=True, 
                    nodeHighlightBehavior=True, 
                    highlightColor="#F87171",
                    collapsible=False,
                    staticGraph=False
                )
                
                # 4. Render
                agraph(nodes=nodes, edges=edges, config=config)

        except Exception as e:
            st.error(f"Graph Connection Error: {e}")
    else:
        # This is the ONLY else needed for the button
        st.info("Click the button above to visualize your current Thought Map.")
