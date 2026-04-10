
# gemini-3-flash-preview 

import os
import uvicorn
import numpy as np
from typing import Annotated, List, TypedDict, Literal, Union
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

# LangChain & LangGraph Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# Import custom modules
from memory import SemanticMemory
from tools import ResearchTool

load_dotenv()

# Initialize Infrastructure
memory = SemanticMemory()
research_tool = ResearchTool()

# --- 0. HELPER FUNCTION ---
def get_text_content(content: Union[str, list]) -> str:
    """Safely extracts text from Gemini's multi-part content format."""
    if isinstance(content, list):
        return "".join([part.get("text", "") if isinstance(part, dict) else str(part) for part in content])
    return str(content)

# --- 1. STATE DEFINITION ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    intent: str
    context: str
    research_data: str

# --- 2. LLM CONFIGURATION ---
llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.7)

# --- 3. INFRASTRUCTURE NODES ---

def context_retriever(state: AgentState):
    print("--- STEP 1: RETRIEVING CONTEXT ---")
    query = get_text_content(state["messages"][-1].content)
    past_thoughts = memory.search_related(query)
    print(f"Found {len(past_thoughts)} related thoughts.")
    return {"context": "\n".join(past_thoughts) if past_thoughts else "No prior context."}

def researcher_node(state: AgentState):
    print("--- STEP 3: RESEARCHING WEB ---")
    if state["intent"] in ["adversarial", "socratic"]:
        query = get_text_content(state["messages"][-1].content)
        print(f"Searching Tavily for: '{query}'")
        data = research_tool.search(query)
        print("Research complete.")
        return {"research_data": data}
    print("Skipping research for this intent.")
    return {"research_data": "No research performed."}

def memory_committer(state: AgentState):
    print("--- STEP 5: COMMITTING TO MEMORY ---")
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            text = get_text_content(msg.content)
            memory.save_thought(text, {"type": "user_assertion", "intent": state.get("intent")})
            print("User thought saved to database.")
            break
    # Return the intent to ensure the state is preserved during the transition to END
    return {"intent": state.get("intent")}

# --- 4. COGNITIVE MODULES ---

def intent_detector(state: AgentState):
    print("--- STEP 2: DETECTING INTENT ---")
    last_msg = get_text_content(state["messages"][-1].content)
    prompt = [
        SystemMessage(content="Classify intent: exploration, adversarial, socratic. Return ONLY the word."),
        HumanMessage(content=last_msg)
    ]
    response = llm.invoke(prompt)
    intent_text = get_text_content(response.content).strip().lower()
    print(f"Detected Intent: {intent_text}")
    return {"intent": intent_text}

def socratic_reasoner(state: AgentState):
    print("--- STEP 4: GENERATING SOCRATIC CHALLENGE ---")
    context = state.get("context", "")
    research = state.get("research_data", "")
    system_prompt = SystemMessage(content=f"Role: Socratic Partner. PAST CONTEXT: {context}. LIVE RESEARCH: {research}. Instructions: Use research to find factual gaps. Ask 2 questions to force the user to define their logic. Do NOT give answers.")
    response = llm.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def devils_advocate(state: AgentState):
    print("--- STEP 4: GENERATING ADVERSARIAL CHALLENGE ---")
    context = state.get("context", "")
    research = state.get("research_data", "")
    system_prompt = SystemMessage(content=f"Role: Devil's Advocate. PAST CONTEXT: {context}. LIVE RESEARCH: {research}. Instructions: Assume user is wrong. Use research to prove risks. If current stance contradicts PAST CONTEXT, call it out. Be rigorous.")
    response = llm.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def knowledge_expansion(state: AgentState):
    print("--- STEP 4: GENERATING KNOWLEDGE EXPANSION ---")
    system_prompt = SystemMessage(content="Role: Knowledge Expansion Agent. Decompose into 3 paths. Connect to an unrelated field.")
    response = llm.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

# --- 5. THE ORCHESTRATOR (GRAPH) ---

def route_intent(state: AgentState) -> Literal["socratic", "adversarial", "expansion"]:
    intent = state["intent"]
    if intent == "adversarial": return "adversarial"
    if intent == "socratic": return "socratic"
    return "expansion"

workflow = StateGraph(AgentState)
workflow.add_node("context_retriever", context_retriever)
workflow.add_node("intent_detector", intent_detector)
workflow.add_node("researcher", researcher_node)
workflow.add_node("socratic_reasoner", socratic_reasoner)
workflow.add_node("devils_advocate", devils_advocate)
workflow.add_node("knowledge_expansion", knowledge_expansion)
workflow.add_node("memory_committer", memory_committer)

workflow.set_entry_point("context_retriever")
workflow.add_edge("context_retriever", "intent_detector")
workflow.add_edge("intent_detector", "researcher")
workflow.add_conditional_edges("researcher", route_intent, {"socratic": "socratic_reasoner", "adversarial": "devils_advocate", "expansion": "knowledge_expansion"})
workflow.add_edge("socratic_reasoner", "memory_committer")
workflow.add_edge("devils_advocate", "memory_committer")
workflow.add_edge("knowledge_expansion", "memory_committer")
workflow.add_edge("memory_committer", END)
cca_app = workflow.compile()

# --- 6. API LAYER (FASTAPI) ---
app = FastAPI()
class ChatInput(BaseModel): message: str

@app.post("/chat")
async def chat(input_data: ChatInput):
    print(f"DEBUG: Starting chat for message: {input_data.message[:20]}...")
    
    # Run the graph
    result = await cca_app.ainvoke({"messages": [HumanMessage(content=input_data.message)]})
    
    print("DEBUG: LangGraph ainvoke has FINISHED.") # If you don't see this, the graph is stuck.
    
    final_text = get_text_content(result["messages"][-1].content)
    
    print("DEBUG: Sending response back to UI.")
    return {
        "intent": result.get("intent", "unknown"),
        "response": final_text,
        "context_used": result.get("context", "None"),
        "research_used": "Yes" if result.get("research_data") != "No research performed." else "No"
    }

@app.get("/graph")
async def get_graph():
    """Calculates semantic connections between all thoughts using NumPy."""
    data = memory.get_all_thoughts()
    ids, documents, embeddings, metadatas = data.get('ids', []), data.get('documents', []), data.get('embeddings', []), data.get('metadatas', [])
    nodes, edges = [], []
    if not ids: return {"nodes": [], "edges": []}

    for i in range(len(ids)):
        meta = metadatas[i] if metadatas and i < len(metadatas) else {}
        intent = meta.get('intent', 'unknown')
        color = "#60A5FA" if intent == 'adversarial' else ("#818CF8" if intent == 'socratic' else "#93C5FD")
        nodes.append({"id": ids[i], "label": (documents[i][:30] + "...") if documents[i] else "Thought", "title": documents[i], "color": color})

    # CRITICAL FIX: Use 'if embeddings is not None and len(embeddings) > 0'
    if embeddings is not None and len(embeddings) > 0:
        SIMILARITY_THRESHOLD = 0.82
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                vec_i, vec_j = np.array(embeddings[i]), np.array(embeddings[j])
                similarity = np.dot(vec_i, vec_j)
                if similarity > SIMILARITY_THRESHOLD:
                    edges.append({"source": ids[i], "target": ids[j], "label": f"Related ({round(float(similarity), 2)})", "color": "#3B82F6", "width": 2})

    for i in range(len(ids)):
        if i > 0: edges.append({"source": ids[i-1], "target": ids[i], "label": "Next", "color": "#E5E7EB", "width": 1, "dashes": True})
            
    return {"nodes": nodes, "edges": edges}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
    
    # Test: python main.py  / curl -X POST http://localhost:8000/chat \
                              # -H "Content-Type: application/json" \
                              # -d '{"message": "I believe that Bitcoin consumes more energy than the entire country of Argentina."}'
                              #or
                              #curl -X POST http://localhost:8000/chat \
                              #-H "Content-Type: application/json" \
                              #-d '{"message": "I believe renewable energy is the only solution."}'  
                              #or
                              #Test Memory: curl -X POST http://localhost:8000/chat \
                              #-H "Content-Type: application/json" \
                              #-d '{"message": "I think decentralized systems are the future of finance."}'
                              #next
                              #Test: curl -X POST http://localhost:8000/chat \
                              #-H "Content-Type: application/json" \
                              #-d '{"message": "I actually think central banks are necessary for a stable economy."}'
                              # ----------------------------------------------------
                              #Run: Start with python main.py and then streamlit run ui.py in another window.