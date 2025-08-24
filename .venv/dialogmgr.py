import os
import operator
from typing import TypedDict, Annotated, Sequence

# It's okay if these imports show an error in your editor before you install them
try:
    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
    from langgraph.graph import StateGraph, END
    print("--- Successfully imported libraries ---")
except ImportError as e:
    print(f"--- IMPORT ERROR: {e} ---")
    print("--- Please run 'pip install langgraph langchain_core' in your terminal ---")
    exit() # Exit the script if libraries are not found

# --- 1. Define the State ---
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]


# --- 2. Define the Agents (Nodes) ---
def create_worker_node(agent_name: str, action_description: str):
    """Factory function to create a new worker node."""
    def worker_node(state: AgentState) -> AgentState:
        print(f"--- Executing {agent_name} ---")
        # The "agent" simply appends a message to the state.
        # We use AIMessage to signify that this is an agent's output.
        new_message = AIMessage(
            content=f"Step Complete: {agent_name} has finished {action_description}."
        )
        return {"messages": [new_message]}
    return worker_node

research_agent = create_worker_node("Research Agent", "gathering information")
writer_agent = create_worker_node("Writer Agent", "drafting a blog post")
editor_agent = create_worker_node("Editor Agent", "reviewing the draft")


# --- 3. Define the Intelligent Observer (Router) ---
# This new observer logic is stateful. It checks what has been done
# before deciding the next step, which prevents loops.
def observer_router(state: AgentState) -> str:
    """
    This is the observer's intelligent logic. It inspects the history of messages
    to decide which agent should act next, preventing loops.
    """
    print("--- Observer is making a decision ---")
    
    # Find the last user instruction (HumanMessage)
    last_user_message = next((msg for msg in reversed(state['messages']) if isinstance(msg, HumanMessage)), None)
    
    # Find the last AI message to see what was just done
    last_ai_message = next((msg for msg in reversed(state['messages']) if isinstance(msg, AIMessage)), None)
    
    # If there's no user message, we can't do anything.
    if not last_user_message:
        return "end"

    user_intent = last_user_message.content.lower()
    
    last_step = ""
    if last_ai_message:
        content = last_ai_message.content.lower()
        if "research agent" in content:
            last_step = "research"
        elif "writer agent" in content:
            last_step = "write"
        elif "editor agent" in content:
            last_step = "edit"

    # Routing logic based on the last completed step and user intent
    if last_step == "research" and ("write" in user_intent or "draft" in user_intent):
        print("Observer: Research is done, now routing to Writer.")
        return "writer_agent"
    elif last_step == "write" and ("polish" in user_intent or "review" in user_intent):
        print("Observer: Writing is done, now routing to Editor.")
        return "editor_agent"
    elif last_step == "edit" and ("finish" in user_intent or "stop" in user_intent):
        print("Observer: Editing is done, finishing up.")
        return "end"
        
    # Initial routing based on user intent if no steps have been taken
    if not last_step:
        if "gather" in user_intent or "research" in user_intent:
            print("Observer: Starting with Research.")
            return "research_agent"
        if "write" in user_intent or "draft" in user_intent:
            print("Observer: Starting with Writing.")
            return "writer_agent"
        if "polish" in user_intent or "review" in user_intent:
            print("Observer: Starting with Editing.")
            return "editor_agent"

    # If the process should end
    if "finish" in user_intent or "stop" in user_intent:
        return "end"

    # If the last logical step was completed, end the process.
    if last_step == "edit":
        return "end"
    
    print("Observer: No clear next step found based on user intent. Ending.")
    return "end"


# --- 4. Construct the Graph ---
print("--- Building the graph ---")
workflow = StateGraph(AgentState)
workflow.add_node("research_agent", research_agent)
workflow.add_node("writer_agent", writer_agent)
workflow.add_node("editor_agent", editor_agent)
workflow.set_entry_point("research_agent")

node_to_router_map = {
    "research_agent": "research_agent",
    "writer_agent": "writer_agent",
    "editor_agent": "editor_agent",
    "end": END
}

workflow.add_conditional_edges("research_agent", observer_router, node_to_router_map)
workflow.add_conditional_edges("writer_agent", observer_router, node_to_router_map)
workflow.add_conditional_edges("editor_agent", observer_router, node_to_router_map)


# --- 5. Compile and Run the Graph ---
print("--- Compiling the graph ---")
app = workflow.compile()
print("--- Graph compiled successfully ---")


# Let's run the state machine with a sequence of tasks
print("\n--- Starting First Graph Execution ---")
inputs = {"messages": [HumanMessage(content="First, gather information on the latest AI trends and then finish.")]}

for event in app.stream(inputs, stream_mode="values"):
    latest_messages = event["messages"]
    print("\n--- Current State ---")
    for msg in latest_messages:
        print(f"[{type(msg).__name__}]: {msg.content}")

print("\n--- First task sequence finished ---\n")

# Run it again with a different sequence
print("\n--- Starting Second Graph Execution ---")
inputs_2 = {"messages": [HumanMessage(content="Please write a blog post, then polish it, and then stop.")]}

for event in app.stream(inputs_2, stream_mode="values"):
    latest_messages = event["messages"]
    print("\n--- Current State ---")
    for msg in latest_messages:
        print(f"[{type(msg).__name__}]: {msg.content}")

print("\n--- Graph execution complete. ---")
