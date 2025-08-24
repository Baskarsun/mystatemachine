import os
from typing import List, TypedDict, Annotated

# --- 1. Import necessary libraries for Google Gemini ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
# *** CHANGE 1: Import add_messages to accumulate conversation history ***
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

# --- 2. Load Google API Key ---
# Make sure to have a .env file with your GOOGLE_API_KEY
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    print("ERROR: GOOGLE_API_KEY not found in .env file.")
    exit()

# --- 3. The Core Engines (The "Rulebook" as Tools) ---
# (This part remains unchanged as it's model-agnostic)

@tool
def get_regulatory_info(topic: str) -> str:
    """
    Provides pre-approved, compliant information on a specific financial topic.
    Use this for topics like 'market volatility', 'risk tolerance', or 'long-term strategy'.
    """
    print("\n--- Calling Regulatory Engine Tool ---")
    topic_lower = topic.lower()
    if "volatility" in topic_lower or "crash" in topic_lower:
        return (
            "Market fluctuations are a normal part of long-term investing. "
            "A well-diversified portfolio is designed to withstand these periods. "
            "It's often best to stay the course and avoid making emotional decisions based on short-term news."
        )
    if "risk" in topic_lower:
        return (
            "Risk tolerance is about how you emotionally and financially handle potential losses. "
            "We must align your portfolio with a level of risk that allows you to feel secure and sleep at night."
        )
    return "For specific financial advice, please consult a registered human advisor."

@tool
def check_user_emotion(chat_history: list) -> str:
    """
    Analyzes the user's most recent message to detect panic, anxiety, or confusion.
    Returns 'PANIC' or 'CALM'.
    """
    print("\n--- Calling Emotion Check Tool ---")
    last_user_message = ""
    for msg in reversed(chat_history):
        if isinstance(msg, HumanMessage):
            last_user_message = msg.content.lower()
            break
    
    if any(word in last_user_message for word in ["crash", "sell everything", "scared", "losing it all", "panic"]):
        print("   -> Emotion Detected: PANIC")
        return "PANIC"
    
    print("   -> Emotion Detected: CALM")
    return "CALM"

# --- 4. The Graph State ---
# *** CHANGE 2: Update the state to use Annotated and add_messages ***
# This tells the graph to append to the 'messages' list instead of overwriting it.
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    user_emotion: str

# --- 5. The Agents & Nodes using Google Gemini ---

# Initialize the Google LLM for our Dialogue Agent
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest")

# DIALOGUE AGENT (The "Heart")
dialogue_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an empathetic financial co-pilot. Your primary role is to be supportive and understanding. "
            "Listen to the user's concerns and validate their feelings. Do not provide financial advice yourself. "
            "When facts are needed, use the available tools. Your goal is to make the user feel heard and safe."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)
dialogue_agent_runnable = dialogue_prompt | llm.bind_tools([get_regulatory_info])


# NODES
def dialogue_agent_node(state: AgentState):
    print("\n--- Calling Dialogue Agent Node (Gemini) ---")
    # The 'messages' in the state now contain the full conversation history.
    response = dialogue_agent_runnable.invoke({"messages": state["messages"]})
    # The response will be appended to the history by LangGraph.
    return {"messages": [response]}

def emotion_check_node(state: AgentState):
    print("\n--- Calling Emotion Check Node ---")
    emotion = check_user_emotion.invoke({"chat_history": state["messages"]})
    return {"user_emotion": emotion}

def regulatory_tool_node(state: AgentState):
    print("\n--- Calling Regulatory Tool Node ---")
    tool_call = state["messages"][-1].tool_calls[0]
    tool_output = get_regulatory_info.invoke(tool_call["args"])
    tool_message = ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"])
    # This ToolMessage will be appended to the history.
    return {"messages": [tool_message]}

# ROUTER
def router(state: AgentState):
    print(f"\n--- Routing based on emotion: {state['user_emotion']} ---")
    last_message = state["messages"][-1]
    
    # If the agent decided to call a tool, we must route to the tool node.
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "get_regulatory_info"
    
    # Otherwise, we can end the conversation turn.
    return "END"


# --- 6. Build the LangGraph ---
graph_builder = StateGraph(AgentState)

graph_builder.add_node("dialogue_agent", dialogue_agent_node)
# We don't need a separate emotion_check_node in the main flow for this logic.
# The emotion check is more for a different kind of routing or state update.
# For simplicity and fixing the core bug, we'll route directly based on tool calls.
# The emotion tool is still available if a more complex agent needs it.
graph_builder.add_node("regulatory_tool_node", regulatory_tool_node)

graph_builder.set_entry_point("dialogue_agent")

# A simplified and more robust routing logic
graph_builder.add_conditional_edges(
    "dialogue_agent",
    # This function checks the last message from the dialogue agent
    lambda state: "get_regulatory_info" if isinstance(state["messages"][-1], AIMessage) and state["messages"][-1].tool_calls else "END",
    {
        "get_regulatory_info": "regulatory_tool_node",
        "END": END,
    },
)
graph_builder.add_edge("regulatory_tool_node", "dialogue_agent")

empathy_graph = graph_builder.compile()

# --- 7. Interact with the Agent ---

def run_agent(query):
    # The 'messages' key is now managed by the add_messages function in the state
    initial_state = {"messages": [HumanMessage(content=query)]}
    
    print(f"User Query: {query}\n")
    final_state = None
    for s in empathy_graph.stream(initial_state):
        print(s)
        print("----")
        final_state = s

    if final_state:
        final_key = list(final_state.keys())[0]
        final_ai_message = final_state[final_key]['messages'][-1].content
        print("\n======================")
        print(f"Final AI Response: {final_ai_message}")
        print("======================\n")


# --- Example Conversations ---
print("="*50)
print("Example 1: User is Calm (with tool use)")
print("="*50)
run_agent("Hi, can you tell me about risk tolerance?")

print("\n" * 3)

print("="*50)
print("Example 2: User is Panicking (with tool use)")
print("="*50)
run_agent("The market is crashing! I'm so scared I'm going to lose everything! Should I sell?")
