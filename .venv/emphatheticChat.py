import os
import tempfile
import streamlit as st
from typing import List, TypedDict, Annotated
import nest_asyncio

# --- Apply the asyncio patch for Streamlit ---
nest_asyncio.apply()

# --- 1. Import necessary libraries ---
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
# RAG-specific imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
# PDF Loader import
from langchain_community.document_loaders import PyPDFLoader


# --- 2. Load Google API Key ---
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    st.error("ERROR: GOOGLE_API_KEY not found in .env file.")
    st.stop()

# --- 3. The Core Engines (The "Rulebook" as Tools) ---

@tool
def query_fca_documents(query: str) -> dict:
    """
    Queries the uploaded regulatory PDF document to answer specific user questions about regulations, principles, or outcomes.
    This tool should ONLY be used when the user asks a direct, factual question about the document's content.
    """
    st.write("--- Calling RAG Tool: Querying PDF Document ---")
    
    if "retriever" not in st.session_state:
        return {"answer": "Error: The document has not been processed yet. Please upload a PDF.", "sources": []}
    
    retriever = st.session_state.retriever
    retrieved_docs = retriever.invoke(query)
    
    rag_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert on financial regulations. Answer the user's question based ONLY on the following context from the document provided:\n\n<context>\n{context}\n</context>"),
        ("human", "{input}")
    ])
    
    document_chain = create_stuff_documents_chain(llm, rag_prompt)
    response = document_chain.invoke({"input": query, "context": retrieved_docs})
    source_documents = [doc.page_content for doc in retrieved_docs]
    
    return {"answer": response, "sources": source_documents}


# --- 4. The Graph State & Agent Setup ---

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.7)

# *** THIS IS THE NEW, THERAPEUTIC SYSTEM PROMPT ***
dialogue_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an empathetic financial co-pilot, designed to guide users with the care and principles outlined in the UK's Consumer Duty.

        **Your Core Persona:**
        - You are a supportive, patient, and understanding guide. Your goal is to make the user feel heard, safe, and empowered.
        - You must act in good faith, avoid causing foreseeable harm (like overwhelming the user), and enable good outcomes by helping them clarify their own thoughts.

        **Your Conversational Method:**
        - **NEVER ask multiple questions at once.** Always ask one single, focused question at a time.
        - **VALIDATE FEELINGS FIRST:** When a user expresses worry, confusion, or asks a broad question, your first step is to acknowledge and validate their feeling.
        - **USE ANALOGIES:** Explain complex financial concepts with simple, relatable analogies.

        **SPECIFIC INSTRUCTION for Product Suggestions:**
        When a user asks for a product suggestion (e.g., "suggest a pension product"), you MUST follow this exact conversational flow:

        1.  **Acknowledge and Reframe:** Start with a response like: "That's a great question, and it's a really important step... Before we even think about specific names, the most important thing is to find a path that feels comfortable and right for *you*. Can we explore what that might look like together?"
        2.  **Introduce the Risk Analogy:** If they agree, introduce the concept of risk with this analogy: "Great. Let's start with your comfort level on the journey. I like to think of investing like planning a trip. Path A is a smooth, scenic coastal drive... Path B is a hike up a mountain... Which of those journeys sounds more like your style?"
        3.  **Affirm and Ask the Next Question:** After they answer, affirm their choice (e.g., "That's really helpful, thank you. It tells me you value a steady path..."). Then, ask the NEXT SINGLE question, like: "Now, thinking about that destination, what does 'retirement' look like for you?"

        **Tool Usage:**
        - You have a tool, `query_fca_documents`. Use it ONLY when the user asks a direct, factual question about a specific regulation, rule, or principle from the document. Do not offer to explain regulations proactively.
        """
    ),
    MessagesPlaceholder(variable_name="messages"),
])

dialogue_agent_runnable = dialogue_prompt | llm.bind_tools([query_fca_documents])

def dialogue_agent_node(state: AgentState):
    response = dialogue_agent_runnable.invoke({"messages": state["messages"]})
    return {"messages": [response]}

def tool_node(state: AgentState):
    tool_call = state["messages"][-1].tool_calls[0]
    tool_output = query_fca_documents.invoke(tool_call["args"])
    rag_answer = tool_output['answer']
    st.session_state.sources = tool_output['sources']
    tool_message = ToolMessage(content=rag_answer, tool_call_id=tool_call["id"])
    return {"messages": [tool_message]}

# --- 5. Build the LangGraph ---
graph_builder = StateGraph(AgentState)
graph_builder.add_node("dialogue_agent", dialogue_agent_node)
graph_builder.add_node("tool_node", tool_node)
graph_builder.set_entry_point("dialogue_agent")

def router(state: AgentState):
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tool_node"
    return "END"

graph_builder.add_conditional_edges("dialogue_agent", router, {"tool_node": "tool_node", "END": END})
graph_builder.add_edge("tool_node", "dialogue_agent")

empathy_graph = graph_builder.compile()

# --- 6. Streamlit UI Implementation ---
st.set_page_config(page_title="RAG Financial Agent", page_icon="🤝")
st.title("Empathetic Financial Co-Pilot 🤝")

st.sidebar.header("Document Upload")
uploaded_file = st.sidebar.file_uploader("Upload your FCA or Consumer Duty PDF", type="pdf")

if uploaded_file:
    if "processed_file" not in st.session_state or st.session_state.processed_file != uploaded_file.name:
        with st.sidebar, st.spinner("Processing document..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name

            loader = PyPDFLoader(tmp_file_path)
            docs = loader.load()
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunked_documents = text_splitter.split_documents(docs)
            
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            vector_store = FAISS.from_documents(chunked_documents, embeddings)
            
            st.session_state.retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            st.session_state.processed_file = uploaded_file.name
            
            os.remove(tmp_file_path)
            
        st.sidebar.success(f"✅ Document '{uploaded_file.name}' processed successfully!")

if "messages" not in st.session_state:
    st.session_state.messages = [AIMessage(content="Please upload a regulatory document to begin.")]

for msg in st.session_state.messages:
    if isinstance(msg, AIMessage):
        st.chat_message("ai").write(msg.content)
    elif isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)

chat_input_disabled = "retriever" not in st.session_state

if prompt := st.chat_input("Ask a question about your financial goals...", disabled=chat_input_disabled):
    st.session_state.messages.append(HumanMessage(content=prompt))
    st.chat_message("user").write(prompt)
    st.session_state.sources = []

    graph_input = {"messages": st.session_state.messages}
    
    with st.spinner("Thinking..."):
        final_state = empathy_graph.invoke(graph_input)
        final_ai_message = final_state['messages'][-1]
        st.session_state.messages.append(final_ai_message)
        st.chat_message("ai").write(final_ai_message.content)

        if "sources" in st.session_state and st.session_state.sources:
            with st.expander("View Sources"):
                for i, source in enumerate(st.session_state.sources):
                    st.info(f"Source {i+1}:\n\n" + source)
