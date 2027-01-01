from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

load_dotenv("../secretes/document_drafter.env")

document_content = ""
SAVE_SUCCESS_PREFIX = "Document saved successfully"

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def update(content: str) -> str:
    """Updates the document with the given content."""
    global document_content
    document_content = content
    return f"Document updated successfully! The current content is:\n{document_content}"

@tool
def save(filename: str) -> str:
    """Save the document to a text file.
    Args:
        filename (str): The text filename to save the document to.
    """
    if not filename.endswith(".txt"):
        filename = f'{filename}.txt'

    global document_content

    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(document_content)
        return f"{SAVE_SUCCESS_PREFIX} to {filename}."
    except Exception as e:
        return f"Failed to save document to {filename}. {str(e)}"


tools = [update, save]


def cond_edge_selector(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "continue"
    return "end"


def build_graph(model, checkpointer=None):
    model_with_tools = model.bind_tools(tools)

    def llm_func(state: AgentState) -> AgentState:
        system_prompt = SystemMessage(content=f"""
        You are a drafter, a helpful writing assistant. you are going to help the user update and modify documents.
        
        - If the user wants to update and modify content use 'update' tool with the updated content.
        - If the user wants to save use the 'save' tool.
        - Make sure to show the current document state after modification.
        
        The current document content is: {document_content}
        """)

        all_messages = [system_prompt] + list(state["messages"])

        model_response = model_with_tools.invoke(all_messages)

        return {"messages":  [model_response]}
        

    graph = StateGraph(AgentState)
    graph.add_node("agent", llm_func)
    graph.add_node("tools", ToolNode(tools))
    graph.set_entry_point("agent")
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("agent", cond_edge_selector, {"continue": "tools", "end": END})

    return graph.compile(checkpointer=checkpointer)


def print_messages(messages):
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            print(f"USING TOOLS: {[tc['name'] for tc in message.tool_calls]}")
            # print(f"\nAI:  {message}\n")


def run_document_agent(app):
    print("\n ===== DRAFTER ===== (type 'quit' to exit)")
    messages = []

    while True:
        user_input = input("\nWhat do you want to do? : ").strip()
        if user_input.lower() == "quit":
            break
        if not user_input:
            continue

        messages.append(HumanMessage(content=user_input))
        already_seen = len(messages)

        # One graph run = one user turn. The result holds the whole conversation.
        result = app.invoke({"messages": messages})
        messages = result["messages"]

        print_messages(messages[already_seen:])
        print(f"\nAI: {messages[-1].text}")

    print("\n ===== DRAFTER FINISHED =====")


if __name__ == "__main__":
    model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
    run_document_agent(build_graph(model))
