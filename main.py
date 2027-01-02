from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.types import Command, interrupt
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, InjectedState
from langgraph.checkpoint.sqlite import SqliteSaver
import argparse
import os



load_dotenv("../secretes/document_drafter.env")

SAVE_SUCCESS_PREFIX = "Document saved successfully"

# if 2 tools update the document same time use the new one
def keep_latest(current: str, new: str) -> str:
    return new 

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    document: Annotated[str, keep_latest]

@tool
def update(content: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
    """Updates the document with the given content."""
    return Command(update={"document": content, "messages": [ToolMessage("Document updated successfully.", tool_call_id=tool_call_id)]})

def with_txt(filename: str) -> str:
    return filename if filename.endswith(".txt") else f"{filename}.txt"

@tool
def save(filename: str, state: Annotated[dict, InjectedState]) -> str:
    """Save the document to a text file.
    Args:
        filename (str): The text filename to save the document to.
    """

    requested_tools = [tool_call["name"] for tool_call in state["messages"][-1].tool_calls]
    if "update" in requested_tools:
        return "Not saved: the document was being updated at the same time. Call save again."
    if requested_tools.count("save") > 1:
        return "Not saved: save one file at a time."

    filename = with_txt(filename)
    document = state.get("document", "")

    decision = interrupt({"filename": filename, "exists": os.path.exists(filename), "preview": document[:200]})

    if decision["action"] == "rename":
        filename = with_txt(decision["filename"])
        if os.path.exists(filename):
            return f"Not saved: {filename} already exists."
    elif decision["action"] != "approve":
        return "Not saved: the user cancelled."

    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(document)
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
        
        The current document content is: {state.get("document", "")}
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


def get_draft_versions(app, config):
    """return each version of the draft once, newest first"""
    versions = []
    for snapshot in app.get_state_history(config):
        document = snapshot.values.get("document", "")

        if document != "" and document not in versions:
            versions.append(document)

    return versions


def ask_approval(request):
    """Show what is about to be saved and return the user's decision."""
    print(f"\nSave to {request['filename']}?")
    if request["exists"]:
        print("WARNING: this file already exists and will be replaced.")
    print(f"---\n{request['preview']}\n---")

    while True:
        choice = input("[a]pprove, [r]ename or [c]ancel: ").strip().lower()
        if choice == "a":
            return {"action": "approve"}
        if choice == "c":
            return {"action": "cancel"}
        if choice == "r":
            new_name = input("New filename: ").strip()
            if new_name:
                return {"action": "rename", "filename": new_name}


def resolve_interrupts(app, config):
    """Ask the user and continue the graph until it is no longer paused."""
    while interrupts := app.get_state(config).interrupts:
        decision = ask_approval(interrupts[0].value)
        app.invoke(Command(resume=decision), config)


def run_document_agent(app, thread_id="default"):
    config = {"configurable": {"thread_id": thread_id}}
    saved = app.get_state(config).values # for a new thread this is always {} 

    if saved.get("document"):
        print(f"Current document draft: {saved.get("document")}")

    print("\n ===== DRAFTER ===== (type 'quit' to exit)")

    if app.get_state(config).interrupts:
        resolve_interrupts(app, config)
        print(f"\nAI: {app.get_state(config).values['messages'][-1].text}")

    while True:
        user_input = input("\nWhat do you want to do? : ").strip()
        if user_input.lower() == "quit":
            break
        if not user_input:
            continue

        if user_input == "/history":
            draft_versions = get_draft_versions(app=app, config=config)
            for i, draft in enumerate(draft_versions, start=1):
                print(f"\n*** draft: {i} ***\n")
                print(f"{draft}")
            continue

        if user_input == "/undo":
            draft_versions = get_draft_versions(app=app, config=config)
            if len(draft_versions) > 1:
                previous_draft = draft_versions[1]
                app.update_state(config, {"document": previous_draft, "messages": [AIMessage(content=f"The user ran /undo. This is now the current draft:\n\n{previous_draft}")]})
                print(f"Restored the draft to: {previous_draft}")
            else:
                print("Nothing to undo.")

            continue
            
        already_seen = len(app.get_state(config).values.get("messages", []))

        app.invoke({"messages": [HumanMessage(content=user_input)]}, config)
        resolve_interrupts(app, config)
        messages = app.get_state(config).values["messages"]

        print_messages(messages[already_seen:])
        print(f"\nAI: {messages[-1].text}")

    print("\n ===== DRAFTER FINISHED =====")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draft documents with an AI assistant.")
    parser.add_argument("--thread", default="default", help="name of the session to open")
    args = parser.parse_args()

    model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

    with SqliteSaver.from_conn_string("drafter.sqlite") as checkpointer:
        graph_app = build_graph(model, checkpointer=checkpointer)
        run_document_agent(app=graph_app, thread_id=args.thread)
