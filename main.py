import os
from typing import Annotated, Literal, Optional, TypedDict
from typing_extensions import Required
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from fastapi import FastAPI
from datetime import datetime, timezone
from pymongo import MongoClient

load_dotenv()
app = FastAPI()


class Understanding(BaseModel):
    action: Literal["check_in", "late", "absent", "other"]
    site: Optional[str] = None
    minutes: Optional[int] = None

class State(TypedDict, total=False):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    action: Optional[str]
    site: Optional[str]
    minutes: Optional[int]
    awaiting_confirm: bool

class Chat(BaseModel):
    call_id: str
    message: str


def extract(messages: list[AnyMessage]) -> Understanding:
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-6-luna"))
    instructions = SystemMessage(
        content="You read a call between a cleaner and an attendance system. "
        "Find what the cleaner wants now, plus the site and minutes late. "
        "Use only what the cleaner said. Leave missing values empty."
    )
    result = llm.with_structured_output(Understanding).invoke([instructions, *messages])
    assert isinstance(result, Understanding)
    return result

def SaveAnswer(state: State):
    result = extract(state["messages"])

    # if the AI says "other", keep the action we already had
    action = result.action if result.action != "other" else state.get("action")

    return {
        "action": action,
        "site": result.site or state.get("site"),
        "minutes": result.minutes or state.get("minutes"),
    }


def respond(state: State):
    action = state.get("action")
    site = state.get("site")
    minutes = state.get("minutes")
    waiting = False

    if action is None:
        text = "I did not understand. I will pass this to a person."
    elif action == "check_in" and not site:
        text = "Which site are you at?"
    elif action == "late" and not minutes:
        text = "How many minutes late will you be?"
    else:
        if action == "check_in":
            summary = f"check you in at {site}"
        elif action == "late":
            summary = f"report that you are {minutes} minutes late"
        else:
            summary = "mark you absent today"
        text = f"Should I {summary}? Say yes or no."
        waiting = True

    return {"messages": [AIMessage(content=text)], "awaiting_confirm": waiting}


client = MongoClient(os.getenv("MONGODB_URI", "mongodb://localhost:27017"))
attendance = client["shiftcall"]["attendnce"]


def save(state: State):
    record = {
        "action": state.get("action"),
        "site": state.get("site"),
        "minutes": state.get("minutes"),
    }

    attendance.insert_one({**record, "created_at": datetime.now(timezone.utc)})
    

    text = "Saved."
    if record["action"] != "check_in":
        print("MANAGER ALERT:", record)
        text = "Saved. Your manager will be told."

    return {
        "messages": [AIMessage(content=text)],
        "action": None,
        "site": None,
        "minutes": None,
        "awaiting_confirm": False,
    }


def cancel(state: State):
    return {
        "messages": [AIMessage(content="Okay, I did not save it. Please tell me again.")],
        "action": None,
        "site": None,
        "minutes": None,
        "awaiting_confirm": False,
    }

def route(state: State) -> Literal["save", "cancel", "SaveAnswer"]:
    text = str(state["messages"][-1].content).strip().lower().rstrip(".!")

    if state.get("awaiting_confirm"):
        if text in ("yes", "yeah", "yes please", "correct"):
            return "save"
        if text in ("no", "nope", "wrong"):
            return "cancel"

    return "SaveAnswer"

builder = StateGraph(State)
builder.add_node("SaveAnswer", SaveAnswer)
builder.add_node("respond", respond)
builder.add_node("save", save)
builder.add_node("cancel", cancel)

builder.add_conditional_edges(START, route)
builder.add_edge("SaveAnswer", "respond")
builder.add_edge("respond", END)
builder.add_edge("save", END)
builder.add_edge("cancel", END)

graph = builder.compile(checkpointer=InMemorySaver())


@app.post("/chat")
def chat(body: Chat):
    config: RunnableConfig = {"configurable": {"thread_id": body.call_id}}
    result = graph.invoke({"messages": [HumanMessage(content=body.message)]}, config)
    return {"reply": result["messages"][-1].content}

if __name__ == "__main__":
    config: RunnableConfig = {"configurable": {"thread_id": "call-1"}}
    while True:
        text = input("You: ")
        if text == "quit":
            break
        result = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
        print("Agent:", result["messages"][-1].content)