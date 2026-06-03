from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
from typing import TypedDict, Union
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from uuid import UUID, uuid4
from fastapi import FastAPI
import httpx

MATH_MONITOR_URL = "http://localhost:8001"

class AgentState(TypedDict):
    messages: list[Union[HumanMessage, AIMessage, SystemMessage]]
    context_id: UUID | None

class RequestMessage(BaseModel):
    context_id: UUID | None = None
    messages: list[Union[HumanMessage, AIMessage]]

class ResponseMessage(BaseModel):
    context_id: UUID
    messages: list[Union[HumanMessage, AIMessage]]
    response: AIMessage

class ClientQuestion(BaseModel):
    question: str

client = httpx.AsyncClient()

async def get_math_monitor_answers(state: AgentState):
    response = await client.post(f"{MATH_MONITOR_URL}/send", 
                    json=RequestMessage(context_id=uuid4(), messages=state["messages"]).model_dump(mode="json"))
    data = response.json()
    parsed = ResponseMessage.model_validate(data)
    return {
        "context_id": parsed.context_id,
        "messages": parsed.messages
    }

app = FastAPI()

graph = StateGraph(AgentState)
graph.add_node("math_monitor", get_math_monitor_answers)
graph.add_edge(START, "math_monitor")
graph.add_edge("math_monitor", END)
build = graph.compile()

@app.post("/send")
async def get_client_answer(request: ClientQuestion):
    response = await build.ainvoke(AgentState(messages=[HumanMessage(content=request.question)]))
    return {
        "response": response
    }


