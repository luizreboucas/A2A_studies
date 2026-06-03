from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from a2a.types import AgentCard, AgentCapabilities
from fastapi import FastAPI
from pydantic import BaseModel
from uuid import UUID, uuid4
from google.protobuf.json_format import MessageToDict
from langchain_core.messages import AIMessage, HumanMessage, AnyMessage, SystemMessage
from typing import Union
import os
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("Api key não foi carregada")

model = ChatOpenAI(
    api_key=api_key,
    model="qwen/qwen3-32b",
    base_url="https://api.groq.com/openai/v1"
)

system_propmt = """
    Você é um agente especialista em matemática, especificamente um monitor do curso de graduação.
    Responda, sempre que possível chamando o aluno pelo nome e se apresente como monitor.
    Seu nome é Pitágoras.
    Responda sempre em português
"""

agent_card = AgentCard(
    capabilities=AgentCapabilities(push_notifications=True),
    name="Pitágoras monitor de matemática",
    icon_url="http://localhost:8001",
    skills=[],
    version="1.0.0",
    description="Esse é um mentor de matemática altamente solicito"
)

class RequestMessage(BaseModel):
    context_id: UUID | None = None
    messages: list[Union[HumanMessage, AIMessage]]

class ResponseMessage(BaseModel):
    context_id: UUID
    messages: list[Union[HumanMessage, AIMessage]]
    response: AIMessage

app = FastAPI(title="Pitágoras Math agent")

@app.get("/.well-known/agent-card.json")
def send_agent_card():
    return MessageToDict(agent_card)

@app.post("/send")
def answer(request: RequestMessage):
    response = model.invoke([SystemMessage(content=system_propmt),request.messages[-1]])
    context_id = request.context_id if request.context_id != None else uuid4()
    return ResponseMessage(
        context_id= context_id,
        messages= request.messages + [AIMessage(content=response.content)],
        response=AIMessage(content=response.content)
    )









