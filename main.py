from fastapi import FastAPI
from dotenv import load_dotenv
from typing import  TypedDict
from langgraph.graph import START, END , StateGraph



class StateAgent(TypedDict):
    query: str
    refined_query: str
    step_breakdown: str
    disease: str

load_dotenv()
import os

groq_api_key = os.getenv("GROQ_API_KEY")

app = FastAPI()

from langchain_groq import ChatGroq

llm = ChatGroq(model="llama-3.1-8b-instant", api_key=groq_api_key)

async def refined_query(agent: StateAgent)-> StateAgent:
    nl_query = agent["query"]
    prompt = f"""
You are a helpful and a very knowledgable AI assistance that basically helps to convert vague queries into good deep query. So you are given some context in a very vague manner, you just need to return an indepth query by getting the most of the context from the query. Just return the deep query. Input query is given by: {nl_query}
    """

    result = await llm.ainvoke(prompt)

    agent["refined_query"] = result.content

    return agent

async def step_by_step(agent: StateAgent)-> StateAgent:
    refined_nl_query = agent["refined_query"]

    prompt = f""" 
    You are a AI health care detective assistant that basically helps to find the most probable root cause of the symptoms. 
You have a query, you just need to predict the most probable reason behind the symptoms defined in the query. Input query: {refined_nl_query}. Output step by step
    """

    result = await llm.ainvoke(prompt)

    agent["step_breakdown"] = result.content

    return agent

async def get_disease(state: StateAgent)-> StateAgent:
    step = state["step_breakdown"]
    prompt =f"""
You are a disease predictor agent that basicaly predicts the most probable disease that the customer be facing on the ananlysis of step by step breakdown analysis: {step}. You just need to return the most probable disease, nothing more.
"""
    result = await llm.ainvoke(prompt)
    state["disease"] = result.content
    return state

async def get_llm_invoke(query: str):
    prompt = f""" 
You are an AI health assistant that helps the customers to solve their health related queries by finding out the best remedies in accordance to their symtops. You also predict the most probable disease that they may be suffering from.
User query is: {query}. Answer in simple language just like a doctor.
    """

    result =  llm.invoke(prompt)

    return result.content

graph = StateGraph(StateAgent)

graph.add_node("refined_query", refined_query)
graph.add_node("step_by_step", step_by_step)
graph.add_node("get_disease", get_disease)

graph.add_edge(START, "refined_query")
graph.add_edge("refined_query", "step_by_step")
graph.add_edge("step_by_step", "get_disease")
graph.add_edge("get_disease", END)


workflow = graph.compile()

@app.get('/')
async def health():
    return {"health_status":"healthy"}

@app.post('/query')
async def post_query(query: str):

    result = await get_llm_invoke(query)
    return {"message": result}

@app.post('/lang-query')
async def lang_query(query: str):
    initial_state: StateAgent = {
        "query": query,
        "refined_query": "",
        "step_breakdown": "",
        "disease": ""
    }

    res = await workflow.ainvoke(initial_state)
    return res