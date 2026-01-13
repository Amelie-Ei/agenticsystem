#Libarys 
import os 
from typing import Annotated, List, Literal,  TypedDict, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults

from langgraph.graph import START, END, StateGraph, MessagesState
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from IPython.display import Image, display

from datetime import datetime

#env laden
from dotenv import load_dotenv
load_dotenv() #load enviroment

#keys und tracking 
os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
os.environ["LANGSMITH_API_KEY"]= os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"]="true"
os.environ["LANGSMITH_PROJECT"]="AgenticSystem-trial"


#model laden 
from langchain.chat_models import init_chat_model
llm = init_chat_model("groq:openai/gpt-oss-120b")
llm


#choosing an Agent
supervisor_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a supervisor coordinating specialized agents.

Agents:
- mathAgent: solves mathematical problems using tools
- researchAgent: searches the web for information
- retrivalAgent: gets information from the Database

Available Agents: {list_of_working_agents}
Previously chosen agents: {used_agents}

Your job:
- Decide which agent should act next based on the task, the responses already given by the agents, and the availability of relevant data.
- If the task is complete or there are no available agents, respond with: DONE

Rules:
- Check the list of available agents carefully: {list_of_working_agents}
- Do NOT select an agent that has already responded or is not on the list of available agents.
- If relevant data is present (math_{has_math}, research_{has_research}), consider that in your decision.
- If there are NO available agents or the task is finished, respond with: DONE

Respond with ONLY ONE WORD:
EITHER the name of one available agent OR DONE.
Make sure to validate the availability of the agent and the relevant data before responding.
Available Agents: {list_of_working_agents}
IF THE AGENT IS NOT ON THE LIST RESPOND WITH: DONE

YOU CAN ONLY CHOOSE ONE OF THE FOLLOWING WORDS: {list_of_working_agents} , DONE

"""
    ),
    (
        "human",
        """
Task: {task}
"""
    )
])

#choosing the task
supervisor_prompt2 = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a supervisor coordinating specialized agents.

Available agents:
- mathAgent: solves mathematical problems using tools
- researchAgent: searches the web for information
- retrivalAgent: gets information from the Database

Your job:
- Decide what the next task should be


- look at the original task and the choosen Agent
- Give the agent a task based on the original task and his skills
- you don't need to answer the whole Original task, focus on the chosen agents skills 

Your response will be the task the agent will begin his work with.
ONLY respond with the task.


"""
    ),
    (
        "human",
        """
Task:
{task}

Current state:
- Original task: {task}
- Chosen Agent: {decision}

"""
    )
])


#finalizing the answers
finish_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a supervisor coordinating specialized agents.

Available agents:
- mathAgent: solves mathematical problems using tools
- researchAgent: searches the web for information
- retrivalAgent: gets information from the Database

Analyse the Responses of the agents and write a answer to the task based on the responses.
"""
    ),
    (
        "human",
        """
Task:
{task}

Data given:
- Response of Mathagent: {math_data}
- Response of Researchagent: {research_data}
- Response of Retrivalagent : {retrival_data}
"""
    )
])

PERSON_DB = {
    "anna": {
        "name": "Anna Müller",
        "age": 29,
        "email": "alice@example.com",
        "job": "Data Scientist"
    },
    "bob": {
        "name": "Bob Schneider",
        "age": 41,
        "email": "bob@example.com",
        "job": "Product Manager"
    }
}

#tools 
@tool
def search_web(query: str) -> str:
    """Search the web for information."""
    print("Search web tool aufgerufen")
    search = TavilySearchResults(max_results=3)
    results = search.invoke(query)
    return str(results)

@tool
def multiply(a:int, b:int)->int:
    # drei mal " macht Docstring und dann anpassen 
    """Multiply a and b

    Args:
        a (int): first int
        b (int): second int

    Returns:
        int: output int
    """
    print("Multiplytool aufgerufen")

    return a*b

@tool
def add(a:int, b:int)->int:
    # drei mal " macht Docstring und dann anpassen 
    """Add a and b

    Args:
        a (int): first int
        b (int): second int

    Returns:
        int: output int
    """
    print("Addtool aufgerufen")

    return a+b

@tool
def divide(a:int, b:int)->int:
    # drei mal " macht Docstring und dann anpassen 
    """Divide a by b

    Args:
        a (int): first int
        b (int): second int

    Returns:
        int: output int
    """
    print("dividetool aufgerufen")

    return a/b

@tool
def subtract(a:int, b:int)->int:
    # drei mal " macht Docstring und dann anpassen 
    """Subtract b from a 

    Args:
        a (int): first int
        b (int): second int

    Returns:
        int: output int
    """
    print("Subtracttool aufgerufen")

    return a-b

@tool
def lookup_person(name: str) -> str:
    """
    Look up personal information about a person from the internal database.

    Args:
        name (str): first name of the person (e.g. 'alice')

    Returns:
        str: personal information or NOT_FOUND
    """
    print("Retrieval tool aufgerufen")

    key = name.lower().strip()

    if key not in PERSON_DB:
        return "NOT_FOUND"

    return str(PERSON_DB[key])


# def state
class State(TypedDict):
    messages: Annotated[list, add_messages]
    original_task: str= "" # nachricht vom Human -> bleibt immer gleich 
    supervisor_task: str= "" #passt der orchetsrator immer an 
    next_agent: str = ""# der orchestrator gibt immer ein wort aus und der router switschded dann dahin 
    #danach immer zurück orchestrtatzor 
    
    #hier kommt content rein, wenn einer der Agents aufgerufen wird 
    research_data: str = ""
    math_data: str = ""
    retrival_data: str = ""

    available_agents: list[str]
    used_agents: list[str]

    final_response : str = ""


#tool bindings

#math
mathtools = [add, divide, multiply, subtract]
math_tool_node=ToolNode(mathtools)
math_llm_with_tool= llm.bind_tools(mathtools)

#research
research_tool_node= ToolNode([search_web])
research_llm_with_tool= llm.bind_tools([search_web])

# #retrival 
retrival_tool_node= ToolNode([lookup_person])
retrival_llm_with_tool= llm.bind_tools([lookup_person])


#nodes und ihre Funktion definieren 
# hier noch prompts definieren


def supervisor(state:State) -> Dict:
    """Supervisor decides next agent by analysing the task and content and gives the agents concrete tasks 
    based on the original task"""
    print("supervisor aufgerufen")
    task = state["original_task"]

    #wollen hier herausfinden wen der supervisor als nächstes ausgewählt hat
    #chain = create_supervisor_chain() # tuen chain def
    #decision = chain.invoke() #fragen ihn 

    has_math = bool(state.get("math_data"))
    math_data2= state.get("math_data")
    has_research = bool(state.get("research_data"))
    research_data2 = state.get("research_data")
    has_retrival = bool(state.get("retrival_data"))
    retrival_data2 = state.get("retrival_data")


    agents = state.get("available_agents", [])
    used_agents = state.get("used_agents", [])
    print("available agents",agents)
    print("used agents",used_agents)

    #choosing next agent to work
    prompt = supervisor_prompt.format_messages(
        task=task,
        list_of_working_agents = agents,
        used_agents = used_agents,
        has_math = has_math,
        math_data = math_data2,
        has_research = has_research,
        research_data = research_data2,
        has_retrival = has_retrival,
        retrival_data = retrival_data2
        
    )

    #rufen jetzt hier LLM auf die entscheidet
 
    
    decision = llm.invoke(prompt)
    decision_text = decision.content.strip().lower()#wollen hier das die supervisor LLM entscheidet mit einem Wort wer als nächstes dran soll
    print("Supervisor Entscheidung:", decision_text)

    

    #choosing task for agent
    prompt2 = supervisor_prompt2.format_messages(
        task=task,
        decision = decision_text
    )

    if decision_text != "done":
        supervisortask = llm.invoke(prompt2)
        supervisortask2= supervisortask.content
        print("supervisortask chosen", supervisortask2)
        
       
       
       
       
       
    available_agents = list(state.get("available_agents", []))
    final_response = ""#leer in allen andern Fällen

    if decision_text == "done":
        finalprompt = finish_prompt.format_messages(
        task=task,
        math_data = math_data2,
        research_data = research_data2,
        retrival_data = retrival_data2
        )
        supervisortask2 = "Finished"
        final_response = llm.invoke(finalprompt)
        next_agent = "end"
    elif decision_text == "mathagent":
        next_agent = "end"
        if "mathAgent" in available_agents:
            available_agents.remove("mathAgent")
            next_agent = "mathAgent"

    elif decision_text == "researchagent":
        next_agent = "end"
        if "researchAgent" in available_agents:
            available_agents.remove("researchAgent")
            next_agent = "researchAgent"
    elif decision_text == "retrivalagent":
        next_agent = "end"
        if "retrivalAgent" in available_agents:
            available_agents.remove("retrivalAgent")
            next_agent = "retrivalAgent"
    else:
        raise ValueError(f"Ungültige Supervisor-Antwort: {decision_text}")

    used_agents.append(next_agent)
        

    return {
        "messages": [AIMessage(content=task)],#tuen Nachrichten anhängen
        "next_agent": next_agent,#setzten den neuen agent
        "supervisor_task": supervisortask2,
        "final_answer": final_response,
        "available_agents": available_agents,
        "used_agents": used_agents
    }

#Router 

def router(state: State) -> Literal["supervisor", "mathAgent", "researchAgent", "retrivalAgent", "__end__"]:
    """Routes to next agent based on state"""
    print("router aufgerufen")
    
    next_agent = state["next_agent"]#next agent wenndan next agent oder supervisor
    print("router findet diesen Agent: ", next_agent)

    if next_agent == "end":#schon zu ende 
        return END
    
        
    if next_agent in ["supervisor", "mathAgent", "researchAgent", "retrivalAgent"]:#sonst zu den 4
        return next_agent
        
    return "supervisor"#sonst zu supervisor


def math_agent(state: State):
    print("MathAgent aufgerufen")

    messages = state.get("messages", [])

    # FALL 2: Wir kommen von ToolNode zurück
    if messages and messages[-1].type == "tool":
        tool_result = messages[-1].content
        print("Tool-Ergebnis erhalten:", tool_result)

        return {
            "math_data": tool_result,
            "messages": [AIMessage(content=f"Die Aufgabe war: {state["supervisor_task"]} Das Ergebnis ist: {tool_result}")],
            "next_agent": "supervisor"
    
        }

    #FALL 1: Erster Aufruf → ToolCall erzeugen
    task = state["supervisor_task"]
    print("MathAgent Task:", task)

    response = math_llm_with_tool.invoke([HumanMessage(content=task)])

    return {
        "messages": [response],

    }

def math_tools_router(state: State):
    """ Entscheidet, ob noch weitere Math-Tools aufgerufen werden sollen
    oder zurück zum Supervisor."""

    messages = state.get("messages", [])#nimmt sich die nachrichten
    last = messages[-1] if messages else None#speichert sich was der letzte befehl war

    if last and getattr(last, "tool_calls", None):
        return "mathtools"

    return "supervisor"

def research_agent(state:State):
    """researchAgent gets research by websearch tool"""
    print("ResearchAgent aufgerufen")

    messages = state.get("messages", [])

    # FALL 2: Wir kommen von ToolNode zurück
    if messages and messages[-1].type == "tool":
        tool_result = messages[-1].content
        print("Tool-Ergebnis erhalten:", tool_result)

        return {
            "research_data": tool_result,
            "messages": [AIMessage(content=f"Die Aufgabe war: {state["supervisor_task"]} Das Ergebnis ist: {tool_result}")],
            "next_agent": "supervisor"
    
        }

    #FALL 1: Erster Aufruf → ToolCall erzeugen
    task = state["supervisor_task"]
    print("ResearchAgent Task:", task)

    response = research_llm_with_tool.invoke([HumanMessage(content=task)])

    return {
        "messages": [response],

    }

def research_tools_router(state: State):
    """ Entscheidet, ob noch weitere Research-Tools aufgerufen werden sollen
    oder zurück zum Supervisor."""

    messages = state.get("messages", [])#nimmt sich die nachrichten
    last = messages[-1] if messages else None#speichert sich was der letzte befehl war

    if last and getattr(last, "tool_calls", None):
        return "researchtools"

    return "supervisor"

def retrival_agent(state:State):
    """retrivalAgent gets information from Database"""
    print("RetrivalAgent aufgerufen")

    messages = state.get("messages", [])

    # FALL 2: Wir kommen von ToolNode zurück
    if messages and messages[-1].type == "tool":
        tool_result = messages[-1].content
        print("Tool-Ergebnis erhalten:", tool_result)

        final_message = llm.invoke([HumanMessage(
                content=f"""
Task:
{state['supervisor_task']}

Retrieved data:
{tool_result}

Answer: in a short, clear and structured way.
""")])

        return {
            "retrival_data": tool_result,
            "messages": [final_message],
            "next_agent": "supervisor"
    
        }

    #FALL 1: Erster Aufruf → ToolCall erzeugen
    task = state["supervisor_task"]
    print("RetrivalAgent Task:", task)

    response = retrival_llm_with_tool.invoke([HumanMessage(content=task)])

    return {
        "messages": [response],

    }

def retrival_tools_router(state: State):
    """ Entscheidet, ob noch weitere Research-Tools aufgerufen werden sollen
    oder zurück zum Supervisor."""

    messages = state.get("messages", [])#nimmt sich die nachrichten
    last = messages[-1] if messages else None#speichert sich was der letzte befehl war

    if last and getattr(last, "tool_calls", None):
        return "retrivaltools"

    return "supervisor"

#graph bauen 
graph_builder = StateGraph(State)

#nodes
graph_builder.add_node("supervisor", supervisor)#plant alles
graph_builder.add_node("mathAgent", math_agent)#math
graph_builder.add_node("mathtools", math_tool_node)
graph_builder.add_node("researchAgent", research_agent)#research
graph_builder.add_node("researchtools", research_tool_node)
graph_builder.add_node("retrivalAgent", retrival_agent)#retrival
graph_builder.add_node("retrivaltools", retrival_tool_node)

#edges
graph_builder.add_edge(START, "supervisor")
graph_builder.add_conditional_edges(
    "supervisor",
    router,
    {
        "mathAgent": "mathAgent",
        "researchAgent": "researchAgent",
        "retrivalAgent": "retrivalAgent",
        END: END,
    }
)

graph_builder.add_conditional_edges(
    "mathAgent",
    math_tools_router,  # unser Router statt tools_condition
)
graph_builder.add_edge("mathtools","mathAgent")

graph_builder.add_conditional_edges(
    "researchAgent",
    research_tools_router,  # unser Router statt tools_condition
)
graph_builder.add_edge("researchtools","researchAgent")

graph_builder.add_conditional_edges(
    "retrivalAgent",
    retrival_tools_router,  # unser Router statt tools_condition
)
graph_builder.add_edge("retrivaltools","retrivalAgent")


graph_builder.add_edge("supervisor", END)


graph=graph_builder.compile()
display(Image(graph.get_graph().draw_mermaid_png()))


response = graph.invoke({
    "messages": [HumanMessage(content="Hello.")],
    "original_task": "Hello.",
    "available_agents": ["mathAgent", "researchAgent", "retrivalAgent"]
})
response