from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import CSVLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import Tool
from langgraph.prebuilt import ToolNode
from typing import Annotated,Sequence, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate
from langchain_groq import ChatGroq
from typing import Literal
from pydantic import BaseModel, Field
from langgraph.graph import END, StateGraph, START,MessagesState
from langgraph.prebuilt import tools_condition
from langchain_core.messages import HumanMessage,AIMessage
from pprint import pprint
from langgraph.types import Command
from langchain.agents import create_agent
from dotenv import load_dotenv
import os
import operator
from langchain_core.runnables import  RunnablePassthrough
from docx import Document
from docx.shared import Inches
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["TAVILY_API_KEY"]=os.getenv("TAVILY_API_KEY")
llm = ChatGroq(model_name="openai/gpt-oss-120b",temperature=0)

class Router(TypedDict):
    next:Literal['Researcher','Reporter','finish']
class State(MessagesState):
    next:str
    messages: Annotated[Sequence[BaseMessage], operator.add]
members=['Researcher','Reporter']
options = members+["FINISH"]

system_prompt = f"""
You are a supervisor managing a task delegation system with the following workers: {members}.

Your job is to decide which worker should act next based on the user’s input.

Guidelines:
- Carefully read the user’s message.
- If the message clearly requires a specific action (e.g., search, double check, rewrite), assign it to the appropriate worker.
- If the message is general, conversational, or does **not** require any specific action, immediately respond with `FINISH`.
- Do **not** invent tasks or assign actions unless the message clearly demands it.

Each worker will return results after completing their task.
Once all necessary tasks are completed and the output if ready and satisfactory send it to summarizer agent to submit and if user asks make him a pdf, end the flow by responding with `FINISH`.

Be strict — if the message is casual, rhetorical, or lacks a clear task, reply with `END`.
"""

TAVILY_API_KEY=os.getenv("TAVILY_API_KEY")
search_tool=TavilySearchResults(tavily_api_key=TAVILY_API_KEY)

file_path=r"C:\Users\hardi\OneDrive\Desktop\pharma project\data\final_disease_drug_mapping.csv"
loader=CSVLoader(file_path)
data=loader.load()

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5",encode_kwargs={"batch_size": 256})
vectorstore = FAISS.from_documents(data, embeddings)
retriever=vectorstore.as_retriever()

def supervisor_agent(state:State)->Command[Literal['Researcher','Reporter','__end__']]:
    messages=[{"role":"system","content":system_prompt},]+state["messages"]
    llm_w_st_op=llm.with_structured_output(Router)
    response=llm_w_st_op.invoke(messages)
    goto=response["next"]
    if goto=="FINISH":
        goto=END
    return Command(goto=goto,update={"next":goto})
class ReaserchRouter(TypedDict):
    next:Literal["Chemist","Hospital","Supervisor"]

def research_agent1(state: State) -> Command[Literal["Chemist","Hospital","Supervisor"]]:
    prompt="""You are a supervisor managing a task delegation system with the following workers: {"Chemist","Hospital","Supervisor"}.
    Your job is to decide which worker should act next based on the user’s input.If the work is done give the answer Supervisor"""
    messages=[{"role":"system","content":prompt},]+state["messages"]
    llm_w_st_op=llm.with_structured_output(ReaserchRouter)
    response=llm_w_st_op.invoke(messages)
    goto=response["next"]
    if goto=="Supervisor":
        goto="Supervisor"
    return Command(goto=goto,update={"next":goto})

def DndM_agent3(state:State)->Command[Literal["Supervisor"]]:
    question = state["messages"][-1].content
    prompt=ChatPromptTemplate.from_messages([
        ("system","You are a helpful medical assistant/chemist. Use the following pieces of medical data to answer the question at the end.This is a CSV file that will provide you diseasename and drug name, match it with the user's disease and symptoms and then tell the specific drug/medicine name. If you don't know the answer, just say that you don't know , don't try to make up an medicine that will harm.If you find any conflict in drug then confirm with drug agent dont proceed to give answer."),
        ("user","Context:\n{context}\n\nQuestion:\n{question}\n\n{format_instructions}"),])
    prompt=prompt.partial(format_instructions=StrOutputParser.get_format_instructions())
    chain=(
    {"context":retriever , "question":RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser())
    response = chain.invoke(question)
    return Command(update={"messages": [AIMessage(content=response, name="disease_drug_agent")]},goto="Supervisor")

def hospital_agent4(state: State) -> Command[Literal["Supervisor"]]:
    hospital_agent = create_agent(llm, tools=[search_tool], system_prompt="You are a researcher for finding good and trustable hospitals general medical/health problems. Do not tell any medicine .")
    question = state["messages"][-1].content
    response = hospital_agent.invoke(question)
    return Command(update={"messages": [AIMessage(content=response, name="hospital_agent")]},goto="Supervisor")

class ReportRouter(TypedDict):
    next:Literal["Summarizer", "DocGenerator", "Supervisor"]

def report_team2(state: State) -> Command[Literal["Summarizer", "DocGenerator", "Supervisor"]]:
    prompt="""You are a supervisor managing a task delegation system with the following workers: {"Summarizer", "DocGenerator", "Supervisor"}.
    Your job is to decide which worker should act next based on the user’s input.If the work is done give the answer Supervisor"""
    messages=[{"role":"system","content":prompt},]+state["messages"]
    llm_w_st_op=llm.with_structured_output(ReaserchRouter)
    response=llm_w_st_op.invoke(messages)
    goto=response["next"]
    if goto=="Supervisor":
        goto="Supervisor"
    return Command(goto=goto,update={"next":goto})

def summarizer_agent5(state:State)->Command[Literal["Supervisor"]]:
    summarizer_prompt=ChatPromptTemplate.from_messages([
        ("system","You are a summarizer that summarizes the work done by other agents into a concise final report."),
        ("user","Based on the following conversation, provide a concise summary of the key points and outcomes:\n\n{conversation}\n\nSummary:")])
    chain=(
    {"conversation":state["messages"][-1].content} 
    | summarizer_prompt
    | llm)
    summary=chain.invoke()
    return Command(update={"messages": [AIMessage(content=summary, name="Summarizer")]},goto=END)

def generate_medical_report(disease, symptoms, medicine, hospital, filename="medical_report.docx"):
    document = Document()

    document.add_heading('Medical Report', level=0)

    document.add_heading('Patient Condition', level=1)
    document.add_paragraph(
        f"Disease Identified: {disease}",
        style="Intense Quote"
    )

    document.add_heading('Symptoms', level=1)
    for s in symptoms:
        document.add_paragraph(f"- {s}", style='List Bullet')

    document.add_heading('Recommended Medication', level=1)
    document.add_paragraph(f"Suggested medicine: {medicine}")

    if hospital:
        document.add_heading('Nearest Suitable Hospital', level=1)
        document.add_paragraph(hospital)

    document.add_page_break()
    document.add_paragraph("This is an auto-generated report based on user input.")

    document.save(filename)
    return filename

def doc_generator_agent6(state: State) -> Command[Literal["Supervisor"]]:
    info = state["messages"][-1].content
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract disease, symptoms, medicine, hospital from the text."),
        ("user", "{text}")])
    extractor_chain = prompt | llm | StrOutputParser()
    extracted = extractor_chain.invoke({"text": info})
    disease = extracted.get("disease", "")
    symptoms = extracted.get("symptoms", [])
    medicine = extracted.get("medicine", "")
    hospital = extracted.get("hospital", "")
    report = generate_medical_report(
        disease=disease,
        symptoms=symptoms,
        medicine=medicine,
        hospital=hospital,
        filename="final_report.docx")
    return Command(update={"messages": [AIMessage(content=f"Your medical report has been generated: {report}", name="doc_agent")]},goto="Supervisor")


workflow=StateGraph(State)
workflow.add_node("Supervisor", supervisor_agent)
workflow.add_node("Researcher", research_agent1)
workflow.add_node("Chemist", DndM_agent3)
workflow.add_node("Hospital", hospital_agent4)
workflow.add_node("Reporter",report_team2)
workflow.add_node("Summarizer",summarizer_agent5)
workflow.add_node("DocGenerator",doc_generator_agent6)
workflow.add_edge(START,"Supervisor")

workflow.add_edge("Chemist", "Supervisor")
workflow.add_edge("Hospital", "Supervisor")
workflow.add_edge("Summarizer", "Supervisor")
workflow.add_edge("DocGenerator", "Supervisor")
app=workflow.compile()

