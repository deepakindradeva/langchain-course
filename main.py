from dotenv import load_dotenv
from typing import List

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from langchain_core.prompts import PromptTemplate
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage

# from tavily import TavilyClient
from langchain_tavily import TavilySearch

from pydantic import BaseModel, Field
load_dotenv()

class Source(BaseModel):
    url: str = Field(description="URL of the source")

class AgentResponse(BaseModel):
    answer: str = Field(description="The Agents answer to the query")
    sources: List[Source] = Field(description="List of sources used to answer the query")

# @tool
# def search(query: str) -> str:
#     """Search the web for information given a search query."""
#     print(f"Searching for {query}")
#     return tavily_search.search(query=query)

llm = ChatOpenAI(model="gpt-4o")
# llm = ChatOpenAI(model="gemini-2.5-flash")
# llm = ChatOllama(temperature=0, model="gemma3:270m")
# tools = [search]

tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")
    # information = """Elon Reeve Musk (/ˈiːlɒn/ EE-lon; born June 28, 1971) is a businessman and entrepreneur known for his leadership of Tesla, SpaceX, X, and xAI. Musk has been the wealthiest person in the world since 2025; as of February 2026, Forbes estimates his net worth to be around US$852 billion.

    # Born into a wealthy family in Pretoria, South Africa, Musk emigrated in 1989 to Canada; he has Canadian citizenship since his mother was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California to pursue business ventures. In 1995, Musk co-founded the software company Zip2. Following its sale in 1999, he co-founded X.com, an online payment company that later merged to form PayPal, which was acquired by eBay in 2002. Musk also became an American citizen in 2002."""

    # summary_template = """
    #     Given the information {information} about a person I want you to create:
    #     1. A short summary
    #     2. Two interesting facts about them
    # """
    # summary_prompt_template = PromptTemplate(
    #     input_variables=["information"],
    #     template=summary_template
    # )
    # llm = ChatOpenAI(temperature=0, model="gpt-5")
    # llm = ChatOpenAI(model="gemini-3-flash-preview")
    # llm = ChatOllama(temperature=0, model="gemma3:270m")
    # chain = summary_prompt_template | llm
    # response = chain.invoke(input={"information": information})

    # print(response.content)


    result = agent.invoke({"messages": HumanMessage(content="Search for 3 job postings for an AI engineer using langchain in the bay area on LinkedIn and list their details")})
    print(result)

if __name__ == "__main__":
    main()
