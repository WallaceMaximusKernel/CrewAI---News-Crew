
import os
import requests
from datetime import date
from typing import Type

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool

# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv(override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SEARCHAPI_API_KEY = os.getenv("SEARCHAPI_API_KEY")
MODEL = os.getenv("MODEL")

if not OPENAI_API_KEY or not SEARCHAPI_API_KEY or not MODEL:
    raise ValueError(
        "Please check OPENAI_API_KEY, SEARCHAPI_API_KEY and MODEL in .env"
    )

# --------------------------------------------------
# 2. Define SearchApi tool input
# --------------------------------------------------

class SearchApiInput(BaseModel):
    query: str = Field(
        description="Technology news search query"
    )


# --------------------------------------------------
# 3. Create custom SearchApi tool
# --------------------------------------------------

class SearchApiTool(BaseTool):
    name: str = "SearchApi Google Search"

    description: str = (
        "Search Google for the latest technology news "
        "and return relevant search results."
    )

    args_schema: Type[BaseModel] = SearchApiInput

    def _run(self, query: str) -> str:

        url = "https://www.searchapi.io/api/v1/search"

        headers = {
            "Authorization": f"Bearer {SEARCHAPI_API_KEY}"
        }

        params = {
            "engine": "google",
            "q": query
        }

        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        results = data.get("organic_results", [])[:7]

        if not results:
            return "No search results found."

        formatted_results = []

        for index, item in enumerate(results, start=1):
            formatted_results.append(
                f"{index}. Headline: {item.get('title', 'N/A')}\n"
                f"Source URL: {item.get('link', 'N/A')}\n"
                f"Description: {item.get('snippet', 'N/A')}\n"
            )

        return "\n".join(formatted_results)


# --------------------------------------------------
# 4. Initialize SearchApi tool
# --------------------------------------------------

search = SearchApiTool()


# --------------------------------------------------
# 5. Agent 1: Researcher
# --------------------------------------------------

researcher = Agent(
    role="Technology News Researcher",

    goal=(
        "Find today's top 3 technology news stories "
        "from reliable sources."
    ),

    backstory=(
        "You are an experienced technology news researcher. "
        "You identify important technology developments and "
        "provide accurate, relevant and up-to-date information."
    ),

    tools=[search],

    llm=MODEL,

    verbose=True
)


# --------------------------------------------------
# 6. Agent 2: Writer
# --------------------------------------------------

writer = Agent(
    role="Technology Newsletter Writer",

    goal=(
        "Create a clear and engaging five-line "
        "technology newsletter."
    ),

    backstory=(
        "You are a professional technology newsletter writer. "
        "You turn research into short, easy-to-understand "
        "news updates for a general audience."
    ),

    llm=MODEL,

    verbose=True
)


# --------------------------------------------------
# 7. Task 1: Research today's technology news
# --------------------------------------------------

find = Task(
    description=(
        f"Research today's date: {date.today().isoformat()}. "
        "Find the top 3 latest technology news stories. "
        "Use reliable sources and verify that the stories are current. "
        "For each story, provide its headline, source, date and "
        "a brief explanation of why it matters."
    ),

    expected_output=(
        "Three clearly numbered technology news stories. "
        "Each must include a headline, source, publication date "
        "and a brief explanation."
    ),

    agent=researcher
)


# --------------------------------------------------
# 8. Task 2: Write the technology newsletter
# --------------------------------------------------

write = Task(
    description=(
        "Use the research provided by the Researcher to create "
        "a technology newsletter. Include the three news stories "
        "and a combined explanation of why they matter. "
        "Do not perform additional research."
    ),

    expected_output=(
        "A newsletter with exactly 5 lines:\n"
        "Line 1: Title 'Tech in 5 lines'.\n"
        "Lines 2-4: Three numbered news stories, one per line.\n"
        "Line 5: Why it matters, in one line.\n"
        "Do not add any extra lines."
    ),

    agent=writer,

    context=[find]
)


# --------------------------------------------------
# 9. Create sequential Crew
# --------------------------------------------------

crew = Crew(
    agents=[researcher, writer],

    tasks=[find, write],

    process=Process.sequential,

    verbose=True
)


# --------------------------------------------------
# 10. Execute the Crew
# --------------------------------------------------

result = crew.kickoff()

print("\n========== FINAL TECH NEWSLETTER ==========\n")

print(result)