# Import necessary libraries
import os                                      # Used to access environment variables (like API keys)
from langchain_openai import ChatOpenAI        # Wrapper to use OpenAI’s models with LangChain
from crewai_tools import WebsiteSearchTool     # Tool that allows agents to search the web
from crewai import Agent, Task ,Crew           # CrewAI main classes: Agent, Task, and Crew

# ---------------------------
# STEP 1: Set OpenAI API key
# ---------------------------
# ❌ Not recommended: Hardcoding your API key in code.
os.environ["OPENAI_API_KEY"] = "sk-proj-Gb__xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
 # ✅ Better: Set this in your system environment variables instead of writing here.

# ---------------------------
# STEP 2: Initialize the LLM
# ---------------------------
# ChatOpenAI → wrapper to talk to OpenAI’s GPT models.
# - temperature=0 → makes responses more factual, less creative.
# - model="gpt-4o-mini" → correct model name (cheap & fast GPT-4 variant).
llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")

# ---------------------------
# STEP 3: Create Tools
# ---------------------------
# Tools are like abilities that agents can use.
# WebsiteSearchTool → lets the agent fetch/search information from websites.
web_search_tool = WebsiteSearchTool()

# ---------------------------
# STEP 4: Define Agent 1 (Researcher)
# ---------------------------
# An agent is like a "virtual teammate".
# Here, the researcher knows how to search the web + analyze market data.
researcher = Agent(
    role="Market search analyst",    # Job title of the agent
    goal="Provide up-to-date market analysis of the top 5 AI companies in the world",  # What it must achieve
    backstory="An expert market research analyst with a keen eye for market trends",   # Background story
    tools=[web_search_tool],         # This agent can use the website search tool
    llm=llm,                         # This agent thinks using OpenAI’s model
    verbose=True,                    # Print logs of what the agent is doing
)

# ---------------------------
# (Optional Test Run)
# ---------------------------
# You can test the researcher alone by running:
# result = researcher.run("Give me the top 5 AI companies and their recent market news.")
# print("✅ Agent Result:\n", result)

# ---------------------------
# STEP 5: Define Agent 2 (Writer)
# ---------------------------
# Another agent for writing blog posts.
Write = Agent(
    role="Content-writer",   # Job title
    goal="Craft engaging blog posts about the latest top 5 AI companies in the world",  # Writing task
    backstory="A skilled writer with the passion for technology and AI",  # Personality/skills
    tools=[],                # This agent has no tools (it only writes using LLM knowledge)
    llm=llm,                 # Uses same GPT model
    verbose=True,            # Print logs
)

# ---------------------------
# STEP 6: Define Tasks
# ---------------------------
# A Task = specific job assigned to an agent.

# Task 1 → Research job for the researcher agent
Research = Task(
    description="Search the web for the latest top 5 AI companies in the world",
    expected_output="A summary of the latest top 5 AI companies in the world",
    agent=researcher,   # Assign this task to the researcher
)

# Task 2 → Writing job for the writer agent
write = Task(
    description="Write an engaging blog post about the latest top 5 AI companies in the world",
    expected_output="A well-structured, 4–5 paragraph blog post about the latest top 5 AI companies",
    agent=Write,        # Assign this task to the writer
    output_file='AI_Practicr/new_post123.md'   # Save the blog post into this file
)

# ---------------------------
# STEP 7: Define the Crew
# ---------------------------
# A Crew = group of agents working together on tasks in a sequence.
crew = Crew(
   agents=[researcher, Write],  # Add both agents to the crew
   tasks=[Research, write],     # Add tasks to be executed
   verbose=True,                # Print logs
   planning=True                # Crew will auto-plan the execution order
)

# ---------------------------
# STEP 8: Run the Crew
# ---------------------------
# This will trigger the whole workflow:
# 1. Researcher searches for latest AI companies.
# 2. Writer creates a blog post based on that research.
# 3. Blog post is saved to output file.
crew.kickoff()