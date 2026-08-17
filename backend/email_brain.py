# =================================================================
# email_brain.py  -  THE SHARED "BRAIN"
# RAG + 3 CrewAI agents + validation loop + memory.
# Used by BOTH approach 1 (python only) and approach 2 (fastapi + n8n).
#
# NOTE: the print() lines are ONLY for learning - they let you watch
# the flow in your terminal. You can remove them later.
# =================================================================

import os
import re
import json
import time
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from serpapi import GoogleSearch          # SerpAPI client (google-search-results)

load_dotenv()

# ---- settings ----
# resolve paths relative to THIS file's folder (backend/), so it no longer
# matters what directory you launch the script from after the backend/
# frontend split.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

llm = LLM(model="gpt-4o-mini", temperature=0.3)   # fast model (helps the 1-min SLA)
MAX_RETRIES = 1            # keep web-search retries LOW for the SLA
SLA_SOFT_LIMIT = 45        # seconds - stop looping if we get near the 60s limit
CONFIDENCE_PASS = 70       # minimum confidence score to accept an answer
MEMORY_FILE = os.path.join(BASE_DIR, "memory_store.json")


# ---- 1. WARM START: build the vector DB ONCE (not per email) ----
# This runs a single time when this file is first imported. Rebuilding the
# index for every email would be far too slow for a 1-minute SLA.
def build_vector_db():
    loader = DirectoryLoader(os.path.join(BASE_DIR, "data"), glob="**/*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"[BRAIN]   split the PDF(s) into {len(chunks)} chunks")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_db = FAISS.from_documents(chunks, embeddings)
    return vector_db

print("[BRAIN] ===== email_brain.py is being imported =====")
print("[BRAIN] Building knowledge base (this happens ONE time)...")
vector_db = build_vector_db()
print("[BRAIN] Knowledge base ready. Agents are set up.")
print("[BRAIN] ===== email_brain.py import finished =====\n")


# ---- 2. TOOLS ----
@tool("Knowledge Base Search")
def knowledge_base_tool(query: str) -> str:
    """Search the company knowledge base (PDF) for policies, pricing, shipping,
    refunds, warranty, and other support information."""
    print("[BRAIN]      -> knowledge_base_tool: searching FAISS vector DB")
    results = vector_db.similarity_search(query, k=4)
    return "\n\n".join([d.page_content for d in results])


@tool("Web Search")
def web_search_tool(query: str) -> str:
    """Search the live web using SerpAPI for current information that is not in
    the company knowledge base."""
    print("[BRAIN]      -> web_search_tool: calling SerpAPI")
    params = {"q": query, "api_key": os.getenv("SERPAPI_API_KEY"), "num": 4}
    search = GoogleSearch(params)
    data = search.get_dict()
    items = data.get("organic_results", [])
    snippets = []
    for it in items[:4]:
        snippets.append(f"{it.get('title', '')}: {it.get('snippet', '')}")
    if not snippets:
        return "No useful web results found."
    return "\n".join(snippets)


# ---- 3. THE THREE AGENTS ----
rag_agent = Agent(
    role="Customer Support RAG Agent",
    goal="Draft an accurate answer to the customer's email using the knowledge base.",
    backstory=(
        "You answer strictly from the knowledge base and the conversation history. "
        "You never invent facts. If the knowledge base does not cover it, you say so."
    ),
    tools=[knowledge_base_tool],
    llm=llm, verbose=False, allow_delegation=False,
)

validation_agent = Agent(
    role="Answer Validation Agent",
    goal="Score how well an answer addresses the customer's question.",
    backstory=(
        "You are strict and fair. You return ONLY a JSON object with a score from "
        "0 to 100 and a short reason."
    ),
    llm=llm, verbose=False, allow_delegation=False,
)

web_agent = Agent(
    role="Web Research Agent",
    goal="Find a correct answer from the web when the knowledge base is not enough.",
    backstory="You search the web with the Web Search tool and write a short, correct answer.",
    tools=[web_search_tool],
    llm=llm, verbose=False, allow_delegation=False,
)

response_agent = Agent(
    role="Response Writer Agent",
    goal="Write the final friendly, personalized email reply to the customer.",
    backstory="You write warm, clear, professional replies addressed to the specific sender.",
    llm=llm, verbose=False, allow_delegation=False,
)


# ---- 4. MEMORY (simple JSON file keyed by the sender's email) ----
def load_memory(sender):
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get(sender, [])

def save_memory(sender, question, answer):
    data = {}
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    history = data.get(sender, [])
    history.append({"question": question, "answer": answer})
    data[sender] = history[-5:]          # keep only the last 5 exchanges
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def memory_to_text(history):
    if not history:
        return "No past conversation."
    lines = []
    for h in history:
        lines.append(f"Customer: {h['question']}\nAssistant: {h['answer']}")
    return "\n".join(lines)


# ---- 5. HELPER: pull a numeric score out of the validation agent's reply ----
def parse_score(text):
    # try to read a JSON object first
    try:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            obj = json.loads(match.group(0))
            return int(obj.get("score", 0))
    except Exception:
        pass
    # otherwise grab the first number we can find
    m = re.search(r"\b(\d{1,3})\b", text)
    if m:
        return int(m.group(1))
    return 0          # if nothing found, treat as 0 (safely triggers web search)


# ---- 6. EACH AGENT STEP AS A SMALL FUNCTION ----
# the exact phrase Agent 1 must return when the KB context doesn't cover the
# question - checked in code (not left to the validator's judgement) so a
# model that "just knows" a general-knowledge answer (e.g. capital cities)
# can't sneak an ungrounded answer through as if it came from the KB.
NOT_FOUND_SENTINEL = "NOT_FOUND_IN_KB"

def agent1_draft_answer(question, memory_text):
    print("[BRAIN]   running Agent 1 (RAG) crew...")
    # retrieve the KB context ourselves (instead of leaving it to the agent's
    # discretion whether to call the tool) so we can both (a) force the agent
    # to answer ONLY from this text and (b) hand the same context to the
    # validator later, so grounding can be checked, not just correctness.
    kb_chunks = vector_db.similarity_search(question, k=4)
    kb_context = "\n\n".join(d.page_content for d in kb_chunks) if kb_chunks else "(no chunks retrieved)"

    task = Task(
        description=f"""
        Past conversation with this customer:
        {memory_text}

        The customer now asks:
        {question}

        Knowledge base context (this is the ONLY information you are allowed to
        use - do NOT use any outside/general knowledge, even if you personally
        know the answer):
        ---
        {kb_context}
        ---

        Write a clear draft answer using ONLY the knowledge base context above.
        If that context does not contain the information needed to answer the
        question, reply with EXACTLY this text and nothing else: {NOT_FOUND_SENTINEL}
        """,
        expected_output=f"A draft answer to the customer's question, or exactly {NOT_FOUND_SENTINEL}.",
        agent=rag_agent,
    )
    crew = Crew(agents=[rag_agent], tasks=[task], process=Process.sequential, verbose=False)
    return str(crew.kickoff()).strip(), kb_context


def agent2_score(question, answer, kb_context=None):
    print("[BRAIN]   running Agent 2 (validation) crew...")
    if kb_context is not None:
        # grounded scoring: an answer only earns a high score if it is
        # actually supported by the KB context, not merely "correct" -
        # otherwise a model's own general knowledge (e.g. capital cities)
        # would score high despite the KB never covering it.
        grounding_block = f"""
        Knowledge base context the answer was supposed to be based on:
        ---
        {kb_context}
        ---

        First check: is the proposed answer actually supported by the context
        above? If the answer relies on information NOT present in that context
        (even if the information happens to be true), you MUST score it 20 or
        below, because it is not a grounded knowledge-base answer.
        """
    else:
        grounding_block = ""

    task = Task(
        description=f"""
        Customer question:
        {question}

        Proposed answer:
        {answer}
        {grounding_block}
        Judge how well the answer addresses the question (accuracy and completeness{', AND whether it is grounded in the context above' if kb_context is not None else ''}).
        Reply ONLY as JSON like: {{"score": 85, "reason": "short reason"}}
        """,
        expected_output='JSON like {"score": 85, "reason": "..."}',
        agent=validation_agent,
    )
    crew = Crew(agents=[validation_agent], tasks=[task], process=Process.sequential, verbose=False)
    return parse_score(str(crew.kickoff()))


def agent2_web_answer(question):
    print("[BRAIN]   running Agent 2 (web research) crew...")
    task = Task(
        description=f"""
        The knowledge base could not confidently answer this question:
        {question}

        Use the Web Search tool to research it, then write a short, correct answer.
        """,
        expected_output="A short web-grounded answer.",
        agent=web_agent,
    )
    crew = Crew(agents=[web_agent], tasks=[task], process=Process.sequential, verbose=False)
    return str(crew.kickoff())


def agent3_final_reply(sender, question, validated_answer):
    print("[BRAIN]   running Agent 3 (response writer) crew...")
    task = Task(
        description=f"""
        Write the final email reply to the customer.

        Customer email : {sender}
        Their question  : {question}
        Answer to use   : {validated_answer}

        Make it warm, friendly and personalized. Keep it short and clear.
        Start with a greeting and end with a polite sign-off from "BrightMart Support".
        """,
        expected_output="A finished email reply, ready to send.",
        agent=response_agent,
    )
    crew = Crew(agents=[response_agent], tasks=[task], process=Process.sequential, verbose=False)
    return str(crew.kickoff())


# ---- 7. THE FULL FLOW (steps 3 to 6 of the plan) ----
def answer_email(sender, subject, body):
    print("[BRAIN] ================================================")
    print(f"[BRAIN] answer_email() STARTED for sender: {sender}")
    print("[BRAIN] ================================================")
    start = time.time()                                  # SLA timer
    question = f"Subject: {subject}\n\n{body}".strip()

    # STEP 3: load this sender's memory
    print("[BRAIN] STEP 3: loading this sender's memory")
    history = load_memory(sender)
    memory_text = memory_to_text(history)
    print(f"[BRAIN]   found {len(history)} past exchange(s)")

    # STEP 4: Agent 1 (RAG) drafts an answer
    print("[BRAIN] STEP 4: Agent 1 drafts an answer from the knowledge base")
    draft, kb_context = agent1_draft_answer(question, memory_text)

    # STEP 5: Agent 2 validates the draft
    final_answer = draft
    source = "knowledge_base"
    if NOT_FOUND_SENTINEL in draft:
        # Agent 1 itself said the KB doesn't cover this - no point asking the
        # validator to score it, go straight to web search.
        print("[BRAIN] STEP 5: Agent 1 reported the KB does not cover this -> skipping straight to web search")
        score = 0
    else:
        print("[BRAIN] STEP 5: Agent 2 scores the draft answer (checked against KB context)")
        score = agent2_score(question, draft, kb_context)
        print(f"[BRAIN]   confidence score = {score}%  (need >= {CONFIDENCE_PASS}%)")

    # if the score is too low, Agent 2 does a web search (up to MAX_RETRIES)
    if score < CONFIDENCE_PASS:
        print(f"[BRAIN]   score too low -> Agent 2 will try web search (max {MAX_RETRIES}x)")
        attempt = 0
        while attempt < MAX_RETRIES:
            if time.time() - start > SLA_SOFT_LIMIT:     # SLA guard
                print("[BRAIN]   SLA guard hit (running out of time) -> stop looping")
                break
            attempt = attempt + 1
            print(f"[BRAIN]   web search attempt {attempt}")
            web_answer = agent2_web_answer(question)
            web_score = agent2_score(question, web_answer)
            print(f"[BRAIN]   web answer score = {web_score}%")
            if web_score >= CONFIDENCE_PASS:
                final_answer = web_answer
                score = web_score
                source = "web_search"
                print("[BRAIN]   web answer accepted")
                break

    # STEP 6: build the final reply
    print("[BRAIN] STEP 6: building the final reply")
    if score < CONFIDENCE_PASS:
        print("[BRAIN]   still below threshold -> sending polite fallback (flag for human)")
        reply = (
            "Hello,\n\nThank you for contacting BrightMart. We are looking into your "
            "question and a team member will get back to you shortly.\n\n"
            "Warm regards,\nBrightMart Support"
        )
        source = "fallback_human"
    else:
        print(f"[BRAIN]   Agent 3 writes the reply (source = {source})")
        reply = agent3_final_reply(sender, question, final_answer)

    elapsed = round(time.time() - start, 1)

    # update memory for next time
    print("[BRAIN]   saving this exchange to memory")
    save_memory(sender, question, reply)

    print(f"[BRAIN] answer_email() DONE in {elapsed}s (source={source}, score={score}%)")
    print("[BRAIN] >>> returning the result back to the caller (approach1)\n")

    # return everything the caller (approach 1 or 2) needs
    return {
        "sender": sender,
        "subject": subject,
        "reply": reply,
        "confidence": score,
        "source": source,
        "elapsed_seconds": elapsed,
    }
