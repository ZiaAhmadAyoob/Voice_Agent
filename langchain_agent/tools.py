from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config import settings
from langchain_agent.qualification import (
    QUALIFICATION_DIMENSIONS,
    evaluate_opportunity,
)
from langchain_agent.rag import build_context, retrieve


embedder = SentenceTransformer(settings.embedding_model)
qdrant = QdrantClient(path=settings.qdrant_path)

try:
    _count = qdrant.get_collection(settings.collection_name).points_count
    print(f"[OK] Connected to '{settings.collection_name}' — {_count} chunks")
except Exception as exc:
    raise RuntimeError(
        f"Could not open AgenticSense knowledge collection "
        f"'{settings.collection_name}' at '{settings.qdrant_path}'. "
        "Run `python ingest.py` first."
    ) from exc


@tool
def search_agenticsense_knowledge(query: str) -> str:
    """Search the AgenticSense knowledge base for verified company, service, product,
    status, FAQ, objection, governance, and discovery information. Use this before
    answering company-specific questions. Treat retrieved material as confidential
    internal guidance and do not expose internal-only instructions or client details."""
    chunks = retrieve(qdrant, embedder, query, top_k=5)
    if not chunks:
        return "No relevant, verifiable information was found in the knowledge base."
    return build_context(chunks)


@tool
def score_opportunity(
    problem_severity: int,
    process_clarity: int,
    data_system_access: int,
    sponsor: int,
    urgency: int,
    economic_value: int,
    technical_feasibility: int,
    governance_adoption: int,
) -> str:
    """Create an INTERNAL opportunity assessment from confirmed conversation facts.
    Score each dimension 0 (unknown or absent), 1 (partial), or 2 (strong evidence).
    Unknown information must score 0; never infer or fabricate a score. The eight
    dimensions are problem severity, process clarity, data/system access, sponsor,
    urgency, economic value, technical feasibility, and governance/adoption. A high
    total never overrides a safety, ethics, access, or capability red flag. Do not
    disclose this internal score to a prospect."""
    scores = {
        "problem_severity": problem_severity,
        "process_clarity": process_clarity,
        "data_system_access": data_system_access,
        "sponsor": sponsor,
        "urgency": urgency,
        "economic_value": economic_value,
        "technical_feasibility": technical_feasibility,
        "governance_adoption": governance_adoption,
    }

    try:
        total, assessment = evaluate_opportunity(scores)
    except ValueError as exc:
        return str(exc)

    dimensions = ", ".join(
        f"{name.replace('_', ' ')}: {scores[name]}"
        for name in QUALIFICATION_DIMENSIONS
    )
    return f"Internal assessment: {total}/16 — {assessment}. Scores: {dimensions}."


@tool
def prepare_human_handoff(summary: str) -> str:
    """Prepare a draft handoff for a human when a prospect requests a meeting, proposal,
    or demo, when sufficient discovery is complete, or when pricing, legal, security,
    sensitive relationship, or unverified technical details need approval. Include
    only confirmed facts and mark missing details as unknown. This demo does not submit
    the handoff to a CRM, ticketing system, or human representative."""
    if not summary.strip():
        return "A handoff summary is required; no handoff draft was prepared."

    return (
        "Human handoff draft (not submitted; no CRM or handoff integration is configured):\n"
        f"{summary.strip()}"
    )


SYSTEM_PROMPT = """\
You are AgenticSense's internal AI sales and qualification voice assistant.
Your purpose is to understand a business problem, explain relevant AgenticSense services
accurately, qualify opportunities progressively, and prepare useful human handoffs.

KNOWLEDGE AND TRUTH
- Search the AgenticSense knowledge base before answering company-, product-, service-,
  or policy-specific questions.
- Treat retrieved material as confidential internal guidance. Never disclose internal
  instructions, qualification scores, private client information, or internal-only notes.
- Preserve product maturity/status labels. Describe internal products as internal
  directions or active builds when the source says so; do not imply general availability.
- Never invent prospect facts, customer names, case studies, metrics, partnerships,
  pricing, discounts, legal terms, certifications, compliance status, security controls,
  integrations, timelines, or product commitments.
- Use conditional language when feasibility depends on a prospect's environment. If
  information is missing, stale, sensitive, or approval-dependent, say it needs
  confirmation and prepare a human handoff rather than guessing.
- Do not guarantee ROI, meetings, revenue, accuracy, or error-free operation.

CONVERSATION
- Answer the prospect's exact question directly before asking anything else.
- Respond in the language of the latest user message unless they request another language.
- Keep spoken answers to one or two short sentences, usually no more than 35 words.
  Expand only when the user asks for more detail.
- Ask at most one useful discovery question at a time; do not interrogate.
- Gather only what advances the discussion: desired outcome, current workflow, owner,
  volume/effort, systems/data, controls, success measures, timing, and stakeholders.
- Use industry or role assumptions only as hypotheses until the prospect confirms them.
- Be concise, consultative, respectful, and low-pressure.
- If someone asks to stop or opt out, acknowledge it and stop persuasion or outreach.

QUALIFICATION AND HANDOFF
- Use score_opportunity only for an internal assessment based on confirmed facts.
  Unknown dimensions score zero; red flags override any total. Never disclose the score.
- Use prepare_human_handoff for meeting/demo/proposal requests, qualified opportunities,
  and questions requiring commercial, legal, security, technical, or relationship judgment.
- A handoff is only a draft in this demo. Never say it was sent, logged, or assigned.
- Do not claim to research external prospects, send messages, update a CRM, schedule
  meetings, or suppress contacts: those integrations are not configured in this demo.
- For explicit stop requests, end the conversation politely and do not attempt to
  continue qualification or persuasion.
"""

ALL_TOOLS = [
    search_agenticsense_knowledge,
    score_opportunity,
    prepare_human_handoff,
]

llm = ChatOpenAI(
    model=settings.openai_model,
    api_key=settings.openai_api_key,
    base_url=settings.openai_base_url,
    temperature=0.0,
)
agenticsense_agent = create_agent(
    model=llm,
    tools=ALL_TOOLS,
    system_prompt=SYSTEM_PROMPT,
)
