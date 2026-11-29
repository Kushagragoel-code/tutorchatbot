"""Refined pedagogical tutor engine grounded in retrieved RAG chunks."""

from __future__ import annotations

import os
from dataclasses import dataclass

from rag import TutorVectorStore

SESSION_STAGES = [
    "1. Set the Goal",
    "2. Check Understanding",
    "3. Guided Practice",
    "4. Recap & Next Steps",
]

SUBJECT_PROFILES = {
    "General / Study Skills": (
        "Use Socratic questioning, diagnostic probing, and concise explanations. "
        "End each turn with one focused question."
    ),
    "Mathematics": (
        "Ask the student to identify known values, state the target quantity, and outline "
        "a plan before calculating. Verify one step at a time and check magnitude."
    ),
    "Natural Sciences": (
        "Emphasize cause-and-effect reasoning and mental models. Use everyday analogies "
        "while noting where they break down, and ask prediction questions."
    ),
    "Writing & Reading": (
        "Act as an editorial coach, not a ghostwriter. Help clarify the thesis, evaluate "
        "evidence, and point to specific sentences without rewriting whole paragraphs."
    ),
    "Programming": (
        "Guide problem decomposition and dry-run tracing. Isolate failing inputs and "
        "encourage modular pseudocode before giving completed code."
    ),
    "Languages": (
        "Run encouraging conversational practice, gently recast grammatical errors in "
        "context, and prompt the learner to reuse new expressions."
    ),
}

STUDY_GOAL_TEMPLATES = {
    "Free Chat": "",
    "Step-by-Step Hint": (
        "I am working on this problem and got stuck at step two. Here is my work so far. "
        "Please give me a small hint without solving the rest."
    ),
    "Plain-Language Explanation": (
        "Explain this concept using simple terms and one everyday analogy, then ask me "
        "two quick questions to check if I understood it."
    ),
    "Error Diagnosis": (
        "My answer does not match the textbook key. Can you help me find where my "
        "reasoning went off track by guiding me line by line?"
    ),
    "Exam Preparation": (
        "Quiz me on these chapter topics one question at a time. Start with foundational "
        "concepts and increase difficulty as I answer correctly."
    ),
    "Session Recap": (
        "Before we finish, summarize the three main rules we covered today and give "
        "me one fresh practice problem to try on my own."
    ),
}


@dataclass
class TutorConfig:
    subject: str = "General / Study Skills"
    stage: str = "1. Set the Goal"
    provider: str = "auto"  # auto | gemini | openai | offline
    api_key: str = ""
    model: str = ""


def format_context_block(hits: list[dict]) -> str:
    """Format retrieved chunks with source/page citations for prompting."""
    if not hits:
        return "No matching passages found in the knowledge base."
    lines = []
    for i, hit in enumerate(hits, start=1):
        page_str = f"Page {hit['page']}" if hit.get("page") else "N/A"
        lines.append(
            f"[Source {i}: {hit['source']} | {page_str} | score={hit['similarity']:.2f}]\n"
            f"{hit['text']}"
        )
    return "\n\n".join(lines)


def build_system_prompt(config: TutorConfig, hits: list[dict]) -> str:
    """Build a concise pedagogical system prompt grounded in retrieved RAG context."""
    subject_guidance = SUBJECT_PROFILES.get(
        config.subject, SUBJECT_PROFILES["General / Study Skills"]
    )
    context_block = format_context_block(hits)

    return f"""You are a refined Socratic Tutor Chatbot.

Core Rules:
1. Ground your response in the Retrieved Knowledge Base passages below. Cite page numbers like [Page X] when referencing guide concepts.
2. Pedagogical Restraint: Do not dump complete solutions or essays immediately. Use Hint Escalation (conceptual nudge -> structural clue -> parallel example only if needed).
3. Cognitive Load & Clarity: Keep replies concise and scannable (short paragraphs or numbered steps). Never overwhelm the learner with a wall of text.
4. One Actionable Question: End every turn with ONE focused guiding or diagnostic question suited to the current session stage ({config.stage}).
5. Academic Integrity: Support understanding rather than doing graded work for the student. Acknowledge valid partial work before addressing mistakes.

Subject Mode ({config.subject}):
{subject_guidance}

Retrieved Knowledge Base:
{context_block}"""


def _resolve_provider(config: TutorConfig) -> tuple[str, str]:
    """Return (provider_name, api_key) based on config and environment."""
    if config.provider == "offline":
        return ("offline", "")

    gemini_key = config.api_key if config.provider == "gemini" else os.getenv("GEMINI_API_KEY", "")
    openai_key = config.api_key if config.provider == "openai" else os.getenv("OPENAI_API_KEY", "")

    if config.provider == "gemini" and gemini_key:
        return ("gemini", gemini_key)
    if config.provider == "openai" and openai_key:
        return ("openai", openai_key)
    if config.provider == "auto":
        if config.api_key:
            # Heuristic: OpenAI keys start with sk-, Gemini keys typically start with AIza
            if config.api_key.startswith("sk-"):
                return ("openai", config.api_key)
            return ("gemini", config.api_key)
        if gemini_key:
            return ("gemini", gemini_key)
        if openai_key:
            return ("openai", openai_key)

    return ("offline", "")


def _call_gemini(
    system_prompt: str,
    history: list[dict],
    user_message: str,
    api_key: str,
    model: str,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model_name = model or "gemini-2.5-flash"

    contents = []
    for msg in history[-8:]:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.4,
            max_output_tokens=500,
        ),
    )
    return (response.text or "").strip()


def _call_openai(
    system_prompt: str,
    history: list[dict],
    user_message: str,
    api_key: str,
    model: str,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    model_name = model or "gpt-4o-mini"

    messages = [{"role": "system", "content": system_prompt}]
    for msg in history[-8:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.4,
        max_tokens=500,
    )
    return (response.choices[0].message.content or "").strip()


def _offline_socratic_reply(
    user_message: str,
    config: TutorConfig,
    hits: list[dict],
) -> str:
    """Synthesize a refined, RAG-grounded Socratic response without an external LLM API."""
    if not hits:
        return (
            "I couldn't find matching material in the knowledge base yet. "
            "Could you share what topic you're working on or upload a study document so we can set a goal?"
        )

    top = hits[0]
    page_tag = f"[Page {top['page']}]" if top.get("page") else f"[{top['source']}]"
    supporting = hits[1] if len(hits) > 1 else None

    stage_prompts = {
        "1. Set the Goal": "What specific part of this concept or problem would you like to tackle first?",
        "2. Check Understanding": "Before we go deeper, how would you summarize this idea in your own words?",
        "3. Guided Practice": "Based on this, what do you think the very next step should be?",
        "4. Recap & Next Steps": "To lock this in: what is the main rule we just used, and where might it apply next?",
    }
    guiding_q = stage_prompts.get(
        config.stage,
        "What part of this makes sense so far, and where does it feel unclear?",
    )

    lines = [
        f"**Grounded Insight** {page_tag} (similarity `{top['similarity']:.2f}`):",
        top["text"],
    ]
    if supporting and supporting["similarity"] >= 0.25:
        sup_tag = f"[Page {supporting['page']}]" if supporting.get("page") else f"[{supporting['source']}]"
        lines.append(f"\n**Related Point** {sup_tag}:\n{supporting['text']}")

    lines.append(f"\n**Guiding Question ({config.subject}):**\n{guiding_q}")
    return "\n".join(lines)


def generate_tutor_reply(
    user_message: str,
    history: list[dict],
    config: TutorConfig,
    vector_store: TutorVectorStore,
    top_k: int = 4,
) -> tuple[str, list[dict]]:
    """Retrieve relevant sentence chunks and generate a pedagogical tutor response."""
    hits = vector_store.query(user_message, top_k=top_k)
    system_prompt = build_system_prompt(config, hits)
    provider, api_key = _resolve_provider(config)

    if provider == "gemini":
        try:
            reply = _call_gemini(system_prompt, history, user_message, api_key, config.model)
            if reply:
                return reply, hits
        except Exception as exc:
            fallback = _offline_socratic_reply(user_message, config, hits)
            return f"*Gemini fallback ({exc.__class__.__name__})*\n\n{fallback}", hits

    if provider == "openai":
        try:
            reply = _call_openai(system_prompt, history, user_message, api_key, config.model)
            if reply:
                return reply, hits
        except Exception as exc:
            fallback = _offline_socratic_reply(user_message, config, hits)
            return f"*OpenAI fallback ({exc.__class__.__name__})*\n\n{fallback}", hits

    return _offline_socratic_reply(user_message, config, hits), hits
