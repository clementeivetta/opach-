import json
import os
import time
from pathlib import Path
from typing import Literal

import requests
from firecrawl import Firecrawl
from google import genai
from pydantic import BaseModel, Field

# --- Configuration ---
SEEN_FILE = Path("seen_urls.json")
MIN_SCORE_TO_NOTIFY = 7
MAX_RESULTS_PER_QUERY = 5

# Your profile context used by the LLM to judge eligibility and fit
CANDIDATE_PROFILE = """
- Name: Clemente Ivetta (Córdoba, Argentina)
- Citizenship: Argentine AND Italian (EU Citizen — no visa sponsorship needed in EU/EEA)
- Education: Licenciatura in Computer Science (5-year degree), FAMAF-UNC.
  - Progress: 71.43% complete (eligible for undergrad research internships AND Master's-level visiting thesis stays)
  - GPA: 9.53 / 10
- Experience & Credentials:
  - CMMRS 2026 Scholar (Max Planck Institute for Software Systems, Germany)
  - AI & Robotics Scholar (Fulgor Foundation)
  - Teaching Assistant: Intro to Logic & Computation, Discrete Mathematics II
- Broad Interests:
  1. AI & Machine Learning
  2. AI in Neurology / Computational Neuroscience / NeuroAI
  3. Consciousness Research (computational, mathematical, or cognitive/AI models)
  4. Computer Vision
  5. Mathematics (Discrete Math, Logic & Foundations, Algorithms, Theoretical CS)
- Hard Requirement: PRIORITIZE FUNDED opportunities (paid internships, stipends, scholarships,
  or funded visiting thesis/summer school programs). Strongly penalize self-funded or tuition-only programs.
"""

# Targeted 2027 queries across your five interest areas
SEARCH_QUERIES = [
    # AI & Computer Vision (Europe + Global Funded)
    'funded research internship "computer vision" OR "artificial intelligence" 2027 stipend Europe',
    'visiting student OR thesis fellowship "machine learning" OR "computer vision" 2027 funded',
    # NeuroAI & AI in Neurology
    'funded internship OR fellowship "computational neuroscience" OR "NeuroAI" OR "AI" neurology 2027',
    'summer school OR research program "neuroscience" "machine learning" 2027 scholarship OR funded',
    # Consciousness Research
    'fellowship OR internship OR "summer school" "consciousness" computational OR AI OR neuroscience 2027 funded',
    'visiting student OR research program "consciousness science" OR "cognitive science" 2027 stipend OR grant',
    # Math, Logic & Theoretical CS
    'funded summer research program OR internship "discrete mathematics" OR "logic" OR "theoretical computer science" 2027 Europe',
    # High-signal European institutes
    'site:mpi-sws.org OR site:is.mpg.de OR site:eth.ch OR site:epfl.ch OR site:ista.ac.at internship OR fellowship 2027',
]


class OpportunityEvaluation(BaseModel):
    is_relevant_opportunity: bool = Field(
        description="True only if this is a real, open/upcoming internship, thesis stay, fellowship, or research program."
    )
    title: str
    organization: str
    location: str
    category: Literal["internship", "thesis", "research_school", "fellowship", "other"]
    interest_track: list[str] = Field(
        description="Matching tracks from: AI, NeuroAI/Neurology, Consciousness, Computer Vision, Math/Logic"
    )
    funding_status: Literal[
        "fully_funded", "paid_or_stipend", "partially_funded", "unfunded", "unclear"
    ]
    funding_details: str = Field(
        description="Specific mention of stipend, salary, travel grant, or tuition waiver."
    )
    eligibility_status: Literal["eligible", "likely_eligible", "ineligible", "unclear"]
    eligibility_note: str = Field(
        description="1 sentence noting EU citizenship advantage or degree-level fit."
    )
    deadline: str = Field(description="Application deadline or 'Rolling / Not specified'")
    match_score: int = Field(
        ge=1,
        le=10,
        description="1-10 fit score. Cap at 4 if unfunded/tuition-only or deadline has clearly passed (before Dec 2026).",
    )
    fit_summary: str = Field(description="2 concise sentences on why this fits Clemente.")


def load_seen_urls() -> set[str]:
    if not SEEN_FILE.exists():
        return set()
    content = SEEN_FILE.read_text(encoding="utf-8").strip()
    if not content:
        return set()
    return set(json.loads(content))


def save_seen_urls(urls: set[str]) -> None:
    SEEN_FILE.write_text(
        json.dumps(sorted(urls), indent=2), encoding="utf-8"
    )


def evaluate_page(client: genai.Client, url: str, markdown: str) -> OpportunityEvaluation:
    prompt = f"""You are an academic & research career scout evaluating a webpage for a candidate.
Today's date is December 2026 (looking for 2027 opportunities).

CANDIDATE PROFILE:
{CANDIDATE_PROFILE}

WEBPAGE URL: {url}
WEBPAGE CONTENT (truncated):
{markdown[:14000]}

Evaluate strictly. If the page is just a blog post, news article, expired 2025/2026 call, or requires paying tuition with no funding, set match_score <= 4."""

    interaction = client.interactions.create(
        model="gemini-4-hydrogen",
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": OpportunityEvaluation.model_json_schema(),
        },
    )
    return OpportunityEvaluation.model_validate_json(interaction.output_text)


def send_telegram(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("\n--- [No Telegram credentials set; printing match] ---\n" + message)
        return

    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=15,
    )
    resp.raise_for_status()


def format_alert(ev: OpportunityEvaluation, url: str) -> str:
    tracks = ", ".join(ev.interest_track)
    return (
        f"<b>[{ev.match_score}/10] {ev.title}</b>\n"
        f"🏛 {ev.organization} ({ev.location})\n"
        f"🎯 {ev.category.replace('_', ' ').title()} | {tracks}\n"
        f"💰 <b>Funding:</b> {ev.funding_status.replace('_', ' ')} — {ev.funding_details}\n"
        f"📅 <b>Deadline:</b> {ev.deadline}\n"
        f"✅ <b>Eligibility:</b> {ev.eligibility_status} ({ev.eligibility_note})\n\n"
        f"{ev.fit_summary}\n\n"
        f"🔗 {url}"
    )

def main() -> None:
    print("Starting Opportunity Hunter...", flush=True)
    firecrawl = Firecrawl(api_key=os.environ["FIRECRAWL_API_KEY"])
    gemini = genai.Client()

    seen_urls = load_seen_urls()
    print(f"Loaded {len(seen_urls)} previously seen URLs.", flush=True)
    candidate_urls: list[str] = []

    # 1. Discover URLs (with explicit 20s timeout per query)
    for idx, query in enumerate(SEARCH_QUERIES, 1):
        print(f"[Search {idx}/{len(SEARCH_QUERIES)}] {query[:60]}...", flush=True)
        try:
            results = firecrawl.search(
                query,
                limit=MAX_RESULTS_PER_QUERY,
                timeout=20000,
            )
            found = results.web or []
            print(f"  -> Returned {len(found)} results", flush=True)
            for item in found:
                url = getattr(item, "url", None)
                if url and url not in seen_urls and url not in candidate_urls:
                    candidate_urls.append(url)
        except Exception as e:
            print(f"  [Search error] {e}", flush=True)
        time.sleep(2)

    print(f"Found {len(candidate_urls)} new URLs. Processing up to 10 this run.", flush=True)

    # 2. Scrape & score up to 10 unseen URLs
    matches_sent = 0
    try:
        for i, url in enumerate(candidate_urls[:10], 1):
            print(f"[Scrape {i}/10] {url}", flush=True)
            seen_urls.add(url)
            try:
                scraped = firecrawl.scrape(url, formats=["markdown"], timeout=20000)
                markdown = getattr(scraped, "markdown", None)
                if not markdown or len(markdown) < 200:
                    print("  -> Skipped (empty/short page)", flush=True)
                    continue

                ev = evaluate_page(gemini, url, markdown)
                print(f"  -> Scored {ev.match_score}/10 | {ev.funding_status}", flush=True)

                if (
                    ev.is_relevant_opportunity
                    and ev.match_score >= MIN_SCORE_TO_NOTIFY
                    and ev.funding_status != "unfunded"
                ):
                    send_telegram(format_alert(ev, url))
                    matches_sent += 1
                time.sleep(6)  # Stays under Firecrawl's 10 req/min free limit
            except Exception as e:
                print(f"  [Process error] {e}", flush=True)
    finally:
        save_seen_urls(seen_urls)
        print(f"Done. Sent {matches_sent} alerts. Total tracked URLs: {len(seen_urls)}.", flush=True)

if __name__ == "__main__":
    main()