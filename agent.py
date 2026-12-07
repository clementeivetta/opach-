import json
import os
import time
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin

import requests
from firecrawl import Firecrawl
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# --- Configuration ---
SEEN_FILE = Path("seen_urls.json")
REPORTS_DIR = Path("reports")
MIN_SCORE_TO_NOTIFY = 7
MAX_RESULTS_PER_QUERY = 3
MAX_SCRAPES_PER_RUN = 14  # Includes 2nd-hop deep dives
MODEL_NAME = "gemini-3.5-flash-lite"
BLOCKED_DOMAINS = ("facebook.com", "instagram.com", "linkedin.com", "x.com", "twitter.com")


CANDIDATE_PROFILE = """
- Name: Clemente Ivetta (Córdoba, Argentina)
- Citizenship: Argentine AND Italian (EU Citizen — no visa sponsorship needed in EU/EEA)
- Education:
  - Licenciatura in Computer Science (5-year degree), FAMAF-UNC | 71.43% complete | GPA: 9.53 / 10
  - Associate Degree in Graphic Design (La Metro, 2020–2023)
- Credentials & Experience:
  - CMMRS 2026 Scholar (Max Planck Institute for Software Systems, Germany)
  - AI & Robotics Scholar (Fundación Fulgor, Córdoba)
  - International Workshop MISSION@FAMAF (EU-funded space system models)
  - Teaching Assistant: Intro to Logic & Computation, Discrete Mathematics II (FAMAF-UNC)
  - Skills: Python, Haskell, C, JavaScript/ReactJS, SQL, Bash; Research on Matching Algorithms & Network Flow.
- Core Interests: AI/ML, AI in Neurology / NeuroAI, Consciousness, Computer Vision, Math/Logic.
- Open to Unexpected Adjacent Fields: Neuroaesthetics, AI Safety / Mechanistic Interpretability,
  Connectomics (Graph Theory + Brain), Space AI / Formal Verification (ESA/CONAE/INVAP),
  Scientific Visualization / HCI, Computational Cognitive Science.
- Goal: Deep research for a great THESIS PROJECT (Argentina or worldwide) or funded internship/fellowship.
"""


class DeepQueryPlan(BaseModel):
    argentina_queries: list[str] = Field(
        description="3 Spanish queries for thesis projects, CONICET/CIN grants, or AI/Neuro/Math labs in Argentina."
    )
    global_core_queries: list[str] = Field(
        description="3 English queries for funded 2027 thesis stays, internships, or fellowships in AI, NeuroAI, Consciousness, CV, or Math."
    )
    wildcard_queries: list[str] = Field(
        description="3 creative queries (mix of EN/ES) exploring UNEXPECTED adjacent fields where Clemente's unique CV (Graphic Design + Logic/Haskell + Space + CS + Neuro) is a rare fit."
    )
    wildcard_rationale: str = Field(
        description="1 sentence explaining which unexpected fields this run is exploring."
    )


class OpportunityEvaluation(BaseModel):
    is_relevant_opportunity: bool
    title: str
    organization: str
    location: str
    category: Literal["thesis", "internship", "research_school", "fellowship", "lab_call", "other"]
    is_unexpected_field: bool = Field(
        description="True if this is outside standard CS/ML/NeuroAI (e.g., Neuroaesthetics, Space AI, AI Safety, HCI, Connectomics)."
    )
    field_label: str = Field(description="Short field name, e.g. 'Connectomics' or 'NeuroAI'.")
    funding_status: Literal[
        "fully_funded", "paid_or_stipend", "partially_funded", "unfunded", "tuition_required", "unclear"
    ]
    funding_details: str
    eligibility_status: Literal["eligible", "likely_eligible", "ineligible", "unclear"]
    eligibility_note: str
    deadline: str
    match_score: int = Field(ge=1, le=10)
    fit_summary: str = Field(description="2 sentences on why Clemente's specific CV fits this.")
    actionable_next_step: str = Field(
        description="Concrete next step, e.g., 'Email Prof. X about a 2027 Trabajo Especial' or 'Apply via portal'."
    )
    promising_sub_links: list[str] = Field(
        default_factory=list,
        description="Up to 2 relative or absolute URLs found on this page that likely lead to open thesis topics, positions, or funding details (leave empty if this page already has full details).",
    )


def load_seen_urls() -> set[str]:
    if not SEEN_FILE.exists():
        return set()
    content = SEEN_FILE.read_text(encoding="utf-8").strip()
    return set(json.loads(content)) if content else set()


def save_seen_urls(urls: set[str]) -> None:
    SEEN_FILE.write_text(json.dumps(sorted(urls), indent=2), encoding="utf-8")


def plan_queries(client: genai.Client) -> DeepQueryPlan:
    prompt = f"""You are a creative academic career strategist planning a deep research sweep (Date: Dec 2026, targeting 2027).
CANDIDATE PROFILE:
{CANDIDATE_PROFILE}

Generate 9 clean, high-signal search queries:
- 3 for Argentina (Spanish: tesis de grado, trabajo especial, becas CIN/CONICET, FAMAF, INIMEC, ICC-UBA, INVAP, CONAE, UTDT, sinc(i)).
- 3 for Global/Europe core interests (funded thesis stays, internships, NeuroAI, consciousness, CV, math).
- 3 WILDCARD queries exploring unexpected interdisciplinary fields where Clemente's rare mix (Graphic Design + Logic/Haskell + Space Systems + Network Flow + CS) gives him an unfair advantage."""

    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DeepQueryPlan,
            temperature=0.8,  # Encourages fresh wildcard angles across runs
        ),
    )
    return DeepQueryPlan.model_validate_json(resp.text)

def evaluate_page(
    client: genai.Client, url: str, markdown: str, pool_tag: str
) -> OpportunityEvaluation:
    prompt = f"""Evaluate this webpage as a deep-research career scout. Today is Dec 2026 (targeting 2027).
Pool: {pool_tag}

CANDIDATE PROFILE:
{CANDIDATE_PROFILE}

URL: {url}
CONTENT (truncated):
{markdown[:14000]}

Rules:
- Score 1-10. Great thesis topics or open lab calls (especially in Argentina) can score 7-9 even if funding is unclear/unfunded.
- Give +1 boost for funded opportunities and +1 if an unexpected field is a genuinely strong fit for his unique CV.
- Cap at 4 if expired (before Dec 2026), news-only with no way to apply/contact, or tuition-only.
- If this is a general lab/department page, extract up to 2 promising_sub_links (e.g. open positions, thesis topics, join us)."""

    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=OpportunityEvaluation,
                ),
            )
            return OpportunityEvaluation.model_validate_json(resp.text)
        except Exception as e:
            if "503" in str(e) and attempt < 2:
                wait_s = 5 * (attempt + 1)
                print(f"  [Gemini 503] Retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise

def send_telegram(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("\n--- [MATCH] ---\n" + message, flush=True)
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


def format_alert(ev: OpportunityEvaluation, url: str, pool_tag: str) -> str:
    wildcard_badge = "✨ <b>UNEXPECTED FIT</b> | " if ev.is_unexpected_field else ""
    return (
        f"{pool_tag} | {wildcard_badge}<b>[{ev.match_score}/10] {ev.title}</b>\n"
        f"🏛 {ev.organization} ({ev.location})\n"
        f"🎯 {ev.category.replace('_', ' ').title()} · {ev.field_label}\n"
        f"💰 <b>Funding:</b> {ev.funding_status.replace('_', ' ')} — {ev.funding_details}\n"
        f"📅 <b>Deadline:</b> {ev.deadline}\n"
        f"🧭 <b>Next step:</b> {ev.actionable_next_step}\n\n"
        f"{ev.fit_summary}\n\n"
        f"🔗 {url}"
    )


def should_notify(ev: OpportunityEvaluation) -> bool:
    if not ev.is_relevant_opportunity or ev.match_score < MIN_SCORE_TO_NOTIFY:
        return False
    if ev.funding_status == "tuition_required":
        return False
    if ev.category in ("thesis", "lab_call"):
        return True
    return ev.funding_status != "unfunded" or ev.match_score >= 9


def write_report(
    plan: DeepQueryPlan, findings: list[tuple[OpportunityEvaluation, str, str]]
) -> None:
    if not findings:
        return
    REPORTS_DIR.mkdir(exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
    report_path = REPORTS_DIR / f"deep_research_{date_str}.md"

    lines = [
        f"# Deep Research Dossier — {date_str} UTC\n",
        f"**Wildcard Angle This Run:** {plan.wildcard_rationale}\n",
        "---\n",
    ]
    for ev, url, pool_tag in sorted(findings, key=lambda x: x[0].match_score, reverse=True):
        badge = " *(Unexpected Field)*" if ev.is_unexpected_field else ""
        lines.extend([
            f"## [{ev.match_score}/10] {ev.title}{badge}",
            f"- **Pool:** {pool_tag} | **Field:** {ev.field_label} | **Type:** {ev.category}",
            f"- **Organization:** {ev.organization} ({ev.location})",
            f"- **Funding:** `{ev.funding_status}` — {ev.funding_details}",
            f"- **Deadline:** {ev.deadline} | **Eligibility:** {ev.eligibility_status} ({ev.eligibility_note})",
            f"- **Why it fits:** {ev.fit_summary}",
            f"- **Next step:** {ev.actionable_next_step}",
            f"- **Link:** {url}\n",
        ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved deep research report to {report_path}", flush=True)


def search_pool(
    firecrawl: Firecrawl, queries: list[str], seen_urls: set[str], label: str
) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    local_seen: set[str] = set()
    for idx, q in enumerate(queries, 1):
        print(f"[{label} {idx}/{len(queries)}] {q[:65]}...", flush=True)
        try:
            res = firecrawl.search(q, limit=MAX_RESULTS_PER_QUERY, timeout=20000)
            for item in res.web or []:
                url = getattr(item, "url", None)
                if url and url not in seen_urls and url not in local_seen:
                    local_seen.add(url)
                    found.append((url, label))
        except Exception as e:
            print(f"  [Search error] {e}", flush=True)
        time.sleep(2)
    return found


def main() -> None:
    print("Starting Deep Research Opportunity Agent...", flush=True)
    firecrawl = Firecrawl(api_key=os.environ["FIRECRAWL_API_KEY"])
    gemini = genai.Client()
    seen_urls = load_seen_urls()

    # 1. Plan dynamic queries (Core + Argentina + Wildcard)
    plan = plan_queries(gemini)
    print(f"Wildcard theme: {plan.wildcard_rationale}", flush=True)

    ar_urls = search_pool(firecrawl, plan.argentina_queries, seen_urls, "🇦🇷 Argentina")
    gl_urls = search_pool(firecrawl, plan.global_core_queries, seen_urls, "🌍 Global")
    wc_urls = search_pool(firecrawl, plan.wildcard_queries, seen_urls, "✨ Wildcard")

    # Interleave all 3 pools evenly
    queue: list[tuple[str, str, int]] = []  # (url, pool_tag, depth)
    queued: set[str] = set()
    for triple in zip_longest(ar_urls, gl_urls, wc_urls):
        for entry in triple:
            if entry and entry[0] not in queued:
                queued.add(entry[0])
                queue.append((entry[0], entry[1], 1))

    print(f"Queued {len(queue)} new URLs. Deep-scraping up to {MAX_SCRAPES_PER_RUN}...", flush=True)

    findings: list[tuple[OpportunityEvaluation, str, str]] = []
    scrapes_done = 0
    try:
        while queue and scrapes_done < MAX_SCRAPES_PER_RUN:
            url, pool_tag, depth = queue.pop(0)
            if url in seen_urls:
                continue
            
            if any(d in url.lower() for d in BLOCKED_DOMAINS):
                seen_urls.add(url)
                print(f"[Skipped blocked domain] {url}", flush=True)
                continue
            

            scrapes_done += 1
            print(f"[{scrapes_done}/{MAX_SCRAPES_PER_RUN}] (depth {depth}) {pool_tag} | {url}", flush=True)

            try:
                
                scraped = firecrawl.scrape(url, formats=["markdown"], timeout=20000)
                markdown = getattr(scraped, "markdown", None)
                if not markdown or len(markdown) < 200:
                    seen_urls.add(url)
                    continue

                ev = evaluate_page(gemini, url, markdown, pool_tag)
                seen_urls.add(url)
                print(
                    f"  -> {ev.match_score}/10 | {ev.field_label} | {ev.funding_status} | {ev.title}",
                    flush=True,
                )

                # 2-hop deep dive into promising sub-pages (only from depth 1)
                if depth == 1 and ev.promising_sub_links:
                    for sub in ev.promising_sub_links[:2]:
                        abs_url = urljoin(url, sub)
                        if abs_url not in seen_urls and abs_url not in queued:
                            queued.add(abs_url)
                            queue.insert(0, (abs_url, f"{pool_tag} ↳", 2))

                if should_notify(ev):
                    findings.append((ev, url, pool_tag))
                    send_telegram(format_alert(ev, url, pool_tag))

                time.sleep(6)
            except Exception as e:
                print(f"  [Process error] {e}", flush=True)
    finally:
        save_seen_urls(seen_urls)
        write_report(plan, findings)
        print(f"Done. Found {len(findings)} strong matches. Total seen: {len(seen_urls)}.", flush=True)


if __name__ == "__main__":
    main()