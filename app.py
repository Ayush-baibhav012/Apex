"""
Global Career Autopilot & Research System
Backend: Flask + Groq (Llama 3 70B) + DuckDuckGo + YouTube Transcript API
"""

import os
import json
import time
import hashlib
import logging
from datetime import datetime, timedelta
from functools import wraps

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# --- Lazy imports for optional heavy deps ---
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    from duckduckgo_search import DDGS
    DDG_AVAILABLE = True
except ImportError:
    DDG_AVAILABLE = False

try:
    from youtube_transcript_api import YouTubeTranscriptApi
    YT_AVAILABLE = True
except ImportError:
    YT_AVAILABLE = False

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VERSION = "v2"

app = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
CACHE_FILE = "daily_brain_cache.json"
CACHE_TTL_HOURS = 24  # "Daily Brain" — scan once per day

# Trust hierarchy weights for source scoring
SOURCE_WEIGHTS = {
    "ceo_statement": 0.95,
    "research_paper": 0.90,
    "official_report": 0.85,
    "tech_blog": 0.70,
    "news_article": 0.65,
    "tweet_viral": 0.30,
    "reddit_post": 0.25,
    "unknown": 0.40,
}

# Geopolitical risk zones (conflict probability 0–1)
GEO_RISK_ZONES = {
    "IL": {"risk": 0.85, "label": "Active Conflict Zone", "color": "#ff2d55"},
    "RU": {"risk": 0.80, "label": "Sanctioned / Conflict", "color": "#ff2d55"},
    "UA": {"risk": 0.75, "label": "Active Conflict Zone", "color": "#ff2d55"},
    "MM": {"risk": 0.70, "label": "Civil Instability", "color": "#ff6b35"},
    "PK": {"risk": 0.55, "label": "Elevated Risk", "color": "#ff6b35"},
    "CN": {"risk": 0.50, "label": "Geopolitical Tension", "color": "#ffd60a"},
    "US": {"risk": 0.15, "label": "Stable", "color": "#30d158"},
    "IN": {"risk": 0.20, "label": "Stable (Local Growth)", "color": "#30d158"},
    "DE": {"risk": 0.12, "label": "Stable", "color": "#30d158"},
    "SG": {"risk": 0.10, "label": "Very Stable", "color": "#30d158"},
    "CA": {"risk": 0.10, "label": "Very Stable", "color": "#30d158"},
    "GB": {"risk": 0.14, "label": "Stable", "color": "#30d158"},
}

# Career survival scores (AGI impact, 2025–2030 horizon)
CAREER_SURVIVAL = {
    "AI/ML Engineer": {"survival": 0.88, "trend": "rising", "note": "Builders of AGI — high demand"},
    "Prompt Engineer": {"survival": 0.45, "trend": "falling", "note": "Commoditized by better models"},
    "Data Entry / Manual QA": {"survival": 0.08, "trend": "dying", "note": "AGI replaces 90%+ by 2026"},
    "Full-Stack Developer": {"survival": 0.72, "trend": "stable", "note": "AI-augmented, not replaced"},
    "DevOps / Platform Eng": {"survival": 0.80, "trend": "rising", "note": "Infrastructure demand surge"},
    "Cybersecurity Engineer": {"survival": 0.85, "trend": "rising", "note": "AI creates attack surface"},
    "Blockchain Developer": {"survival": 0.38, "trend": "falling", "note": "Hype cycle ending, niche persists"},
    "Mobile Developer": {"survival": 0.65, "trend": "stable", "note": "AI copilots raise output per dev"},
    "UI/UX Designer": {"survival": 0.60, "trend": "stable", "note": "Generative AI threatens junior roles"},
    "Quantum Computing": {"survival": 0.78, "trend": "rising", "note": "5–10 yr horizon, early movers win"},
    "Cloud Architect": {"survival": 0.82, "trend": "rising", "note": "Multi-cloud complexity grows"},
    "Traditional IT Support": {"survival": 0.25, "trend": "dying", "note": "Agentic AI handles L1/L2 support"},
}


# ─────────────────────────────────────────────
# CACHE LAYER (Daily Brain)
# ─────────────────────────────────────────────
def load_cache():
    try:
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_cache(data):
    with open(CACHE_FILE, "w") as f:
        json.dump(data, f, indent=2)


def cache_key(query: str) -> str:
    return hashlib.md5(query.encode()).hexdigest()


def get_cached(key: str):
    cache = load_cache()
    entry = cache.get(key)
    if not entry:
        return None
    ts = datetime.fromisoformat(entry["timestamp"])
    if datetime.now() - ts > timedelta(hours=CACHE_TTL_HOURS):
        return None
    return entry["data"]


def set_cached(key: str, data):
    cache = load_cache()
    cache[key] = {"timestamp": datetime.now().isoformat(), "data": data}
    save_cache(cache)


# ─────────────────────────────────────────────
# GROQ LLM BRAIN
# ─────────────────────────────────────────────
def call_groq(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
    if not GROQ_AVAILABLE or not GROQ_API_KEY:
        return "[GROQ_UNAVAILABLE] Set GROQ_API_KEY env var and install groq package."
    
    client = Groq(api_key=GROQ_API_KEY)
    try:
        response = client.chat.completions.create(
            model="llama3-70b-8192",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=2048,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"Groq error: {e}")
        return f"[GROQ_ERROR] {str(e)}"


SYSTEM_PROMPT = """You are APEX — an Advanced Predictive Engine for Career X-ray.
You are brutally honest. You do not sugarcoat.
If a career is being killed by AGI, you say so clearly with data.
You think in probabilities, geopolitical vectors, and 3-month sprint cycles.
You prioritize: CEO statements > Research Papers > Official Reports > News > Tweets.
You always triangulate: a claim needs 2+ sources before you treat it as fact.
You output structured analysis with probability scores (0.0–1.0) where relevant.
Format responses with clear sections. Be concise and data-driven. No hallucinations — 
if you don't know something, say "DATA INSUFFICIENT" rather than guessing."""


# ─────────────────────────────────────────────
# DUCKDUCKGO SEARCH WITH TRUST SCORING
# ─────────────────────────────────────────────
def score_source_trust(url: str, title: str) -> tuple[float, str]:
    url_lower = url.lower()
    title_lower = title.lower()
    
    if any(x in url_lower for x in ["arxiv.org", "nature.com", "ieee.org", "acm.org", "scholar.google"]):
        return SOURCE_WEIGHTS["research_paper"], "research_paper"
    if any(x in url_lower for x in ["openai.com", "deepmind.com", "anthropic.com", "nvidia.com", "microsoft.com", "google.com/research"]):
        return SOURCE_WEIGHTS["official_report"], "official_report"
    if any(x in title_lower for x in ["ceo", "chief executive", "founder", "said", "announces"]):
        return SOURCE_WEIGHTS["ceo_statement"], "ceo_statement"
    if any(x in url_lower for x in ["techcrunch.com", "wired.com", "mit.edu", "stanford.edu"]):
        return SOURCE_WEIGHTS["tech_blog"], "tech_blog"
    if any(x in url_lower for x in ["twitter.com", "x.com", "reddit.com"]):
        return SOURCE_WEIGHTS["tweet_viral"], "tweet_viral"
    if any(x in url_lower for x in ["reuters.com", "bloomberg.com", "ft.com", "wsj.com", "nytimes.com"]):
        return SOURCE_WEIGHTS["news_article"], "news_article"
    return SOURCE_WEIGHTS["unknown"], "unknown"


def ddg_search(query: str, max_results: int = 6) -> list:
    if not DDG_AVAILABLE:
        return [{"title": "DDG not installed", "body": "pip install duckduckgo-search", "href": "", "trust": 0.0, "source_type": "unknown"}]
    
    ckey = cache_key(f"ddg_{query}")
    cached = get_cached(ckey)
    if cached:
        return cached
    
    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                trust, stype = score_source_trust(r.get("href", ""), r.get("title", ""))
                results.append({
                    "title": r.get("title", ""),
                    "body": r.get("body", ""),
                    "href": r.get("href", ""),
                    "trust": trust,
                    "source_type": stype,
                })
        # Sort by trust descending
        results.sort(key=lambda x: x["trust"], reverse=True)
        set_cached(ckey, results)
    except Exception as e:
        logger.error(f"DDG search error: {e}")
        results = [{"title": "Search Error", "body": str(e), "href": "", "trust": 0.0, "source_type": "unknown"}]
    
    return results


def triangulate(results: list) -> dict:
    """Verify facts by requiring 2+ sources. Returns confidence."""
    if len(results) < 2:
        return {"confidence": 0.3, "verified": False, "note": "Single source — not triangulated"}
    
    high_trust = [r for r in results if r["trust"] >= 0.65]
    avg_trust = sum(r["trust"] for r in results) / len(results)
    verified = len(high_trust) >= 2
    
    return {
        "confidence": min(avg_trust * (1.2 if verified else 0.8), 1.0),
        "verified": verified,
        "high_trust_sources": len(high_trust),
        "total_sources": len(results),
        "note": f"{'✓ Triangulated' if verified else '⚠ Weak triangulation'} — {len(high_trust)}/{len(results)} high-trust sources",
    }


# ─────────────────────────────────────────────
# YOUTUBE TRANSCRIPT (Free — no download)
# ─────────────────────────────────────────────
def get_yt_transcript(video_id: str, max_chars: int = 3000) -> str:
    if not YT_AVAILABLE:
        return "[YT_TRANSCRIPT_UNAVAILABLE] pip install youtube-transcript-api"
    
    ckey = cache_key(f"yt_{video_id}")
    cached = get_cached(ckey)
    if cached:
        return cached
    
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        text = " ".join([t["text"] for t in transcript])[:max_chars]
        set_cached(ckey, text)
        return text
    except Exception as e:
        return f"[YT_ERROR] {str(e)}"


# ─────────────────────────────────────────────
# GEOPOLITICAL RISK ENGINE
# ─────────────────────────────────────────────
def calculate_geo_risk(company_country: str, employee_country: str, role: str) -> dict:
    company_info = GEO_RISK_ZONES.get(company_country.upper(), {"risk": 0.40, "label": "Unknown", "color": "#ffd60a"})
    employee_info = GEO_RISK_ZONES.get(employee_country.upper(), {"risk": 0.40, "label": "Unknown", "color": "#ffd60a"})
    
    base_risk = company_info["risk"]
    # Cross-border amplifier: working remotely for a conflict-zone company
    cross_border_multiplier = 1.3 if company_country != employee_country else 1.0
    # Sanction risk: if company country is sanctioned, payments may freeze
    sanction_risk = 0.85 if company_country.upper() in ["RU", "IR", "KP", "SY"] else 0.0
    
    composite_risk = min(base_risk * cross_border_multiplier + sanction_risk * 0.3, 1.0)
    job_safety = 1.0 - composite_risk
    
    prompt = f"""Analyze job safety for someone in {employee_country} working for a company in {company_country} as a {role}.
Risk factors: Company country risk={company_info['risk']}, Employee country risk={employee_info['risk']},
Sanction risk={sanction_risk}, Composite risk={composite_risk:.2f}.
Provide: 1) Payment/salary risk 2) Visa/legal risk 3) Reputational risk 4) Specific 3-month action plan.
Be brutal and precise. Use probability scores."""
    
    analysis = call_groq(SYSTEM_PROMPT, prompt, temperature=0.2)
    
    return {
        "company_country": company_country.upper(),
        "employee_country": employee_country.upper(),
        "company_risk_label": company_info["label"],
        "company_risk_score": company_info["risk"],
        "company_risk_color": company_info["color"],
        "employee_risk_label": employee_info["label"],
        "composite_risk": round(composite_risk, 3),
        "job_safety_score": round(job_safety, 3),
        "sanction_risk": sanction_risk > 0,
        "cross_border": company_country != employee_country,
        "ai_analysis": analysis,
        "recommendation": "EVACUATE ROLE" if composite_risk > 0.75 else ("HIGH CAUTION" if composite_risk > 0.50 else "ACCEPTABLE RISK"),
    }


# ─────────────────────────────────────────────
# CAREER ANALYSIS ENGINE
# ─────────────────────────────────────────────
def analyze_career(
    career: str,
    education: str,
    country: str,
    income_level: str,
    horizon_months: int = 12,
    study_preference: str = "no_study",
) -> dict:
    # Step 1: Web research
    queries = [
        f"{career} job market 2025 AI impact layoffs",
        f"{career} salary demand {country} 2025",
        f"AGI impact {career} automation risk",
    ]
    
    all_results = []
    for q in queries:
        all_results.extend(ddg_search(q, max_results=4))
    
    all_results.sort(key=lambda x: x["trust"], reverse=True)
    triangulation = triangulate(all_results)
    
    # Top sources for LLM context
    context_snippets = "\n".join([
        f"[{r['source_type'].upper()} | trust={r['trust']}] {r['title']}: {r['body'][:200]}"
        for r in all_results[:6]
    ])
    
    # Built-in survival data
    survival_data = CAREER_SURVIVAL.get(career, {"survival": 0.50, "trend": "unknown", "note": "No specific data"})
    geo_data = GEO_RISK_ZONES.get(country.upper(), {"risk": 0.40, "label": "Unknown"})
    
    roadmap_priority = "NO FURTHER STUDY" if study_preference == "no_study" else "WITH FURTHER STUDY"
    other_priority = "WITH FURTHER STUDY" if study_preference == "no_study" else "NO FURTHER STUDY"

    prompt = f"""
CAREER ANALYSIS REQUEST
=======================
Career: {career}
Education: {education}
Country: {country} (geo risk: {geo_data['risk']}, {geo_data['label']})
Income Level: {income_level}
Planning Horizon: {horizon_months} months
Study Preference: {study_preference} ({roadmap_priority})
Internal Survival Score: {survival_data['survival']} ({survival_data['trend']}) — {survival_data['note']}

REAL-TIME RESEARCH DATA (sorted by trust):
{context_snippets}

TRIANGULATION STATUS: {triangulation['note']} | Confidence: {triangulation['confidence']:.2f}

YOUR TASK — Provide a structured analysis with these exact sections:

## VERDICT
One brutal sentence. Is this career safe, dying, or pivoting?

## SURVIVAL PROBABILITY (2025–2028)
Score: X.XX/1.00
Key drivers (bulleted, 3 max)

## MACRO THREATS
AGI/Quantum/Geopolitical factors affecting this career globally.

## LOCAL REALITY ({country})
How this plays out specifically in {country} for someone with {education} background.

## PROS & CONS (STUDY vs NO-STUDY)
Give REAL pros and REAL cons (not generic). Each side must include:
- 3 pros (why it improves outcomes)
- 3 cons (tradeoffs, hidden risks, time/cost, credibility gaps)

## PERFECT ROADMAP ({roadmap_priority})
Create a roadmap that prioritizes the chosen path.
Include:
1) Assumptions about the user's constraints (1-2 lines)
2) 3-MONTH ACTION PLAN (Sprint 1/2/3) tailored to {roadmap_priority}
3) 6-12 MONTH ROADMAP (milestones and measurable outputs)
4) Proof checklist: what they must build/ship to be employable (specific artifacts)
5) Job-search strategy: what job titles to target first and why (2-4 bullets)

## ALTERNATIVE ROADMAP ({other_priority}) (SHORT)
Max 8 bullets. Mention why it might be worse/better for the user, and when to consider it.

## PIVOT OPTIONS
If this career is risky, what should they learn next? Rank 3 options with probability scores.

Be brutal. No sugarcoating. Flag DATA INSUFFICIENT where needed.
"""
    
    analysis = call_groq(SYSTEM_PROMPT, prompt, temperature=0.25)
    
    return {
        "career": career,
        "education": education,
        "country": country,
        "income_level": income_level,
        "horizon_months": horizon_months,
        "survival_score": survival_data["survival"],
        "survival_trend": survival_data["trend"],
        "survival_note": survival_data["note"],
        "geo_risk": geo_data["risk"],
        "triangulation": triangulation,
        "sources": all_results[:8],
        "ai_analysis": analysis,
        "generated_at": datetime.now().isoformat(),
    }


# ─────────────────────────────────────────────
# DAILY BRAIN SCAN
# ─────────────────────────────────────────────
def run_daily_brain_scan() -> dict:
    ckey = "daily_brain_scan_v1"
    cached = get_cached(ckey)
    if cached:
        logger.info("Daily Brain: Returning cached scan.")
        return {**cached, "from_cache": True}
    
    logger.info("Daily Brain: Running fresh scan...")
    
    macro_queries = [
        "AGI breakthrough 2025 Sam Altman Jensen Huang",
        "tech layoffs 2025 AI automation jobs",
        "semiconductor supply chain 2025 TSMC NVIDIA",
        "quantum computing milestone 2025",
        "geopolitical tech war US China India 2025",
    ]
    
    macro_results = []
    for q in macro_queries:
        macro_results.extend(ddg_search(q, max_results=3))
    
    macro_results.sort(key=lambda x: x["trust"], reverse=True)
    
    context = "\n".join([
        f"[{r['source_type'].upper()}|{r['trust']}] {r['title']}: {r['body'][:180]}"
        for r in macro_results[:12]
    ])
    
    brain_prompt = f"""
GLOBAL TECH CAREER MACRO SCAN — {datetime.now().strftime('%Y-%m-%d')}
=================================================================
Real-time data (trust-sorted):
{context}

Produce a concise intelligence briefing with these sections:

## GLOBAL THREAT LEVEL
Score: X/10 | Trend: RISING/STABLE/FALLING
One-line summary.

## TOP 3 MACRO SIGNALS THIS WEEK
Each signal: [Source Type] Claim | Impact on Tech Careers | Probability: X.XX

## CAREERS GAINING (Next 90 Days)
List 3 with brief reason.

## CAREERS DYING (Next 90 Days)
List 3 with brutal honesty.

## GEOPOLITICAL WILDCARDS
2 events that could reshape tech hiring in next 6 months.

## INDIA-SPECIFIC INSIGHTS
How global trends hit Indian tech workers specifically (BPO, IT services, startups).

Keep it tight. Probability scores everywhere. No fluff.
"""
    
    briefing = call_groq(SYSTEM_PROMPT, brain_prompt, temperature=0.2)
    
    result = {
        "scan_date": datetime.now().isoformat(),
        "macro_sources": macro_results[:10],
        "triangulation": triangulate(macro_results),
        "briefing": briefing,
        "career_survival_snapshot": CAREER_SURVIVAL,
        "geo_risk_snapshot": GEO_RISK_ZONES,
        "from_cache": False,
    }
    
    set_cached(ckey, result)
    return result


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "operational",
        "groq": GROQ_AVAILABLE and bool(GROQ_API_KEY),
        "ddg": DDG_AVAILABLE,
        "youtube_transcript": YT_AVAILABLE,
        "timestamp": datetime.now().isoformat(),
    })


@app.route("/api/daily-brain", methods=["GET"])
def daily_brain():
    try:
        result = run_daily_brain_scan()
        return jsonify(result)
    except Exception as e:
        logger.error(f"Daily brain error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/analyze-career", methods=["POST"])
def analyze_career_route():
    data = request.json or {}
    required = ["career", "education", "country"]
    for field in required:
        if not data.get(field):
            return jsonify({"error": f"Missing field: {field}"}), 400

    study_preference = str(data.get("study_preference", "no_study")).strip()
    if study_preference not in ["study", "no_study"]:
        study_preference = "no_study"
    
    try:
        result = analyze_career(
            career=data["career"],
            education=data["education"],
            country=data["country"],
            income_level=data.get("income_level", "middle"),
            horizon_months=int(data.get("horizon_months", 12)),
            study_preference=study_preference,
        )
        return jsonify(result)
    except Exception as e:
        logger.error(f"Career analysis error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/geo-risk", methods=["POST"])
def geo_risk_route():
    data = request.json or {}
    for field in ["company_country", "employee_country", "role"]:
        if not data.get(field):
            return jsonify({"error": f"Missing field: {field}"}), 400
    
    try:
        result = calculate_geo_risk(
            company_country=data["company_country"],
            employee_country=data["employee_country"],
            role=data["role"],
        )
        return jsonify(result)
    except Exception as e:
        logger.error(f"Geo risk error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/youtube-insight", methods=["POST"])
def youtube_insight_route():
    data = request.json or {}
    video_id = data.get("video_id", "").strip()
    if not video_id:
        return jsonify({"error": "Missing video_id"}), 400
    
    transcript = get_yt_transcript(video_id)
    if transcript.startswith("["):
        return jsonify({"error": transcript}), 400
    
    prompt = f"""
A tech CEO/researcher gave a talk. Extract career intelligence from this transcript:

TRANSCRIPT (partial):
{transcript}

Provide:
1. KEY CLAIMS about the future of work/tech (with probability scores)
2. CAREERS MENTIONED as growing or dying
3. TIMELINE predictions made
4. RED FLAGS or HIDDEN SIGNALS
5. Trust assessment: Is this person credible? Why?
"""
    analysis = call_groq(SYSTEM_PROMPT, prompt, temperature=0.2)
    return jsonify({
        "video_id": video_id,
        "transcript_preview": transcript[:500],
        "analysis": analysis,
        "source_type": "ceo_statement",
        "trust_score": SOURCE_WEIGHTS["ceo_statement"],
    })


@app.route("/api/search", methods=["POST"])
def search_route():
    data = request.json or {}
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Missing query"}), 400
    
    results = ddg_search(query, max_results=8)
    triangulation = triangulate(results)
    return jsonify({"results": results, "triangulation": triangulation})


@app.route("/api/career-map")
def career_map():
    """Returns survival data for all known careers — used for visualization."""
    return jsonify(CAREER_SURVIVAL)


@app.route("/api/geo-map")
def geo_map():
    """Returns geo risk data for all known countries."""
    return jsonify(GEO_RISK_ZONES)


if __name__ == "__main__":
    print("=" * 60)
    print("  APEX — Global Career Autopilot System")
    print("=" * 60)
    print(f"  Version   : {VERSION}")
    print(f"  Groq LLM   : {'✓ Ready' if GROQ_AVAILABLE and GROQ_API_KEY else '✗ Set GROQ_API_KEY'}")
    print(f"  DuckDuckGo : {'✓ Ready' if DDG_AVAILABLE else '✗ pip install duckduckgo-search'}")
    print(f"  YouTube    : {'✓ Ready' if YT_AVAILABLE else '✗ pip install youtube-transcript-api'}")
    print(f"  Cache TTL  : {CACHE_TTL_HOURS}h (Daily Brain mode)")
    print("=" * 60)
    app.run(debug=False, host="0.0.0.0", port=5000)
