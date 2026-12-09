"""Stage 1: Generate a balanced synthetic email dataset using Gemini."""
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------- 1. Domain knowledge: what each category means ----------
CATEGORY_INFO = {
    "Booking & Quotes": "booking container space, requesting freight rates or quotes, vessel/space availability, changing or cancelling a booking",
    "Shipment Tracking": "asking where a shipment is, requesting ETA/ETD updates, tracking container status, confirming arrival",
    "Customs & Documentation": "customs clearance, Bill of Lading, certificates of origin, missing or incorrect documents, HS codes",
    "Billing & Invoices": "invoices, payments, wrong or double charges, demurrage/detention fees, refunds, payment confirmations",
    "Claims & Damages": "damaged cargo, lost or missing goods, wet/crushed containers, insurance claims, compensation requests",
    "Operations & Delays": "port congestion, vessel delays, schedule changes, equipment shortages, weather disruptions, strikes",
    "General / Other": "general inquiries, partnership offers, newsletters, thank-you notes, job applications, spam/marketing",
}

# How likely each priority is per category (realistic, not uniform)
PRIORITY_WEIGHTS = {
    "Booking & Quotes":        {"High": 0.15, "Medium": 0.60, "Low": 0.25},
    "Shipment Tracking":       {"High": 0.20, "Medium": 0.55, "Low": 0.25},
    "Customs & Documentation": {"High": 0.40, "Medium": 0.45, "Low": 0.15},
    "Billing & Invoices":      {"High": 0.25, "Medium": 0.55, "Low": 0.20},
    "Claims & Damages":        {"High": 0.60, "Medium": 0.35, "Low": 0.05},
    "Operations & Delays":     {"High": 0.45, "Medium": 0.45, "Low": 0.10},
    "General / Other":         {"High": 0.02, "Medium": 0.18, "Low": 0.80},
}

PRIORITY_RULES = """
- High: money or cargo at immediate risk, or a close deadline (damaged cargo, container stuck in customs,
  delay that disrupts supply, large wrong charge, vessel departing soon).
- Medium: needs handling in the coming days (quote request, invoice question, routine tracking update).
- Low: informational, no urgency (newsletter, general question, thank-you note).
"""

# ---------- 2. Diversity axes: make every email different ----------
SENDERS = ["importer", "exporter", "freight forwarder", "customs broker", "port agent",
           "trucking company", "warehouse manager", "small business owner", "procurement officer",
           "internal colleague", "vendor/supplier", "insurance agent"]
TONES = ["formal", "friendly", "frustrated", "angry", "neutral and brief", "polite but worried", "very urgent"]
LENGTHS = ["very short (1-2 sentences)", "short (3-5 sentences)", "medium (2 paragraphs)",
           "long (3+ paragraphs with details)"]
QUIRKS = ["none", "a few typos", "written by a non-native English speaker",
          "includes a reference number (booking/container/invoice)",
          "briefly mentions a second, less important topic", "no greeting or signature"]


def load_config(path="configs/config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_existing(path):
    """Count emails already generated per category, so we can resume after a stop."""
    counts = Counter()
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                counts[json.loads(line)["category"]] += 1
    return counts


def make_specs(category, n, rng):
    """Pick a random sender/tone/length/quirk/priority for each email in the batch."""
    weights = PRIORITY_WEIGHTS[category]
    return [{
        "priority": rng.choices(list(weights), weights=list(weights.values()))[0],
        "sender": rng.choice(SENDERS),
        "tone": rng.choice(TONES),
        "length": rng.choice(LENGTHS),
        "quirk": rng.choice(QUIRKS),
    } for _ in range(n)]


def build_prompt(category, specs):
    lines = "\n".join(
        f"{i+1}. priority={s['priority']}; sender={s['sender']}; tone={s['tone']}; "
        f"length={s['length']}; quirk={s['quirk']}"
        for i, s in enumerate(specs)
    )
    return f"""You write realistic emails received by a shipping & maritime logistics company.

Write {len(specs)} different emails for the category "{category}".
This category covers: {CATEGORY_INFO[category]}.

Priority rules:{PRIORITY_RULES}
Each email must clearly match its category and its requested priority.

Requirements for each email (follow them in order):
{lines}

Make every email unique: vary names, companies, ports, vessels, cargo types, numbers and wording.
Do not mention the category name or the priority word in the email.
Use only fictional company, vessel, port-agent and person names (never real ones like Maersk or Ever Given).
Only use words like "urgent" or "ASAP" when the tone is "very urgent"; otherwise let the content show the urgency.

Return ONLY a JSON array of {len(specs)} objects, in the same order, each with keys "subject" and "body"."""


def call_gemini(client, gen_cfg, prompt):
    """Call Gemini with retries; switch to the fallback model if the main one keeps failing."""
    for attempt in range(gen_cfg["max_retries"]):
        model = gen_cfg["model"] if attempt < 2 else gen_cfg["fallback_model"]
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=gen_cfg["temperature"],
                    response_mime_type="application/json",
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            wait = 5 * (2 ** attempt)
            print(f"   ! {model} failed ({str(e)[:80]}...). Retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("Gemini failed after all retries")


def main():
    cfg = load_config()
    gen_cfg = cfg["generation"]
    target = cfg["data"]["emails_per_category"]
    rng = random.Random(cfg["project"]["seed"])

    load_dotenv()
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    out_path = gen_cfg["output_file"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    counts = count_existing(out_path)

    for category in cfg["labels"]["categories"]:
        while counts[category] < target:
            n = min(gen_cfg["emails_per_request"], target - counts[category])
            specs = make_specs(category, n, rng)
            emails = call_gemini(client, gen_cfg, build_prompt(category, specs))

            with open(out_path, "a", encoding="utf-8") as f:
                for spec, email in zip(specs, emails):
                    if not isinstance(email, dict) or not email.get("subject") or not email.get("body"): continue  # skip malformed items returned by the LLM
                    record = {"subject": email["subject"], "body": email["body"],
                              "category": category, **spec}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[category] += 1

            print(f"{category}: {counts[category]}/{target}")
            time.sleep(gen_cfg["wait_between_requests_sec"])

    print("\nDone! Total emails:", sum(counts.values()))


if __name__ == "__main__":
    main()