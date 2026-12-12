import os
import re
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from sentence_transformers import SentenceTransformer, util
from google import genai
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE = "Qwen/Qwen2.5-0.5B"
CATS = sorted(["Booking & Quotes", "Shipment Tracking", "Customs & Documentation",
               "Billing & Invoices", "Claims & Damages", "Operations & Delays", "General / Other"])
PRIOS = sorted(["High", "Medium", "Low"])

ROUTE = {"Booking & Quotes": "Sales team", "Shipment Tracking": "Customer service",
         "Customs & Documentation": "Documentation team", "Billing & Invoices": "Finance team",
         "Claims & Damages": "Claims team", "Operations & Delays": "Operations team",
         "General / Other": "General inbox"}
SLA = {"High": "within 4 hours", "Medium": "within 24 hours", "Low": "within 3 days"}
DOT = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}

# ---------- 1. Our fine-tuned classifiers (Qwen2.5-0.5B + LoRA) ----------
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def load(path, n):
    m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=n)
    m.config.pad_token_id = tok.pad_token_id
    m = PeftModel.from_pretrained(m, path)
    return m.eval()

print("Loading models...")
cat_model = load("models/model_category", len(CATS))
prio_model = load("models/model_priority", len(PRIOS))

def predict(model, labels, text):
    x = tok(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        p = torch.softmax(model(**x).logits, dim=-1)[0]
    i = int(p.argmax())
    return labels[i], float(p[i])

# ---------- 2. Hybrid RAG: category section + vector search ----------
KB = {}
with open("knowledge_base.md", encoding="utf-8") as f:
    for block in f.read().split("## ")[1:]:
        title, _, body = block.partition("\n")
        KB[title.strip()] = body.strip()

EMB = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
KB_LINES = [l.strip()[2:] for l in open("knowledge_base.md", encoding="utf-8")
            if l.strip().startswith("- ")]
KB_VECS = EMB.encode(KB_LINES, convert_to_tensor=True)
print("Ready!")

def get_context(email, cat, k=2):
    section = KB.get(cat, "")                       # a) section of the predicted category
    # b) search per sentence + per 12-word window (works even without punctuation)
    parts = [s for s in re.split(r"[.?!\n]+", email) if len(s.split()) >= 3]
    words = email.split()
    parts += [" ".join(words[i:i + 12]) for i in range(0, max(len(words) - 6, 1), 6)]
    extra = []
    for s in parts:
        q = EMB.encode(s, convert_to_tensor=True)
        scores = util.cos_sim(q, KB_VECS)[0]
        for i in scores.topk(k).indices.tolist():
            line = KB_LINES[i]
            if line not in section and line not in extra:
                extra.append(line)
    print("Retrieved:", extra)
    if extra:
        section += "\n\nOther relevant policy lines:\n" + "\n".join("- " + x for x in extra)
    return section

# ---------- 3. Gemini: translation (non-English) + grounded draft reply ----------
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
gclient = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None

def to_english(text):
    if gclient is None or text.isascii():
        return text                      # already English (or no Gemini): use as is
    try:
        r = gclient.models.generate_content(model="gemini-3.5-flash-lite",
            contents="Translate this email to English. Return only the translation:\n\n" + text)
        return r.text.strip()
    except Exception:
        return text

def draft_reply(email, cat, prio, search_text=None):
    if gclient is None or cat == "General / Other":
        return ""
    policy = get_context(search_text or email, cat)
    prompt = (f"You are a customer-service agent at a shipping company. A customer sent this email:\n\n{email}\n\n"
              f"Our system classified it as '{cat}' with priority '{prio}'. It is handled by the {ROUTE[cat]}, "
              f"and we promise a reply {SLA[prio]}.\n\nCompany policy:\n{policy}\n\n"
              "Write a short, polite reply (3-5 sentences). Use the company policy where relevant "
              "(for example, which documents to send and the time limits). Ask for any missing details. "
              "Do not invent facts, prices or dates that are not in the email or the policy. "
              "Answer EVERY question in the email. If the policy does not contain the answer, "
              "say clearly that the relevant team will check and confirm it shortly. Never guess. "
              "If a policy rule has a condition (for example 'when the delay is on our side'), do not assume it is met: "
              "say 'if' or explain the condition. Never mention 'policy', 'knowledge base' or internal systems to the customer. "
              "Do not promise any action that is not written in the policy. "
              "Write the reply in the same language as the customer's email. "
                        "If the email is in Hebrew, write only in Hebrew letters (never Arabic letters). "
              "Use the 'Other relevant policy lines' only if they answer something the customer asked. "
              "Sign as 'MarineMail Customer Team'.")
    try:
        r = gclient.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
        return "\n\n---\n✉️ **Suggested reply (draft, review before sending):**\n\n" + r.text.strip()
    except Exception:
        return "\n\n---\n✉️ _Draft reply is unavailable right now._"

def chat(message, history):
    if not message.strip():
        return "Please paste an email 🙂"
    en = to_english(message)
    cat, cp = predict(cat_model, CATS, en)
    prio, pp = predict(prio_model, PRIOS, en)
    reply = (f"📂 **Category:** {cat} ({cp:.0%})\n\n"
             f"{DOT[prio]} **Priority:** {prio} ({pp:.0%})\n\n"
             f"👥 **Route to:** {ROUTE[cat]}\n\n"
             f"⏱️ **Suggested response time:** {SLA[prio]}")
    if en != message:
        reply += "\n\n🌐 _Non-English email: translated to English before classification._"
    if min(cp, pp) < 0.6:
        reply += "\n\n⚠️ **Low confidence:** a human should review this email."
    reply += draft_reply(message, cat, prio, search_text=en)
    return reply

EXAMPLES = [
    "Subject: Wet cargo found in shipment MSCV789\nWe unloaded the containers and found half of the textile rolls soaked and ruined. We need to file a claim urgently.",
    "Subject: Invoice INV-4521 seems wrong\nHi, we were charged twice for the same container. Can you please issue a credit note?",
    "Subject: Quote request Haifa to Rotterdam\nPlease send us a price for 2x40HC, ready to ship next month.",
]

CSS = """
body, gradio-app, .gradio-container {background: radial-gradient(circle at 20% 0%, #d9eef7 0%, #eef6fb 40%, #f7fbfd 100%) !important;}
.gradio-container {max-width: 100% !important; padding: 0 !important; margin: 0 !important;}

#hero {background: linear-gradient(120deg, #0b2545 0%, #13315c 45%, #1b9aaa 100%);
       border-radius: 22px; padding: 30px 0; margin: 18px 24px 4px 24px !important;
       box-shadow: 0 12px 32px rgba(11,37,69,0.28); text-align: center;}
#hero h1 {color: #ffffff !important; margin: 0; font-size: 2.2em; letter-spacing: 0.5px;}
#hero p {color: #d6ecf5 !important; margin: 8px 0 0 0; font-size: 1.08em;}
#hero strong {color: #7fe3f0 !important;}

#toolbar, #main {max-width: 1100px; width: 100%; margin: 0 auto !important; padding: 0 16px;}
#toggle {max-width: 220px; margin-left: auto; border-radius: 999px !important;
         background: linear-gradient(120deg, #13315c, #1b9aaa) !important; color: #fff !important;
         border: none !important; box-shadow: 0 4px 14px rgba(27,154,170,0.35); transition: transform .15s;}
#toggle:hover {transform: translateY(-2px);}

#main .block {border-radius: 20px !important; border: none !important;
              box-shadow: 0 8px 28px rgba(11,37,69,0.10) !important;}
#main button:not(#toggle) {border-radius: 14px !important; transition: all .15s;}
#main button:not(#toggle):hover {transform: translateY(-2px); box-shadow: 0 6px 16px rgba(27,154,170,0.25);}
#main textarea {border-radius: 14px !important;}

#info {background: #ffffff; border-radius: 20px; padding: 20px;
       box-shadow: 0 8px 28px rgba(11,37,69,0.12); border-top: 5px solid #1b9aaa;}
#info table {border-radius: 12px; overflow: hidden;}
#info th {background: #13315c !important; color: #fff !important;}
footer {display: none !important;}
"""

INFO = (
    "### 🧠 How it works\n"
    "**1. Classify:** our fine-tuned Qwen2.5-0.5B + LoRA (2 classifiers) predicts category and priority. "
    "Non-English emails are first translated to English.\n\n"
    "**2. Retrieve (hybrid RAG):** the policy section of the predicted category, plus the most similar "
    "policy lines from the whole knowledge base (vector search per sentence with MiniLM embeddings).\n\n"
    "**3. Draft:** Gemini writes a reply grounded on the retrieved policy, in the customer's language. "
    "If the answer is not in the policy, it says the team will confirm. A human reviews it before sending.\n\n"
    "---\n"
    "### 📚 Data\n"
    "1,750 synthetic shipping emails, labels cleaned with an LLM judge, plus hard multi-topic "
    "and off-topic examples, plus noisy copies (lowercase, no punctuation, no subject).\n\n"
    "---\n"
    "### 📊 Test accuracy\n"
    "| Task | Baseline | Ours |\n"
    "|---|---|---|\n"
    "| Category | 82.9% | **90.9%** |\n"
    "| Priority | 62.4% | **83.7%** |\n\n"
    "_On noisy emails (lowercase, no punctuation, no subject): 89.4% / 79.9%._\n\n"
    "---\n"
    "### 🚦 Priority guide\n"
    "🔴 **High** · reply within 4 hours\n\n"
    "Money or cargo at immediate risk, or a deadline within 1-2 days: damaged or lost cargo, cargo stuck in customs, release blocked, missing documents on cut-off day, large double charge.\n\n"
    "🟡 **Medium** · reply within 24 hours\n\n"
    "Normal business for the coming days: quotes, bookings, tracking questions, invoice questions, claim follow-ups.\n\n"
    "🟢 **Low** · reply within 3 days\n\n"
    "Informational, no action needed: newsletters, thanks, FYI payment sent, holiday notices, general questions.\n\n"
    "_The word \"urgent\" alone doesn't make an email High: the situation must match._\n\n"
    "---\n"
    "⚠️ Below 60% confidence, the bot asks for human review."
)

with gr.Blocks(title="MarineMail AI") as demo:
    gr.Markdown(
        "# 🚢 MarineMail AI\n"
        "Paste a customer email, and I'll classify its **category** and **priority**, route it to the right team, and **draft a reply**.",
        elem_id="hero",
    )
    with gr.Row(elem_id="toolbar"):
        toggle = gr.Button("🔍 Behind the scenes", elem_id="toggle", variant="secondary", size="sm")
    is_open = gr.State(False)

    with gr.Row(equal_height=False, elem_id="main"):
        with gr.Column(scale=3):
            gr.ChatInterface(
                chat,
                examples=EXAMPLES,
                example_labels=["🌊 Damaged cargo · claim", "💳 Double charge · invoice", "📦 Quote request · booking"],
                chatbot=gr.Chatbot(
                    height=460,
                    placeholder="## 👋 Hi! I'm MarineMail AI\nPaste a customer email below, or try one of these sample emails 👇",
                ),
            )
        with gr.Column(scale=2, visible=False, elem_id="info") as info_col:
            gr.Markdown(INFO)

    def flip(opened):
        opened = not opened
        label = "✖ Hide details" if opened else "🔍 Behind the scenes"
        return gr.update(visible=opened), gr.update(value=label), opened

    toggle.click(flip, inputs=is_open, outputs=[info_col, toggle, is_open])

demo.launch(
    theme=gr.themes.Soft(primary_hue="cyan", secondary_hue="blue", neutral_hue="slate"),
    css=CSS,
)