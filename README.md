# 🚢 MarineMail AI

AI-powered email classification for a shipping & logistics company.
A fine-tuned GenAI model classifies every customer email into **7 categories** and **3 priority levels**, and a chatbot shows the result, routes the email to the right team, and drafts a grounded reply.

**🔗 Live demo:** https://leah91r-marinemail-ai.hf.space

---

## Results

| Model | Baseline (TF-IDF) | Fine-tuned (Qwen2.5-0.5B + LoRA) | Noisy test set |
|---|---|---|---|
| Category | 82.9% | **90.9%** | 89.4% |
| Priority | 62.4% | **83.7%** | 79.9% |

*Noisy test = the same emails in lowercase, without punctuation, and often without a subject.*

---

## How it works

```
Email
  │
  ▼
🌐 Translate to English (only if the email is not in English)
  │
  ▼
🧠 Classify with our fine-tuned models (Qwen2.5-0.5B + LoRA)
   → category (7 classes) + priority (3 levels)
  │
  ▼
📚 Hybrid RAG: category policy section + vector search
  │
  ▼
✍️ Draft reply with Gemini, grounded in the retrieved policy
```

1. **Classify:** two separate classifiers, one for category and one for priority, both fine-tuned by us from `Qwen/Qwen2.5-0.5B` with **LoRA**:
   - **Input:** email subject + body, up to 256 tokens.
   - **LoRA:** r=16, alpha=32, dropout=0.1, applied to the attention layers (q/k/v/o projections). Only ~1% of the weights are trained.
   - **Training:** 3 epochs, learning rate 2e-4, batch size 8, fp16 on a free Colab T4 GPU, seed 42.
   - **Data (v4):** 1,920 emails: cleaned labels (LLM judge), hard multi-topic and off-topic examples, and a 30% noisy copy (lowercase, no punctuation, subject removed in half of the cases).
   - The chatbot shows the confidence and warns when it is below 60%.
2. **Retrieve (hybrid RAG):** the policy section of the predicted category, plus a vector search (`all-MiniLM-L6-v2`) per sentence and per 12-word window. This finds rules from other sections, even in emails without punctuation.
3. **Draft:** Gemini writes a short reply using only the retrieved policy. It does not invent prices or dates, asks for missing details, and answers in the customer's language.
4. **Translation layer:** non-English emails (e.g. Hebrew) are translated to English before classification and retrieval.

---

## Development process

| Stage | What | Why |
|---|---|---|
| 1 | Generated a balanced synthetic dataset with Gemini + quality checks | No real data was provided |
| 2 | TF-IDF baseline | A simple reference point to measure against |
| 3 | Fine-tuned Qwen2.5-0.5B with LoRA | Small, fast and cheap to train on a free T4 GPU |
| 3a | Relabeled categories with an LLM judge (v2) | Generated labels were partly wrong |
| 3b | Added hard multi-topic and off-topic examples (v3) | The model failed on mixed and spam emails |
| 3c | Noisy augmentation and retraining (v4) | Real users write in lowercase, without punctuation |
| 4 | Gradio chatbot with hybrid RAG, translation and draft reply | Turn the prediction into an action for the team |
| 5 | Deployment on Hugging Face Spaces | A live, shareable demo |

---

## Project structure

```
app.py                  # Gradio chatbot (classification + RAG + draft)
knowledge_base.md       # Company policy used for RAG
configs/                # Data-generation config
data/processed/         # Train / val / test splits (v2-v4, noisy test)
models/                 # LoRA adapters (category, priority)
notebooks/              # Training and evaluation notebooks
reports/                # Baseline and evaluation results
src/                    # Data generation and baseline code
```

---

## Run locally

```bash
pip install -r requirements.txt
# create a .env file with: GEMINI_API_KEY=your_key
python app.py
```

Without a Gemini key the app still classifies; only translation and draft replies are disabled.

---

## Limitations

- **Synthetic data:** the model was trained on generated emails; performance on real customer emails still needs to be validated.
- **Very short multi-topic emails:** when an email is only a few words and mixes topics, there is little context to decide; longer emails are classified correctly.
- **Priority boundaries:** Medium vs High is sometimes subjective (e.g. a strike delay), which also explains the lower priority accuracy.
- **Other languages:** Hebrew and other languages rely on Gemini translation.
- **API limits:** the free Gemini tier has per-minute and daily limits.

## Next steps

- Train and evaluate on real company emails.
- Multilingual training instead of translation.
- Larger knowledge base with a vector database.
- Load models from a model registry (HF Hub) or Git LFS instead of storing them in the repo.