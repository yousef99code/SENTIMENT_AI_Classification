# Sentiment Analysis Studio — DistilBERT

A Streamlit interface for the fine-tuned DistilBERT sentiment classifier.

## Model assets
The `bert_sentiment_model/` folder contains `config.json`, `model.safetensors`,
`tokenizer.json`, and `tokenizer_config.json`. The app loads these local files
using Hugging Face Transformers (no model download required).

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The classifier returns Negative, Neutral, or Positive. It was trained on English COVID-19 tweets;
use domain-aware caution on other text.
