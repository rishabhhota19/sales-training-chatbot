# Scalable Sales Training Chatbot

An AI coach that learns a product document and trains salespeople on it.

- **Trainer:** a briefing, then step-by-step sales coaching with realistic scenarios
- **Quiz:**** a 15-question sales case study, generated from the document
- **Assistant:** answers questions about a product, and compares products

**How it works:** product documents are split, embedded and stored in FAISS. Gemini answers from what the search finds. The interface is built with Streamlit.

## Run it

You need Python 3.13 and a Google Gemini API key.

```
pip install -r requirements.txt
streamlit run UI.py
```

Put your key in a `.env` file as `GOOGLE_API_KEY`, then add a product document (.txt) from the "Add New Product" page. The original course documents aren't included.

Built in Apr – May 2025. More about it: https://rishabh-hota.vercel.app/projects/sales-training-chatbot
