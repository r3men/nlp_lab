import matplotlib.pyplot as plt
from textblob import TextBlob
from nltk.tokenize import sent_tokenize
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')

# ── 1. Load the .txt file ──────────────────────────────────────────────────────
with open("article.txt", "r") as f:
    text = f.read()

# ── 2. Tokenize into sentences ─────────────────────────────────────────────────
sentences = sent_tokenize(text)
print("Sentences found:", len(sentences))

# ── 3. Analyze sentiment per sentence ─────────────────────────────────────────
polarities = []
subjectivities = []

for i, sentence in enumerate(sentences):
    blob = TextBlob(sentence)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    polarities.append(polarity)
    subjectivities.append(subjectivity)
    print(f"\nSentence {i+1}: {sentence}")
    print(f"  Polarity:     {polarity:.2f}")
    print(f"  Subjectivity: {subjectivity:.2f}")

# ── 4. Plot sentiment polarity per sentence (matplotlib) ──────────────────────
plt.figure(figsize=(10, 5))
colors = ["green" if p > 0 else "red" if p < 0 else "gray" for p in polarities]
plt.bar(range(1, len(sentences) + 1), polarities, color=colors)
plt.axhline(y=0, color="black", linewidth=0.8, linestyle="--")
plt.xlabel("Sentence Number")
plt.ylabel("Polarity Score")
plt.title("Sentiment Polarity per Sentence")
plt.xticks(range(1, len(sentences) + 1))
plt.ylim(-1, 1)
plt.tight_layout()
plt.savefig("sentiment_chart.png")
plt.show()
print("\nChart saved as sentiment_chart.png")

# ── 5. Advanced NLP with spaCy ────────────────────────────────────────────────
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp(text)

print("\n── spaCy Analysis ──")
print("\nNamed Entities:")
for ent in doc.ents:
    print(f"  {ent.text:20s} → {ent.label_}")

print("\nParts of Speech (first 10 tokens):")
for token in list(doc)[:10]:
    print(f"  {token.text:15s} POS: {token.pos_:8s}  Lemma: {token.lemma_}")