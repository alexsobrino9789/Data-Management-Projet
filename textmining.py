import requests
from bs4 import BeautifulSoup
import re
from wordcloud import WordCloud

# Stopwords simples (sans NLTK)
STOPWORDS = {
    "the","and","for","that","with","this","from","are","was","were","has","have",
    "had","but","not","they","their","you","your","about","into","than","then",
    "there","here","when","where","which","while","who","what","why","how"
}

def generate_wordcloud_from_url(url):
    # Récupération du texte
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(resp.text, "html.parser")
    text = " ".join(p.get_text() for p in soup.find_all("p"))

    # Nettoyage
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenisation SANS NLTK
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 2]
    clean_text = " ".join(tokens)

    # WordCloud
    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        max_words=200,
        collocations=False
    ).generate(clean_text)

    return wc