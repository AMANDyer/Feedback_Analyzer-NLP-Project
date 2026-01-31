import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# ─── Downloads ───────────────────────────────────────────────────────────────
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

# Custom stop words — keep negation & intensity boosters
stop_words_custom = set(stopwords.words('english')) - {
    'no', 'not', 'never', 'none', 'very', 'so', 'too', 'really', 'just',
    'more', 'most', 'least', 'few', 'many', 'much'
}

lemmatizer = WordNetLemmatizer()

# Expanded contractions (handles apostrophe versions)
CONTRACTIONS = {
    "im": "i am", "i'm": "i am",
    "cant": "cannot", "can't": "cannot",
    "dont": "do not", "don't": "do not",
    "isnt": "is not", "isn't": "is not",
    "wasnt": "was not", "wasn't": "was not",
    "werent": "were not", "weren't": "were not",
    "arent": "are not", "aren't": "are not",
    "ive": "i have", "i've": "i have",
    "youre": "you are", "you're": "you are",
    "theyre": "they are", "they're": "they are",
    "its": "it is", "it's": "it is",
    "thats": "that is", "that's": "that is",
    "whats": "what is", "what's": "what is",
    "couldnt": "could not", "couldn't": "could not",
    "wouldnt": "would not", "wouldn't": "would not",
    "shouldnt": "should not", "shouldn't": "should not",
    "wont": "will not", "won't": "will not",
    "aint": "am not", "ain't": "am not",
}

def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return 'a'   # adjective
    elif treebank_tag.startswith('V'):
        return 'v'   # verb
    elif treebank_tag.startswith('N'):
        return 'n'   # noun
    elif treebank_tag.startswith('R'):
        return 'r'   # adverb
    else:
        return 'n'   # default noun


def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower().strip()
    text = re.sub(r'\d+', '', text)
    # Keep more characters (emojis, some symbols) — only remove dangerous punctuation
    text = re.sub(r'[!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def expand_contractions(text: str) -> str:
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b", re.IGNORECASE)
    def replace(match):
        key = match.group(0).lower()
        return CONTRACTIONS.get(key, match.group(0))
    return pattern.sub(replace, text)


def handle_negation(text: str) -> str:
    # Simple but effective: attach negation to next word
    # "not good" → "not_good"
    # "can't stop" → "cant_stop"
    # "never amazing" → "never_amazing"
    text = re.sub(r'\b(not|never|no|none)\s+([a-z]+)\b', r'\1_\2', text, flags=re.IGNORECASE)
    text = re.sub(r"\b(can|could|would|should|will|might|may)\s*n't\s+([a-z]+)\b",
                  r'\1n_\2', text, flags=re.IGNORECASE)
    return text


def preprocess_text(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""

    text = clean_text(text)
    text = expand_contractions(text)
    text = handle_negation(text)

    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)

    result = []
    for word, tag in tagged:
        if word in stop_words_custom or len(word) <= 1:
            continue

        # Step 1: Get WordNet POS (used for lemmatization)
        wn_pos = get_wordnet_pos(tag)

        # Step 2: Decide how aggressively to lemmatize
        if tag.startswith(('JJ', 'RB')):
            # Adjectives & adverbs → keep mostly original (sentiment strength!)
            # Only very light normalization (remove 's if any)
            lemma = word.rstrip("'s")  # e.g. "terrible's" → "terrible"
        elif tag.startswith('V') or tag.startswith('N'):
            # Verbs & nouns → lemmatize normally (but keep past tense if important)
            lemma = lemmatizer.lemmatize(word, pos=wn_pos)
        else:
            # Fallback (pronouns, etc.) → keep as is
            lemma = word

        result.append(lemma)

    return ' '.join(result)


# ───────────────────────────────────────────────
if __name__ == "__main__":
    test_samples = [
        "Payment deducted but course still locked",
        "I love this product!",
        "The service was terrible.",
        "This movie is amazing!",
        "I'm so disappointed with their customer support.",
        "Just had the best meal of my life!",
        "The quality of this product is subpar.",
        "I can't stop listening to this song. It's incredible!",
        "Their website is so user-friendly. Love it!",
        "Not bad at all!",
        "This is absolutely horrible service 😡",
    ]

    print("Improved Preprocessing Test:\n")
    for s in test_samples:
        print("Original :", s)
        print("Processed:", preprocess_text(s))
        print("-" * 80)