import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import editdistance

# Dummy dictionary (replace with large Hindi vocab)
with open("data/hindi_dict.txt") as f:
    vocab = set([w.strip() for w in f])

def features(word):
    return [
        len(word),
        min([editdistance.eval(word, v) for v in list(vocab)[:500]]),
        int(word in vocab)
    ]

def label_word(word):
    if word in vocab:
        return "correct", "high"

    dist = min([editdistance.eval(word, v) for v in list(vocab)[:500]])

    if dist <= 1:
        return "incorrect", "high"
    elif dist <= 2:
        return "incorrect", "medium"
    else:
        return "correct", "low"

def classify_words(word_list):
    results = []

    for w in word_list:
        label, conf = label_word(w)
        results.append({
            "word": w,
            "label": label,
            "confidence": conf
        })

    return results


if __name__ == "__main__":
    sample_words = ["किताब", "कताब", "इंटरव्यू", "कंप्यटर"]

    res = classify_words(sample_words)

    with open("outputs/metrics/spell_results.json", "w") as f:
        json.dump(res, f, indent=2)

    print(res)