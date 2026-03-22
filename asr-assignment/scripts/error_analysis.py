import json
import editdistance

def categorize(ref, pred):
    if ref == pred:
        return "correct"

    if abs(len(ref) - len(pred)) > 5:
        return "deletion/insertion"

    if any(char.isdigit() for char in pred):
        return "number_error"

    if editdistance.eval(ref, pred) <= 2:
        return "spelling_error"

    return "phonetic_error"

def analyze():
    with open("outputs/predictions/refs.json") as f:
        refs = json.load(f)

    with open("outputs/predictions/preds.json") as f:
        preds = json.load(f)

    taxonomy = {}

    for r, p in zip(refs, preds):
        cat = categorize(r, p)
        taxonomy.setdefault(cat, []).append((r, p))

    with open("outputs/error_samples/taxonomy.json", "w") as f:
        json.dump(taxonomy, f, indent=2)

    print("Taxonomy created")

if __name__ == "__main__":
    analyze()