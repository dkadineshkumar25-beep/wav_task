import re

units = {
    "शून्य":0,"एक":1,"दो":2,"तीन":3,"चार":4,"पांच":5,"छह":6,"सात":7,"आठ":8,"नौ":9
}

teens = {
    "दस":10,"ग्यारह":11,"बारह":12,"तेरह":13,"चौदह":14,"पंद्रह":15,
    "सोलह":16,"सत्रह":17,"अठारह":18,"उन्नीस":19
}

tens = {
    "बीस":20,"तीस":30,"चालीस":40,"पचास":50,"साठ":60,
    "सत्तर":70,"अस्सी":80,"नब्बे":90
}

multipliers = {
    "सौ":100,
    "हज़ार":1000,
    "लाख":100000
}

def hindi_to_number(text):
    words = text.split()
    total = 0
    current = 0

    for w in words:
        if w in units:
            current += units[w]
        elif w in teens:
            current += teens[w]
        elif w in tens:
            current += tens[w]
        elif w in multipliers:
            current *= multipliers[w]
            total += current
            current = 0
        else:
            return None  # unknown word

    return total + current

def normalize_numbers(text):
    tokens = text.split()
    result = []
    buffer = []

    for tok in tokens:
        if tok in units or tok in teens or tok in tens or tok in multipliers:
            buffer.append(tok)
        else:
            if buffer:
                num = hindi_to_number(" ".join(buffer))
                if num is not None:
                    result.append(str(num))
                else:
                    result.extend(buffer)
                buffer = []
            result.append(tok)

    if buffer:
        num = hindi_to_number(" ".join(buffer))
        if num is not None:
            result.append(str(num))
        else:
            result.extend(buffer)

    return " ".join(result)


# 🔹 Edge case handling (idioms)
def safe_normalize(text):
    if "दो चार" in text or "सौ फीसदी" in text:
        return text
    return normalize_numbers(text)


# 🔹 English tagging (improved)
def tag_english(text):
    tokens = text.split()
    tagged = []

    for t in tokens:
        if re.search(r'[a-zA-Z]', t):
            tagged.append(f"[EN]{t}[/EN]")
        else:
            tagged.append(t)

    return " ".join(tagged)


if __name__ == "__main__":
    sample = "तीन सौ चौवन लोग आये और मेरा interview अच्छा गया"
    print(safe_normalize(sample))
    print(tag_english(sample))