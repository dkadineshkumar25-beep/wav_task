import editdistance

def group_similar(words):
    groups = []

    for w in words:
        placed = False
        for g in groups:
            if editdistance.eval(w, g[0]) <= 2:
                g.append(w)
                placed = True
                break
        if not placed:
            groups.append([w])

    return [list(set(g)) for g in groups]


def build_lattice(outputs):
    tokenized = [o.split() for o in outputs]
    max_len = max(len(t) for t in tokenized)

    lattice = []

    for i in range(max_len):
        words = []

        for t in tokenized:
            if i < len(t):
                words.append(t[i])

        lattice.append(group_similar(words))

    return lattice


def lattice_match(ref, lattice):
    ref_words = ref.split()
    errors = 0

    for i, w in enumerate(ref_words):
        if i >= len(lattice):
            errors += 1
            continue

        if not any(w in group for group in lattice[i]):
            errors += 1

    return errors / len(ref_words)


if __name__ == "__main__":
    outputs = [
        "उसने चौदह किताबें खरीदीं",
        "उसने 14 किताबे खरीदी",
        "उसने चौदा पुस्तकें खरीदी"
    ]

    lat = build_lattice(outputs)
    print(lat)