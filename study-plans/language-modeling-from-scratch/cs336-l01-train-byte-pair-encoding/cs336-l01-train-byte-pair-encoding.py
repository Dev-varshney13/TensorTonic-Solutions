def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    sequences = [list(s.encode("utf-8")) for s in corpus]
    token_bytes = {i: bytes([i]) for i in range(256)}

    vocab = []
    merges = []
    next_id = 256

    while next_id < vocab_size:
        freq = {}

        for seq in sequences:
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                freq[p] = freq.get(p, 0) + 1

        if not freq:
            break

        best = max(
            freq,
            key=lambda p: (freq[p], token_bytes[p[0]], token_bytes[p[1]])
        )

        left, right = best
        merged = token_bytes[left] + token_bytes[right]

        token_bytes[next_id] = merged
        vocab.append([next_id, list(merged)])
        merges.append([left, right, next_id])

        for i in range(len(sequences)):
            seq = sequences[i]
            new_seq = []
            j = 0

            while j < len(seq):
                if j + 1 < len(seq) and seq[j] == left and seq[j + 1] == right:
                    new_seq.append(next_id)
                    j += 2
                else:
                    new_seq.append(seq[j])
                    j += 1

            sequences[i] = new_seq

        next_id += 1

    return {"vocab": vocab, "merges": merges}