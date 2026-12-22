"""Stage 4: remove near-duplicates, then pick a varied top K."""
import numpy as np


def dedupe(vecs, scores, pixels, threshold):
    """Walk from the largest photo to the smallest (best score first when sizes are
    equal), so an original beats its WhatsApp copy. Keep a photo only if it is not
    too similar to one already kept. Returns {index: index of the kept photo it copies},
    where a kept photo points to itself."""
    owner, kept = {}, []
    for i in np.lexsort((-scores, -pixels)):
        i = int(i)
        if kept:
            sims = vecs[kept] @ vecs[i]   # vectors have length 1, so dot = cosine
            j = int(sims.argmax())
            if sims[j] >= threshold:
                owner[i] = kept[j]
                continue
        kept.append(i)
        owner[i] = i
    return owner


def mmr(vecs, scores, k, lam):
    """Maximal Marginal Relevance:
    value = lam * quality - (1 - lam) * similarity to the closest photo picked."""
    picked, left = [], list(range(len(scores)))
    while left and len(picked) < k:
        if picked:
            closest = (vecs[left] @ vecs[picked].T).max(axis=1)
        else:
            closest = np.zeros(len(left))
        value = lam * scores[left] - (1 - lam) * closest
        picked.append(left.pop(int(value.argmax())))
    return picked
