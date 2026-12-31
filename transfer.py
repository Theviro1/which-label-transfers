"""Predict label sources from prior associations (Eq. 1 of Which Label Transfers?)."""

# Appendix F uses this pair of permutations within each 16-item group.
OBSERVATIONS = (1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8)
NAMES = (6, 11, 13, 8, 7, 12, 15, 2, 14, 5, 3, 9, 0, 10, 4, 1)


def sources(learn, query):
    """For every query, return the training item that shared its old code.

    Codes can be any hashable objects. The study uses one occurrence of
    each code per input type. An ambiguous match has no unique prediction.
    """
    learn, query = tuple(learn), tuple(query)
    owner = {code: item for item, code in enumerate(learn)}
    if not learn or len(learn) != len(owner) or len(query) != len(owner) or set(query) != owner.keys():
        raise ValueError("Both inputs must contain the same distinct codes once each.")
    return tuple(owner[code] for code in query)


def cue_grid(learn_shift, query_shift):
    """Four predicted sources per item in own/own, own/shift, shift/own, shift/shift order."""
    own = tuple(range(len(learn_shift)))
    return tuple(zip(own, sources(own, query_shift),
                     sources(learn_shift, own), sources(learn_shift, query_shift)))


if __name__ == "__main__":
    print("Item 0 | both own, test shifted, learning shifted, both shifted")
    print("Teach observations, query names:", cue_grid(OBSERVATIONS, NAMES)[0])
    print("Teach names, query observations:", cue_grid(NAMES, OBSERVATIONS)[0])
