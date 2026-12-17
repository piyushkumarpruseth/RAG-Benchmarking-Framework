import math

def precision_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    correct = 0

    for doc_id in retrieved_ids[:k]:
        if doc_id in relevant:
            correct += 1

    return correct / k


def recall_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    if len(relevant) == 0:
        return 0

    correct = 0
    for doc_id in retrieved_ids[:k]:
        if doc_id in relevant:
            correct += 1

    return correct / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)

    for position, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1 / position

    return 0


def dcg(scores):
    total = 0

    for position, score in enumerate(scores, start=1):
        total += score / math.log2(position + 1)

    return total


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    actual_scores = []
    for doc_id in retrieved_ids[:k]:
        actual_scores.append(1 if doc_id in relevant else 0)

    ideal_scores = [1] * min(len(relevant), k)
    ideal_scores += [0] * (k - len(ideal_scores))

    best_score = dcg(ideal_scores)

    if best_score == 0:
        return 0

    return dcg(actual_scores) / best_score
