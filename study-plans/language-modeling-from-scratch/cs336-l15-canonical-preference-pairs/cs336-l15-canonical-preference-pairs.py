def canonical_preference_pairs(records: list) -> dict:
    pairs = []

    for r in records:
        candidates = sorted(r["candidates"], key=lambda x: x["rank"])

        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                pairs.append({
                    "prompt_id": r["prompt_id"],
                    "winner_id": candidates[i]["id"],
                    "loser_id": candidates[j]["id"]
                })

    return {"pairs": pairs}