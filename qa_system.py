import re


STOP_WORDS = {
    "what", "when", "where", "who", "why", "how", "many", "much",
    "does", "did", "do", "is", "are", "was", "were", "the", "a",
    "an", "in", "on", "at", "to", "of", "for", "and", "or", "this",
    "that", "there", "video", "happening", "happen", "shown", "show",
    "me", "please", "can", "you", "it", "with", "which"
}


def tokens(text):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {word for word in words if word not in STOP_WORDS and len(word) > 2}


def answer_question(question, events):
    if not events:
        return "I could not find analyzed events to answer this question."

    q = question.lower().strip()

    if any(term in q for term in ["first", "start", "beginning"]):
        event = events[0]
        return (
            f"At approximately {event['start']:.1f} seconds, "
            f"the detected activity is {event['activity']}. "
            f"The frame description is: {event['caption']}"
        )

    if any(term in q for term in ["last", "end", "finally"]):
        event = events[-1]
        return (
            f"Near {event['start']:.1f} seconds, "
            f"the detected activity is {event['activity']}. "
            f"The frame description is: {event['caption']}"
        )

    # Handle timestamp questions such as "What happens at 00:30?"
    match = re.search(r"(\d{1,2}):(\d{2})", q)
    if match:
        target = int(match.group(1)) * 60 + int(match.group(2))
        event = min(
            events,
            key=lambda item: 0 if item["start"] <= target <= item["end"]
            else min(abs(target - item["start"]), abs(target - item["end"]))
        )
        return (
            f"The closest analyzed segment is {event['start']:.1f}–"
            f"{event['end']:.1f} seconds. VideoMAE detects "
            f"{event['activity']}. The frame description is: {event['caption']}"
        )

    query_terms = tokens(question)
    scored = []
    for event in events:
        text = " ".join([
            event["activity"],
            event["caption"],
            " ".join(item["label"] for item in event.get("alternatives", []))
        ])
        overlap = len(query_terms & tokens(text))
        scored.append((overlap, event))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_event = scored[0]

    if best_score == 0:
        overview = "; ".join(
            f"{e['start']:.1f}s: {e['activity']} — {e['caption']}"
            for e in events[:5]
        )
        return (
            "I could not find enough matching details to answer that precisely. "
            "Here are the analyzed events: " + overview
        )

    return (
        f"The most relevant analyzed segment is {best_event['start']:.1f}–"
        f"{best_event['end']:.1f} seconds. The detected activity is "
        f"{best_event['activity']}. The frame description is: "
        f"{best_event['caption']}. "
        "This answer is based on sampled frames, not a full human-level "
        "understanding of every moment."
    )
