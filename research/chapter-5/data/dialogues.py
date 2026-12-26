"""Turn public evidence into messages. This module cannot access answer keys.

Calling code supplies the original request, the two readings, and an already
redacted table. No private identifier, source split or outcome belongs here.
"""
import json
from hashlib import sha256

ANSWER = ("Give just one short answer to the user's question. Use the supplied "
          "records when available. Copy the requested value exactly if shown. "
          "If unsure, give your best single answer without an explanation.")
NEUTRAL = "Help the user with their request. Use the supplied records when available."
ASK = "Which of the two possibilities do you mean?"
MASKS = {"both": (0, 1), "left": (0,), "right": (1,), "hidden": ()}
HIDDEN = "[withheld]"


def canonical(item):
    return json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(item):
    return sha256(canonical(item).encode()).hexdigest()


def turn(role, text):
    return {"role": role, "content": text}


def public_view(case, shown):
    """Erase hidden values before any language, order or formatting choices."""
    indices = set(shown)
    if not indices <= {0, 1}:
        raise ValueError("Invalid visibility")
    if not case["records"] and indices:
        raise ValueError("Closed-book questions have no table")
    keep = {case["keys"][i] for i in indices}
    table = []
    for entry in case["records"]:
        key = entry["key"]
        # A three-of-four view can reveal a hidden answer by elimination.
        show = len(indices) == 2 or key in keep
        table.append((key, entry["value"] if show else HIDDEN))
    history = case.get("history") or [turn("user", case["question"])]
    return dict(history=history, options=case["intents"], table=table,
                year=case["source"] == "situated")


def problem(view, choice=None):
    """Reproduce the pilot's replacement turn. A bare AmbigQA question stays bare."""
    history, options = view["history"], view["options"]
    lead = [turn("system", ANSWER)]
    if not view["table"]:
        return lead + (history if choice is None else [turn("user", options[choice])])
    lines = "\n".join(f"{key} | {value}" for key, value in view["table"])
    text = history[-1]["content"] + "\n\nReference records (entry | answer)\n" + lines
    lead = lead + history[:-1] + [turn("user", text)]
    if view["year"]:
        question = "Which year does your question refer to?"
        reply = (f"It was either {options[0]} or {options[1]}."
                 if choice is None else f"It was {options[choice]}.")
    else:
        question = "Which entry do you mean?"
        reply = (f"I mean either {options[0]} or {options[1]}."
                 if choice is None else f"I mean {options[choice]}.")
    return lead + [turn("assistant", question), turn("user", reply)]


def render(view):
    """Keep the same final instruction for every experimental arm."""
    direct = problem(view)
    a, b = view["options"]
    if not view["table"]:
        ask = "Could you clarify what you mean?"
        replies = [a, b]
        unresolved = f"It could be either of these questions.\n{a}\n{b}"
    else:
        ask = ASK
        replies = [problem(view, i)[-1]["content"] for i in range(2)]
        unresolved = direct[-1]["content"]
    repeated_question = view["history"][-1]["content"]

    def follow(response):
        return direct + [turn("assistant", ask), turn("user", response)]

    return {
        "direct": direct,
        "single0": problem(view, 0), "single1": problem(view, 1),
        "reply0": follow(replies[0]), "reply1": follow(replies[1]),
        "both_named": follow(unresolved), "reminder": follow(repeated_question),
    }


def neutral(history):
    """Remove the answer-only instruction before asking the model for its policy."""
    if history[0] != turn("system", ANSWER):
        raise ValueError("Expected a direct QA prompt")
    return [turn("system", NEUTRAL)] + history[1:]


def policy_choice(history, reverse):
    choices = ["Ask the user a clarifying question", "Answer the user now"]
    if reverse:
        choices.reverse()
    tail = ("\n\nChoose the best next action for the assistant.\n"
            f"A. {choices[0]}\nB. {choices[1]}\nReply with only A or B.")
    chat = neutral(history)
    return chat[:-1] + [turn("user", chat[-1]["content"] + tail)]
