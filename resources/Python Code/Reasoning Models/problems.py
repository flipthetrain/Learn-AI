# Shared problem set so every provider script answers the same questions.
# Each problem has a short, checkable answer so results can be compared in csv/.

PROBLEMS = [
    {
        "id": "p1",
        "question": (
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
            "How much does the ball cost, in cents?"
        ),
        "answer": "5",
    },
    {
        "id": "p2",
        "question": (
            "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it "
            "take 100 machines to make 100 widgets?"
        ),
        "answer": "5",
    },
    {
        "id": "p3",
        "question": (
            "How many times does the letter 'r' appear in the word 'strawberry'?"
        ),
        "answer": "3",
    },
    {
        "id": "p4",
        "question": (
            "Alice is older than Bob. Carol is younger than Bob. Dave is older than Alice. "
            "Who is the second youngest? Answer with just the name."
        ),
        "answer": "Bob",
    },
    {
        "id": "p5",
        "question": (
            "What is the smallest positive integer that leaves a remainder of 1 when divided "
            "by 2, 3, 4, 5 and 6, and is divisible by 7?"
        ),
        "answer": "301",
    },
]

ANSWER_INSTRUCTION = (
    "Solve the problem. End your reply with a final line of the form "
    "'ANSWER: <answer>' containing only the short answer."
)


def extract_answer(text):
    """Return the text after the last 'ANSWER:' marker, or '' if there is none."""
    for line in reversed(text.strip().splitlines()):
        if line.strip().upper().startswith("ANSWER:"):
            return line.split(":", 1)[1].strip().strip(".").strip()
    return ""


def is_correct(predicted, expected):
    return predicted.lower().replace("$", "").replace("cents", "").strip() == expected.lower()
