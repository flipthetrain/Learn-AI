#!/usr/bin/env python3
"""Learn-AI interactive curriculum.

Walks you through the repo module by module: read a short lesson, follow links to
the papers / videos / code in this repo, take a quiz, try a hands-on activity,
then move on to the next topic. Progress is saved in .learn_progress.json.

    python learn.py              # continue where you left off
    python learn.py --list       # show all modules and your progress
    python learn.py --module rag # jump to a module by id (or number)
    python learn.py --tutor      # enable the optional AI tutor (Claude or Ollama)
    python learn.py --reset      # clear saved progress
    python learn.py --validate   # check every module file (for contributors)

Requires Python 3.11+ (uses the built-in tomllib). No other dependencies.
The optional AI tutor uses the `anthropic` package or a local Ollama server.
"""

import argparse
import json
import os
import re
import shutil
import sys
import textwrap
import urllib.request
import webbrowser

if sys.version_info < (3, 11):
    sys.exit("learn.py needs Python 3.11 or newer (for tomllib).")
import tomllib

ROOT = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.join(ROOT, "curriculum", "modules")
PROGRESS_FILE = os.path.join(ROOT, ".learn_progress.json")
LEVELS = ["High School", "Undergraduate", "Practitioner", "Graduate", "Doctoral"]
PASS_MARK = 0.7

exception_log = os.path.join(ROOT, "learn_exceptions.txt")

def log_exception(e):
    with open(exception_log, "a") as f:
        f.write(repr(e) + "\n")


# ── Terminal helpers ──────────────────────────────────────────────────────────

COLOR = sys.stdout.isatty() and os.getenv("NO_COLOR") is None
if COLOR and os.name == "nt":
    os.system("")  # enables ANSI colour codes in the classic Windows console

def _c(code, s):
    return f"\033[{code}m{s}\033[0m" if COLOR else s

bold   = lambda s: _c("1", s)
dim    = lambda s: _c("2", s)
green  = lambda s: _c("32", s)
red    = lambda s: _c("31", s)
yellow = lambda s: _c("33", s)
cyan   = lambda s: _c("36", s)

def width():
    return min(shutil.get_terminal_size((88, 24)).columns, 100)

def rule(title=""):
    w = width()
    if title:
        line = f"── {title} " + "─" * max(0, w - len(title) - 4)
    else:
        line = "─" * w
    print(cyan(line))

def wrap(text, indent=""):
    """Wrap prose but keep code blocks, bullets and blank lines intact."""
    out, in_code = [], False
    for para in text.strip("\n").split("\n"):
        if para.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code or para.startswith("    ") or not para.strip():
            out.append(indent + para if para.strip() else "")
            continue
        m = re.match(r"^(\s*(?:[-*]|\d+\.)\s+)", para)
        sub = " " * len(m.group(1)) if m else ""
        out.append(inline(textwrap.fill(para, width=width() - 2, initial_indent=indent,
                                        subsequent_indent=indent + sub)))
    return "\n".join(out)

def inline(s):
    """Render **bold** and `code` (markers are wrapped first, so lines stay short)."""
    s = re.sub(r"\*\*(.+?)\*\*", lambda m: bold(m.group(1)), s, flags=re.S)
    return re.sub(r"`([^`]+)`", lambda m: cyan(m.group(1)), s)

def ask(prompt, default=""):
    try:
        ans = input(prompt)
    except EOFError:
        print()
        return "q"
    return ans.strip() or default

def pause():
    ask(dim("  (press Enter to continue) "))


# ── Modules ───────────────────────────────────────────────────────────────────

def load_modules():
    mods = []
    for name in sorted(os.listdir(MODULE_DIR)):
        if not name.endswith(".toml"):
            continue
        with open(os.path.join(MODULE_DIR, name), "rb") as f:
            m = tomllib.load(f)
        m["_file"] = name
        mods.append(m)
    mods.sort(key=lambda m: m["order"])
    return mods

def validate(mods):
    """Check structure, quiz answers and that every local resource exists."""
    problems, ids, orders = [], set(), set()
    for m in mods:
        where = m["_file"]
        for key in ("id", "order", "level", "title", "summary", "lesson", "quiz", "activity"):
            if key not in m:
                problems.append(f"{where}: missing '{key}'")
        if m.get("id") in ids:
            problems.append(f"{where}: duplicate id {m.get('id')}")
        if m.get("order") in orders:
            problems.append(f"{where}: duplicate order {m.get('order')}")
        ids.add(m.get("id")); orders.add(m.get("order"))
        if m.get("level") not in LEVELS:
            problems.append(f"{where}: level must be one of {LEVELS}")
        for r in m.get("resources", []):
            if "path" in r and not os.path.exists(os.path.join(ROOT, r["path"])):
                problems.append(f"{where}: resource path not found: {r['path']}")
            if "path" not in r and "url" not in r:
                problems.append(f"{where}: resource '{r.get('title')}' needs path or url")
        quiz = m.get("quiz", [])
        if len(quiz) < 3:
            problems.append(f"{where}: needs at least 3 quiz questions")
        for i, q in enumerate(quiz, 1):
            t = q.get("type")
            if t == "choice":
                ch = q.get("choices", [])
                if len(ch) < 2 or not isinstance(q.get("answer"), int) or not 0 <= q["answer"] < len(ch):
                    problems.append(f"{where}: quiz {i}: 'answer' must index into 'choices'")
            elif t == "short":
                if not q.get("accept"):
                    problems.append(f"{where}: quiz {i}: short answer needs 'accept' list")
            elif t == "open":
                if not q.get("model_answer"):
                    problems.append(f"{where}: quiz {i}: open question needs 'model_answer'")
            else:
                problems.append(f"{where}: quiz {i}: type must be choice, short or open")
            if not q.get("question"):
                problems.append(f"{where}: quiz {i}: missing 'question'")
            if not q.get("explain"):
                problems.append(f"{where}: quiz {i}: missing 'explain'")
        for a in m.get("activity", []):
            if not a.get("title") or not a.get("steps"):
                problems.append(f"{where}: activity needs 'title' and 'steps'")
    return problems


# ── Progress ──────────────────────────────────────────────────────────────────

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"modules": {}, "current": None}

def save_progress(p):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(p, f, indent=2)

def mstate(progress, mid):
    return progress["modules"].setdefault(mid, {"read": False, "best": None, "passed": False, "activities": []})

def status_icon(st):
    if st["passed"]:
        return green("✓")
    if st["read"] or st["best"] is not None:
        return yellow("…")
    return dim("·")

def next_module(mods, progress):
    for m in mods:
        if not mstate(progress, m["id"])["passed"]:
            return m
    return None


# ── Optional AI tutor ─────────────────────────────────────────────────────────

class Tutor:
    """Grades open answers and answers questions. Claude or local Ollama."""

    GRADE_SCHEMA = {
        "type": "object",
        "properties": {
            "correct": {"type": "boolean"},
            "feedback": {"type": "string"},
        },
        "required": ["correct", "feedback"],
        "additionalProperties": False,
    }

    def __init__(self, provider, model, client=None, base_url=None):
        self.provider, self.model, self.client, self.base_url = provider, model, client, base_url

    def label(self):
        return f"{self.provider} ({self.model})"

    @classmethod
    def setup(cls, interactive=True):
        choice = os.getenv("LEARN_TUTOR", "").lower()
        if not choice and interactive:
            print(wrap("The AI tutor grades free-text answers and answers your questions. "
                       "Use Claude (needs an Anthropic API key) or a local model through Ollama."))
            choice = ask("  Tutor: [c]laude, [o]llama, or [n]one? [n] ", "n").lower()
            choice = {"c": "anthropic", "o": "ollama"}.get(choice[:1], "off")
        if choice in ("anthropic", "claude"):
            try:
                import anthropic
            except ImportError:
                print(red("  The 'anthropic' package is not installed: pip install anthropic"))
                return None
            key = os.getenv("ANTHROPIC_API_KEY") or ask("  Enter your Anthropic API key: ")
            model = os.getenv("LEARN_CLAUDE_MODEL", "claude-opus-5-5")
            return cls("anthropic", model, client=anthropic.Anthropic(api_key=key))
        if choice == "ollama":
            base = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            if not base.startswith("http"):
                base = "http://" + base
            model = os.getenv("LEARN_OLLAMA_MODEL") or (ask("  Ollama model [qwen3:8b]: ", "qwen3:8b") if interactive else "qwen3:8b")
            return cls("ollama", model, base_url=base)
        return None

    def _call(self, system, user, schema=None):
        if self.provider == "anthropic":
            output_config = {"effort": "low"}
            if schema:
                output_config["format"] = {"type": "json_schema", "schema": schema}
            # fallbacks="default": if a safety classifier declines, the API retries on a fallback model
            resp = self.client.beta.messages.create(
                model=self.model, max_tokens=16000, system=system,
                output_config=output_config,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                messages=[{"role": "user", "content": user}],
            )
            if resp.stop_reason == "refusal":
                raise RuntimeError("the tutor declined to answer this request")
            return "".join(b.text for b in resp.content if b.type == "text")
        body = {"model": self.model, "stream": False, "think": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["format"] = schema
        req = urllib.request.Request(f"{self.base_url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["message"]["content"]

    def grade(self, module, q, answer):
        system = (
            "You are a supportive but rigorous tutor grading a learner's answer in an AI/ML course. "
            "Mark it correct if it captures the key idea of the model answer, even if worded "
            "differently or incomplete in minor details. Feedback: 2-4 sentences, say what was right, "
            "what was missing or wrong, and one tip. Address the learner as 'you'."
        )
        user = (f"MODULE: {module['title']}\n\nQUESTION:\n{q['question']}\n\n"
                f"MODEL ANSWER:\n{q['model_answer']}\n\nLEARNER ANSWER:\n{answer}")
        return json.loads(self._call(system, user, self.GRADE_SCHEMA))

    def answer(self, module, question):
        system = (
            "You are a friendly tutor for a self-paced AI/LLM curriculum. Answer the learner's "
            "question clearly and concisely (under 250 words unless they ask for more), at the "
            f"level of the module ({module['level']}). Use plain text, no markdown headings. "
            "If useful, suggest a small experiment they can run.\n\n"
            f"Current module: {module['title']}\n\nModule lesson:\n{module['lesson']}"
        )
        return self._call(system, question)


# ── Screens ───────────────────────────────────────────────────────────────────

def show_list(mods, progress):
    done = sum(mstate(progress, m["id"])["passed"] for m in mods)
    print(bold(f"\nLearn-AI curriculum   {done}/{len(mods)} modules passed\n"))
    nxt = next_module(mods, progress)
    for level in LEVELS:
        lm = [m for m in mods if m["level"] == level]
        if not lm:
            continue
        print(cyan(level))
        for m in lm:
            st = mstate(progress, m["id"])
            score = f"  best {st['best']:.0%}" if st["best"] is not None else ""
            arrow = yellow(" ← next") if nxt and m["id"] == nxt["id"] else ""
            print(f"  {status_icon(st)} {m['order']:>2}. {m['title']} {dim('[' + m['id'] + ']')}{dim(score)}{arrow}")
        print()

def show_lesson(m, progress):
    rule(f"Module {m['order']}: {m['title']}")
    print(dim(f"  {m['level']}  ·  ~{m.get('minutes', 30)} min\n"))
    print(wrap(m["lesson"], "  "))
    if m.get("key_points"):
        print(bold("\n  Key points"))
        for k in m["key_points"]:
            print(wrap(f"- {k}", "  "))
    show_resources(m)
    mstate(progress, m["id"])["read"] = True
    save_progress(progress)

def show_resources(m):
    res = m.get("resources", [])
    if not res:
        return
    print(bold("\n  Go deeper"))
    for i, r in enumerate(res, 1):
        loc = r.get("path") or r.get("url")
        kind = r.get("kind", "link")
        print(wrap(f"{i}. [{kind}] {r['title']}", "  "))
        print(dim(f"       {loc}"))
        if r.get("note"):
            print(wrap(r["note"], "       "))
    print(dim("\n  Open one with [o] from the module menu."))

def open_resource(m):
    res = m.get("resources", [])
    if not res:
        print("  No resources for this module.")
        return
    n = ask(f"  Open which resource (1-{len(res)})? ")
    if not n.isdigit() or not 1 <= int(n) <= len(res):
        return
    r = res[int(n) - 1]
    target = r.get("url") or os.path.join(ROOT, r["path"])
    if r.get("path") and os.path.isdir(target):
        print(f"  Folder: {target}")
        readme = next((os.path.join(target, f) for f in os.listdir(target) if f.lower() == "readme.md"), None)
        if readme:
            print(f"  Start with: {readme}")
        return
    ok = webbrowser.open(target if r.get("url") else "file://" + target)
    print(f"  {'Opened' if ok else 'Open this yourself'}: {target}")

def normalize(s):
    s = s.lower().replace("²", "2").replace("³", "3")
    return re.sub(r"[^a-z0-9.+\-]+", " ", s).strip()

def short_answer_ok(answer, accepted):
    """Exact match for short answers (numbers, acronyms); whole-phrase match inside
    a longer answer for terms of 4+ characters, e.g. 'it uses the chain rule'."""
    na = normalize(answer)
    for acc in accepted:
        nacc = normalize(acc)
        if na == nacc:
            return True
        if len(nacc) >= 4 and re.search(rf"(?<![\w-]){re.escape(nacc)}(?![\w-])", na):
            return True
    return False

def run_quiz(m, progress, tutor):
    quiz = m["quiz"]
    rule(f"Quiz: {m['title']}")
    print(dim(f"  {len(quiz)} questions · pass mark {PASS_MARK:.0%} · type 'skip' to skip, 'q' to quit the quiz\n"))
    score = 0
    for i, q in enumerate(quiz, 1):
        print(bold(wrap(f"Q{i}. {q['question']}", "  ")))
        correct = None
        if q["type"] == "choice":
            for j, c in enumerate(q["choices"]):
                print(wrap(f"{chr(97 + j)}) {c}", "     "))
            a = ask("  > ").lower()
            if a == "q":
                print("  Quiz abandoned.")
                return
            if a != "skip":
                correct = a[:1] == chr(97 + q["answer"])
                if not correct:
                    print(red(f"  ✗ The answer is {chr(97 + q['answer'])}) {q['choices'][q['answer']]}"))
        elif q["type"] == "short":
            a = ask("  > ")
            if a.lower() == "q":
                print("  Quiz abandoned.")
                return
            if a.lower() != "skip":
                correct = short_answer_ok(a, q["accept"])
                if not correct:
                    print(red(f"  ✗ Expected: {q['accept'][0]}"))
        else:  # open
            print(dim("  (Answer in a sentence or two. Finish with an empty line.)"))
            lines = []
            while True:
                line = ask("  > ")
                if not line:
                    break
                lines.append(line)
                if line.lower() in ("q", "skip") and len(lines) == 1:
                    break
            a = " ".join(lines).strip()
            if a.lower() == "q":
                print("  Quiz abandoned.")
                return
            if a and a.lower() != "skip":
                if tutor:
                    try:
                        print(dim(f"  grading with {tutor.label()}..."))
                        g = tutor.grade(m, q, a)
                        correct = bool(g["correct"])
                        print(wrap(f"Tutor: {g['feedback']}", "  "))
                    except Exception as e:
                        log_exception(e)
                        print(red(f"  Tutor unavailable ({e}); self-grade instead."))
                if correct is None:
                    print(bold("  Model answer:"))
                    print(wrap(q["model_answer"], "    "))
                    correct = ask("  Did your answer capture the key idea? [y/n] ").lower().startswith("y")
        if correct:
            score += 1
            print(green("  ✓ Correct"))
        elif correct is None:
            print(dim("  skipped"))
        print(wrap(dim(q["explain"]), "  "))
        print()
    pct = score / len(quiz)
    st = mstate(progress, m["id"])
    st["best"] = max(pct, st["best"] or 0)
    passed = pct >= PASS_MARK
    st["passed"] = st["passed"] or passed
    save_progress(progress)
    rule()
    msg = f"  Score: {score}/{len(quiz)} ({pct:.0%})"
    print(green(msg + "  PASSED") if passed else yellow(msg + f"  (need {PASS_MARK:.0%}; re-read the lesson and try again)"))
    return passed

def run_activities(m, progress):
    acts = m.get("activity", [])
    st = mstate(progress, m["id"])
    for i, a in enumerate(acts, 1):
        done = a["title"] in st["activities"]
        rule(f"Activity {i}/{len(acts)}: {a['title']}" + (" ✓" if done else ""))
        if a.get("goal"):
            print(wrap(a["goal"], "  ") + "\n")
        for j, s in enumerate(a["steps"], 1):
            print(wrap(f"{j}. {s}", "  "))
        if a.get("experiment"):
            print(bold("\n  Experiment further"))
            for e in a["experiment"]:
                print(wrap(f"- {e}", "  "))
        if a.get("reflect"):
            print(bold("\n  Reflect"))
            print(wrap(a["reflect"], "  "))
        print()
        if not done and ask("  Mark this activity done? [y/N] ").lower().startswith("y"):
            st["activities"].append(a["title"])
            save_progress(progress)

def ask_tutor(m, tutor):
    if not tutor:
        print(wrap("The AI tutor is off. Restart with `python learn.py --tutor` "
                   "(or set LEARN_TUTOR=anthropic / ollama)."))
        return
    print(dim(f"  Ask {tutor.label()} about '{m['title']}'. Empty line to return."))
    while True:
        qtext = ask(bold("  you> "))
        if not qtext or qtext.lower() == "q":
            return
        try:
            print(dim("  thinking..."))
            print(wrap(tutor.answer(m, qtext), "  ") + "\n")
        except Exception as e:
            log_exception(e)
            print(red(f"  Tutor error: {e}"))
            return

def module_menu(m, mods, progress, tutor):
    progress["current"] = m["id"]
    save_progress(progress)
    show_lesson(m, progress)
    while True:
        st = mstate(progress, m["id"])
        state = green("passed") if st["passed"] else ("best " + f"{st['best']:.0%}" if st["best"] is not None else "not attempted")
        tut = "  [t]utor" if tutor else ""
        print(cyan(f"\n  [{m['order']}] {m['title']} · quiz {state}"))
        c = ask(f"  [l]esson  [q]uiz  [a]ctivity  [o]pen resource{tut}  [n]ext  [p]rev  [m]enu  e[x]it > ").lower()[:1]
        idx = mods.index(m)
        if c == "l":
            show_lesson(m, progress)
        elif c == "q":
            if run_quiz(m, progress, tutor):
                print(wrap("Nice work. Try the activity, then press [n] to move on.", "  "))
        elif c == "a":
            run_activities(m, progress)
        elif c == "o":
            open_resource(m)
        elif c == "t":
            ask_tutor(m, tutor)
        elif c == "n":
            if idx + 1 >= len(mods):
                print(green("  That was the last module. Congratulations!"))
                continue
            if not st["passed"] and not ask("  You haven't passed this quiz yet. Move on anyway? [y/N] ").lower().startswith("y"):
                continue
            return mods[idx + 1]
        elif c == "p":
            if idx > 0:
                return mods[idx - 1]
        elif c == "m":
            return "menu"
        elif c in ("x", "e"):
            return None

def main_menu(mods, progress, tutor):
    while True:
        show_list(mods, progress)
        nxt = next_module(mods, progress)
        default = progress.get("current") or (nxt["id"] if nxt else mods[0]["id"])
        c = ask(f"  Module number or id to open [Enter = {default}], [l]ist, e[x]it > ", default)
        if c.lower() in ("x", "q", "exit"):
            return
        if c.lower() == "l":
            continue
        m = find_module(mods, c)
        if not m:
            print(red(f"  No module '{c}'."))
            continue
        while isinstance(m, dict):
            m = module_menu(m, mods, progress, tutor)
        if m is None:
            return

def find_module(mods, key):
    for m in mods:
        if key == m["id"] or key == str(m["order"]):
            return m
    return None


def main():
    ap = argparse.ArgumentParser(description="Interactive Learn-AI curriculum")
    ap.add_argument("--list", action="store_true", help="list modules and progress")
    ap.add_argument("--module", help="open a module by id or number")
    ap.add_argument("--tutor", action="store_true", help="enable the optional AI tutor")
    ap.add_argument("--reset", action="store_true", help="clear saved progress")
    ap.add_argument("--validate", action="store_true", help="check all module files")
    args = ap.parse_args()

    mods = load_modules()
    if args.validate:
        problems = validate(mods)
        for p in problems:
            print(red("  " + p))
        print(f"{len(mods)} modules, {sum(len(m.get('quiz', [])) for m in mods)} quiz questions, "
              f"{len(problems)} problem(s)")
        sys.exit(1 if problems else 0)
    if args.reset:
        if ask("Delete all saved progress? [y/N] ").lower().startswith("y") and os.path.exists(PROGRESS_FILE):
            os.remove(PROGRESS_FILE)
            print("Progress cleared.")
        return

    progress = load_progress()
    if args.list:
        show_list(mods, progress)
        return

    print(bold("\nWelcome to Learn-AI"))
    print(wrap("Each module has a short lesson, links into this repo's papers, videos and "
               "code, a quiz, and a hands-on activity. Pass the quiz to unlock the next "
               "suggestion. Your progress is saved automatically.", "  "))
    tutor = Tutor.setup(interactive=True) if (args.tutor or os.getenv("LEARN_TUTOR")) else None
    if tutor:
        print(green(f"  AI tutor: {tutor.label()}"))

    if args.module:
        m = find_module(mods, args.module)
        if not m:
            sys.exit(f"No module '{args.module}'. Try --list.")
        while isinstance(m, dict):
            m = module_menu(m, mods, progress, tutor)
        if m != "menu":
            return
    main_menu(mods, progress, tutor)
    print("\nProgress saved. Run `python learn.py` to pick up where you left off.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgress saved. Bye!")
    except Exception as e:
        print(f"An error occurred. See {exception_log} for details.")
        log_exception(e)
        raise
