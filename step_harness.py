#!/usr/bin/env python3
"""
STEP-Bench harness: run a text-only model (e.g. a DeepSeek-R1 distill) on
Puzzle 2 or Puzzle 3 of https://papirmeisterrachel-turing.github.io/gamestudy/ through a JSON
matrix instead of pixels.

How it works:
    1. Playwright opens the live puzzle page in a browser. (Microsoft Playwright: https://playwright.dev/python/)
    2. Each turn the harness reads the grid off the page and turns it into a
       JSON matrix (see ENCODINGS below).
    3. The matrix, the model's own notes and the recent history go to the
       model as one user message (see THE PROMPT below).
    4. The model answers with {"notes": ..., "action": ...}; the harness
       presses that key on the page and records what changed.
    5. Every turn is logged to runs/<run>/turns.jsonl.

Requirements:
    Python 3.9+, `pip install playwright`, and `playwright install
    chromium`
    The model is reached over any OpenAI-compatible /chat/completions
    endpoint (Ollama, vLLM, LM Studio, llama.cpp server, Together, ...).

Examples
    # look at the exact prompt the model would get on turn 1, no model needed
    python stepbench_harness.py --puzzle 2 --print-prompt

    # run a model
    python stepbench_harness.py --puzzle 3 --model deepseek-r1:14b \
        --api-base http://localhost:11434/v1

    # same run without the notes scratchpad
    python stepbench_harness.py --puzzle 3 --model deepseek-r1:14b --scratchpad off

    # no model: random key presses, or a fixed key sequence
    python stepbench_harness.py --puzzle 2 --agent random
    python stepbench_harness.py --puzzle 2 --agent script --script "down,down,up"
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# PUZZLES
# =============================================================================

SITE = "https://papirmeisterrachel-turing.github.io/gamestudy/"

PUZZLES = {
    "2": {
        "page": "game2new.html",
        "keys": ["up", "down", "left", "right"],
        "has_borders": True,   # cells can have thick solid / dotted outlines
        "semantic_extras": (
            '"avatar_color" is the avatar\'s current color and "goal_color" is '
            "the color of the goal's outline."
        ),
    },
    "3": {
        "page": "game3.html",
        "keys": ["up", "down", "left", "right", "space"],
        "has_borders": False,
        "semantic_extras": (
            '"selected_piece_cells" lists the [row, col] cells of the movable '
            "piece that is currently selected (drawn grey on screen)."
        ),
    },
}

# What the model says -> what Playwright presses.
KEY_TO_PLAYWRIGHT = {
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "space": "Space",
}

KEY_ALIASES = {
    "arrowup": "up", "arrowdown": "down", "arrowleft": "left",
    "arrowright": "right", "spacebar": "space", "spacekey": "space",
}

# Hex colors the two puzzles draw with -> the name the model sees.
# Names follow the puzzle source where it names them. Unknown colors are
# passed through as their hex string.
COLOR_NAMES = {
    "#ffffff": "white",
    "#d3d3d3": "grey",
    "#666666": "darkgrey",
    "#ddcc77": "yellow",
    "#cc6677": "pink",
    "#add8e6": "blue",
    "#88ccee": "skyblue",
    "#44aa99": "teal",
    "#bbcc33": "lime",
    "#332288": "violet",
    "#882255": "magenta",
    "#ff5f15": "orange",
    "#ff9b4f": "orange",
}

# =============================================================================
# THE PROMPT
#
# One self-contained user message per turn. No system prompt and no chat
# history: DeepSeek recommends putting every instruction in the user turn for
# R1, and rebuilding the message each turn keeps the context size fixed no
# matter how long the run gets. The model's <think> text is never fed back;
# what carries over is its "notes" field and the recent-history lines.
#
# The wording is deliberately as bare as the page itself: it quotes the
# on-screen instruction and explains the matrix format, and says nothing
# about rules or the objective.
# =============================================================================

PROMPT = """\
You are playing a puzzle game shown on a {size}x{size} grid of cells. The only instruction on screen is:

"{on_screen_text}"

Nothing else is explained. Work out what each kind of cell does and what the objective is by pressing keys and watching how the grid responds. The game has several levels, and a level counter is shown on screen.

HOW YOU SEE THE GRID
{encoding_help}

KEYS
{keys_help}

MEMORY
{memory_help}

REPLY FORMAT
Think it through, then end your reply with one JSON object and nothing after it:
{reply_example}

CURRENT TURN
Level counter: {level}
Key presses so far: {total_presses} in total, {level_presses} on this level
{notes_block}
Recent history (oldest first):
{history}

Current screen:
{screen}
"""

# --- SCRATCHPAD --------------------------------------------------------------
# --scratchpad on  (default) the model keeps a "notes" field that is handed
#                  back to it on the next turn.
# --scratchpad off no notes: the recent-history lines are the model's only
#                  memory. Everything else in the prompt is identical, so the
#                  two conditions differ in this one thing.
# This is separate from R1's own <think> reasoning, which happens inside a
# single reply either way and is never carried between turns.

MEMORY_WITH_SCRATCHPAD = (
    "You will not remember this turn later. Only two things carry over to "
    "your next turn: the recent history shown below, and your own notes. "
    'Each turn, rewrite "notes" as your full current understanding: what '
    "each kind of cell seems to do, what you think the objective is, what "
    "you have ruled out, and what you plan to try next. Anything you leave "
    "out of notes is lost. Keep notes under %d characters."
)

MEMORY_WITHOUT_SCRATCHPAD = (
    "You will not remember this turn later. The only thing that carries over "
    "to your next turn is the recent history shown below."
)

MATRIX_HELP = (
    'The screen is given as a JSON matrix "grid": a list of rows, top row '
    "first, and each row lists its cells from left to right. When a cell is "
    "referred to by position, row 1 is the top row and col 1 is the leftmost "
    "column."
)

# --- ENCODINGS ---------------------------------------------------------------
# visual   (default) each cell says only what a person would see: fill color,
#          plus outline where the page draws one. Nothing in it tells the
#          model what a cell does. In Puzzle 3 the goal is invisible on screen
#          and so is absent here too.
# semantic the site's own generateGameStateMatrix() letters with the site's
#          own legend ("G: Goal - destination ...", "T: Toggle ...", "M:
#          Movable piece"). Much easier: it hands the model the roles of the
#          cells and, in Puzzle 3, the hidden goal position.


def encoding_help(puzzle: str, encoding: str, legend: Dict[str, str]) -> str:
    cfg = PUZZLES[puzzle]
    lines = [MATRIX_HELP]
    if encoding == "visual":
        lines.append("Each cell is a string describing how that cell looks:")
        lines.append(
            '- a color name alone, such as "white" or "teal": a cell filled '
            'with that color ("white" is the blank background)'
        )
        if cfg["has_borders"]:
            lines.append(
                '- "COLOR[X-border]": a cell filled with COLOR that has a '
                "thick solid outline of color X"
            )
            lines.append(
                '- "COLOR[dotted-border]": a cell filled with COLOR that has '
                "a thick dotted dark-grey outline"
            )
        lines.append(
            "The matrix records appearance only. It does not say what "
            "anything does."
        )
    else:
        lines.append("Each cell is one letter. The letters mean:")
        for letter, meaning in legend.items():
            lines.append('- "%s": %s' % (letter, meaning))
        lines.append(cfg["semantic_extras"])
    return "\n".join(lines)


def keys_help(keys: List[str], keys_per_turn: int) -> str:
    quoted = ", ".join('"%s"' % k for k in keys if k != "space")
    text = "The keys are %s (the arrow keys)" % quoted
    if "space" in keys:
        text += ' and "space" (the space bar)'
    text += ". "
    if keys_per_turn == 1:
        text += "Each turn you press exactly one key. "
    else:
        text += (
            "Each turn you press between 1 and %d keys; they are pressed in "
            "the order you give and you are shown what each one did. "
            % keys_per_turn
        )
    text += "A key press that changes nothing is still information."
    return text


def reply_example(keys: List[str], keys_per_turn: int, scratchpad: bool) -> str:
    options = " | ".join(keys)
    notes = '"notes": "<your updated notes>", ' if scratchpad else ""
    if keys_per_turn == 1:
        return '{%s"action": "<%s>"}' % (notes, options)
    return '{%s"actions": ["<%s>", ...]}' % (notes, options)


def screen_json(obs: Dict[str, Any]) -> str:
    """The observation as JSON, one grid row per line so columns line up."""
    rows = ",\n".join("    " + json.dumps(row) for row in obs["grid"])
    parts = ['  "level": %d' % obs["level"], '  "grid": [\n%s\n  ]' % rows]
    for key, value in obs["extras"].items():
        parts.append("  %s: %s" % (json.dumps(key), json.dumps(value)))
    return "{\n" + ",\n".join(parts) + "\n}"


def build_prompt(
    puzzle: str,
    encoding: str,
    obs: Dict[str, Any],
    notes: str,
    history: List[str],
    total_presses: int,
    level_presses: int,
    keys_per_turn: int,
    notes_limit: int,
    scratchpad: bool,
) -> str:
    keys = PUZZLES[puzzle]["keys"]
    if scratchpad:
        memory_help = MEMORY_WITH_SCRATCHPAD % notes_limit
        notes_block = "\nYour notes from last turn:\n%s\n" % (notes or "(none yet)")
    else:
        memory_help = MEMORY_WITHOUT_SCRATCHPAD
        notes_block = ""
    return PROMPT.format(
        size=len(obs["grid"]),
        on_screen_text=obs["on_screen_text"],
        encoding_help=encoding_help(puzzle, encoding, obs["legend"]),
        keys_help=keys_help(keys, keys_per_turn),
        memory_help=memory_help,
        reply_example=reply_example(keys, keys_per_turn, scratchpad),
        level=obs["level"],
        total_presses=total_presses,
        level_presses=level_presses,
        notes_block=notes_block,
        history="\n".join(history) if history else "(no key presses yet)",
        screen=screen_json(obs),
    )


# =============================================================================
# THE BROWSER SIDE
# =============================================================================

# Runs inside the page. Reads what is drawn (inline styles are the values the
# page just set, so CSS transitions cannot give half-way colors) plus the
# page's own state variables for level/transition tracking and the semantic
# encoding.
SNAPSHOT_JS = r"""
() => {
  const cells = document.querySelectorAll('#grid .cell');
  const size = Math.round(Math.sqrt(cells.length));
  const look = [];
  for (let y = 1; y <= size; y++) {
    const row = [];
    for (let x = 1; x <= size; x++) {
      const el = document.getElementById(`cell-${x}-${y}`);
      const cs = getComputedStyle(el);
      const pick = (k) => el.style[k] || cs[k];
      row.push({
        fill: pick('backgroundColor'),
        borderStyle: pick('borderTopStyle'),
        borderWidth: parseFloat(pick('borderTopWidth')) || 0,
        borderColor: pick('borderTopColor'),
      });
    }
    look.push(row);
  }
  const done = currentLevelIndex >= levels.length;
  const busy = !done && (
    (typeof isTransitioning !== 'undefined' && isTransitioning) ||
    (typeof checkWinCondition === 'function' && checkWinCondition())
  );
  let extras = {};
  if ('avatarColor' in gameState) {
    extras = { avatar_color: gameState.avatarColor, goal_color: gameState.goalColor };
  } else if (Array.isArray(gameState.chunks)) {
    const chunk = gameState.chunks[gameState.selectedChunkIndex];
    extras = { selected_piece_cells: chunk ? chunk.map(([x, y]) => [y, x]) : [] };
  }
  const instr = document.getElementById('instructions');
  const label = document.getElementById('dash-level');
  const card = document.querySelector('.completion-overlay:not(.quit-overlay) .completion-card');
  return {
    look, done, busy, extras,
    levelIndex: currentLevelIndex,
    levelCount: levels.length,
    levelLabel: label ? label.textContent : null,
    instructions: instr ? instr.innerText : '',
    endText: card ? card.innerText : '',
    matrix: generateGameStateMatrix(),
    legend: sessionData.legend || {},
  };
}
"""


def color_name(css: str) -> str:
    """'rgb(173, 216, 230)' or '#ADD8E6' -> 'blue' (or the hex if unknown)."""
    css = (css or "").strip().lower()
    m = re.match(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", css)
    if m:
        css = "#%02x%02x%02x" % tuple(int(g) for g in m.groups())
    if css in ("", "transparent"):
        return "white"
    return COLOR_NAMES.get(css, css)


def visual_cell(cell: Dict[str, Any]) -> str:
    token = color_name(cell["fill"])
    if cell["borderWidth"] >= 4:           # thin 1px lines are just the gridlines
        if cell["borderStyle"] == "dotted":
            token += "[dotted-border]"
        else:
            token += "[%s-border]" % color_name(cell["borderColor"])
    return token


def diff(before: Dict[str, Any], after: Dict[str, Any]) -> List[str]:
    """Human-readable list of what differs between two observations."""
    out = []
    for r, (row_a, row_b) in enumerate(zip(before["grid"], after["grid"]), 1):
        for c, (a, b) in enumerate(zip(row_a, row_b), 1):
            if a != b:
                out.append('row %d col %d "%s" -> "%s"' % (r, c, a, b))
    for key in after["extras"]:
        a, b = before["extras"].get(key), after["extras"][key]
        if a != b:
            out.append("%s %s -> %s" % (key, json.dumps(a), json.dumps(b)))
    return out


def changes_text(changes: List[str], limit: int = 14) -> str:
    if not changes:
        return "nothing changed"
    shown = ", ".join(changes[:limit])
    if len(changes) > limit:
        shown += ", and %d more cells" % (len(changes) - limit)
    return shown


class PuzzleEnv:
    """The live puzzle page, driven through Playwright."""

    def __init__(self, puzzle: str, encoding: str, site: str, headless: bool, allow_upload: bool, settle_ms: int):
        self.puzzle = puzzle
        self.encoding = encoding
        self.url = site.rstrip("/") + "/" + PUZZLES[puzzle]["page"]
        self.headless = headless
        self.allow_upload = allow_upload
        self.settle_ms = settle_ms
        self._pw = None
        self._browser = None
        self.page = None

    def open(self) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            sys.exit("Playwright is not installed. Run: pip install playwright")
        self._pw = sync_playwright().start()
        launch: Dict[str, Any] = {"headless": self.headless}
        self._browser = self._pw.chromium.launch(**launch)
        context = self._browser.new_context(viewport={"width": 1280, "height": 900})
        self.page = context.new_page()
        self.page.route("**/*", self._guard)
        self.page.on("dialog", lambda dialog: dialog.dismiss())
        self.page.goto(self.url, wait_until="load")
        self.page.wait_for_selector("#grid .cell")

    def _guard(self, route) -> None:
        url = route.request.url
        # Puzzle 2 polls a local agent server on port 5000 for key presses.
        # Cut that off so nothing but this harness can press keys.
        if "localhost:5000" in url or "127.0.0.1:5000" in url:
            route.abort()
        # On completion the page uploads its session log to the study's S3
        # bucket. Model runs stay out of the participant data unless asked.
        elif "execute-api" in url and not self.allow_upload:
            route.abort()
        else:
            route.continue_()

    def close(self) -> None:
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()

    def _raw(self) -> Dict[str, Any]:
        return self.page.evaluate(SNAPSHOT_JS)

    def _obs(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        if self.encoding == "visual":
            grid = [[visual_cell(c) for c in row] for row in raw["look"]]
            extras: Dict[str, Any] = {}
        else:
            grid = raw["matrix"]
            extras = raw["extras"]
        return {
            "level": min(raw["levelIndex"] + 1, raw["levelCount"]),
            "level_index": raw["levelIndex"],
            "level_count": raw["levelCount"],
            "done": raw["done"],
            "grid": grid,
            "extras": extras,
            "legend": raw["legend"],
            "on_screen_text": " ".join(raw["instructions"].split()),
            "end_text": " ".join(raw["endText"].split()),
        }

    def observe(self) -> Dict[str, Any]:
        return self._obs(self._raw())

    def press(self, key: str) -> Dict[str, Any]:
        """Press one key and report what happened on screen."""
        before = self.observe()
        self.page.keyboard.press(KEY_TO_PLAYWRIGHT[key])
        self.page.wait_for_timeout(self.settle_ms)
        raw = self._raw()
        after = self._obs(raw)
        result: Dict[str, Any] = {
            "key": key,
            "changes": diff(before, after),
            "animation": [],        # changes the page made by itself afterwards
            "event": None,
            "level_advanced": False,
            "done": False,
            "screen_after_press": after,
        }

        # A solved level plays out over 0.8s (Puzzle 2) to 3.5s (Puzzle 3)
        # before the next grid loads. Wait it out, keeping any frames that a
        # person would have seen on the way.
        last = after
        deadline = time.monotonic() + 20
        while raw["busy"] and time.monotonic() < deadline:
            self.page.wait_for_timeout(100)
            raw = self._raw()
            frame = self._obs(raw)
            same_level = frame["level_index"] == before["level_index"]
            if same_level and not frame["done"] and frame["grid"] != last["grid"]:
                result["animation"].append(diff(last, frame))
                last = frame
        if last is not after or raw["levelIndex"] != before["level_index"]:
            self.page.wait_for_timeout(150)

        final = self.observe()
        result["screen"] = final
        if final["done"]:
            result["done"] = True
            result["event"] = (
                'A ripple animation played, then the screen showed: "%s"'
                % (final["end_text"] or "Congratulations!")
            )
        elif final["level_index"] != before["level_index"]:
            result["level_advanced"] = True
            result["event"] = (
                "A ripple animation played, the grid faded out, and a new "
                "grid appeared. The level counter now reads %d." % final["level"]
            )
        return result

    def goto_level(self, level: int) -> None:
        self.page.evaluate(
            "(i) => { currentLevelIndex = i; loadLevel(i); }", level - 1
        )
        self.page.wait_for_timeout(200)

    def site_log(self) -> Any:
        """The page's own session log, in the format human runs are saved in."""
        return self.page.evaluate("() => sessionData")

    def screenshot(self, path: Path) -> None:
        self.page.screenshot(path=str(path))


def history_line(n: int, level: int, result: Dict[str, Any]) -> str:
    line = '#%d (level %d) pressed "%s": %s' % (
        n, level, result["key"], changes_text(result["changes"]))
    for step in result["animation"]:
        line += "; then, with no key pressed, " + changes_text(step)
    if result["event"]:
        line += ". " + result["event"]
    return line


# =============================================================================
# THE MODEL SIDE
# =============================================================================

def split_thinking(message: Dict[str, Any]) -> Tuple[str, str]:
    """Separate R1's reasoning from its answer.

    Servers differ: some return reasoning in `reasoning_content` (vLLM,
    DeepSeek API) or `reasoning` (Ollama, OpenRouter); others leave it inline
    as <think>...</think>, sometimes without the opening tag because the chat
    template already supplied it.
    """
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    content = message.get("content") or ""
    if "</think>" in content:
        head, _, content = content.rpartition("</think>")
        reasoning = (reasoning + "\n" + head.replace("<think>", "")).strip()
    elif "<think>" in content:
        # Thinking never closed: the reply was cut off before any answer.
        content, _, tail = content.partition("<think>")
        reasoning = (reasoning + "\n" + tail).strip()
    return reasoning, content.strip()


def find_action_json(text: str) -> Optional[Dict[str, Any]]:
    """The last JSON object in `text` that has an action field."""
    decoder = json.JSONDecoder()
    found = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and ("action" in obj or "actions" in obj):
            found = obj
    return found


def normalize_key(value: Any) -> str:
    if value == " ":
        return "space"
    key = re.sub(r"[\s_\-]", "", str(value)).lower()
    return KEY_ALIASES.get(key, key)


def parse_reply(answer: str, keys: List[str], keys_per_turn: int
                ) -> Tuple[List[str], Optional[str], Optional[str]]:
    """-> (key presses, notes or None, error or None)"""
    obj = find_action_json(answer)
    if obj is None:
        return [], None, "no JSON object with an action was found"
    raw = obj.get("actions", obj.get("action"))
    if not isinstance(raw, list):
        raw = [raw]
    presses = [normalize_key(k) for k in raw]
    bad = [k for k in presses if k not in keys]
    if not presses or bad:
        return [], None, "action must be one of: %s" % ", ".join(keys)
    notes = obj.get("notes")
    if not isinstance(notes, str):
        notes = None
    return presses[:keys_per_turn], notes, None


class LLMAgent:
    """Any OpenAI-compatible /chat/completions endpoint, via the stdlib."""

    def __init__(self, args: argparse.Namespace, keys: List[str]):
        self.args = args
        self.keys = keys
        self.url = args.api_base.rstrip("/") + "/chat/completions"
        self.api_key = os.environ.get(args.api_key_env, "")
        self.extra_body = json.loads(args.extra_body) if args.extra_body else {}

    def _call(self, prompt: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.args.temperature,
            "top_p": self.args.top_p,
            "max_tokens": self.args.max_tokens,
        }
        if self.args.seed is not None:
            body["seed"] = self.args.seed
        body.update(self.extra_body)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        data = json.dumps(body).encode("utf-8")

        last_error = "unknown error"
        for attempt in range(4):
            if attempt:
                time.sleep(2 ** attempt)
            request = urllib.request.Request(self.url, data=data, headers=headers)
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.args.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", "replace")[:500]
                last_error = "HTTP %d: %s" % (err.code, detail)
                if err.code == 429 or err.code >= 500:
                    continue
                raise RuntimeError(last_error)
            except (urllib.error.URLError, socket.timeout, TimeoutError) as err:
                last_error = str(err)
                continue
            choice = payload["choices"][0]
            reasoning, answer = split_thinking(choice.get("message", {}))
            return {
                "reasoning": reasoning,
                "answer": answer,
                "finish_reason": choice.get("finish_reason"),
                "usage": payload.get("usage"),
                "latency_s": round(time.monotonic() - started, 2),
            }
        raise RuntimeError("model endpoint failed: " + last_error)

    def decide(self, prompt: str) -> Optional[Dict[str, Any]]:
        attempts = []
        ask = prompt
        for _ in range(self.args.reply_retries + 1):
            reply = self._call(ask)
            presses, notes, error = parse_reply(
                reply["answer"], self.keys, self.args.keys_per_turn)
            reply["error"] = error
            attempts.append(reply)
            if not error:
                break
            cut_off = " Your reply was cut off; think more briefly." \
                if reply["finish_reason"] == "length" else ""
            ask = (prompt + "\nYour previous reply could not be used (%s).%s "
                   "End your reply with the JSON object exactly as specified."
                   % (error, cut_off))
        return {"presses": presses, "notes": notes, "attempts": attempts}


class RandomAgent:
    def __init__(self, args: argparse.Namespace, keys: List[str]):
        self.keys = keys
        self.rng = random.Random(args.seed)

    def decide(self, prompt: str) -> Optional[Dict[str, Any]]:
        return {"presses": [self.rng.choice(self.keys)], "notes": None, "attempts": []}


class ScriptAgent:
    """Presses a fixed, comma-separated key sequence, then stops the run."""

    def __init__(self, args: argparse.Namespace, keys: List[str]):
        self.queue = [normalize_key(k) for k in args.script.split(",") if k.strip()]
        bad = [k for k in self.queue if k not in keys]
        if bad:
            sys.exit("--script has keys this puzzle does not use: %s" % bad)

    def decide(self, prompt: str) -> Optional[Dict[str, Any]]:
        if not self.queue:
            return None
        return {"presses": [self.queue.pop(0)], "notes": None, "attempts": []}


# =============================================================================
# THE RUN LOOP
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a text-only model on STEP-Bench Puzzle 2 or 3.")
    p.add_argument("--puzzle", required=True, choices=sorted(PUZZLES))
    p.add_argument("--encoding", default="visual", choices=["visual", "semantic"],
                   help="visual: what a person sees (default). semantic: the "
                        "site's own letter matrix and legend, which gives away "
                        "cell roles.")

    g = p.add_argument_group("agent")
    g.add_argument("--agent", default="llm", choices=["llm", "random", "script"])
    g.add_argument("--script", default="", help='for --agent script, e.g. "down,down,space"')
    g.add_argument("--model", help="model name as the endpoint knows it")
    g.add_argument("--api-base", default="http://localhost:11434/v1",
                   help="OpenAI-compatible base URL (default: local Ollama)")
    g.add_argument("--api-key-env", default="STEPBENCH_API_KEY",
                   help="name of the environment variable holding the API key")
    g.add_argument("--temperature", type=float, default=0.6)   # DeepSeek's R1 advice
    g.add_argument("--top-p", type=float, default=0.95)
    g.add_argument("--max-tokens", type=int, default=8192,
                   help="reply budget, thinking included")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--timeout", type=int, default=900, help="seconds per model call")
    g.add_argument("--extra-body", default="",
                   help="JSON merged into every request, for server-specific options")
    g.add_argument("--reply-retries", type=int, default=2,
                   help="re-asks when a reply has no usable action")

    g = p.add_argument_group("prompt")
    g.add_argument("--scratchpad", default="on", choices=["on", "off"],
                   help="on: the model keeps notes that are handed back each "
                        "turn (default). off: recent history is its only memory.")
    g.add_argument("--history", type=int, default=15,
                   help="how many past key presses the model is shown")
    g.add_argument("--notes-limit", type=int, default=1200, help="characters")
    g.add_argument("--keys-per-turn", type=int, default=1,
                   help="max key presses per model call (1 = feedback after every key)")
    g.add_argument("--print-prompt", action="store_true",
                   help="print the first prompt and exit without calling a model")

    g = p.add_argument_group("limits")
    g.add_argument("--max-presses-per-level", type=int, default=200)
    g.add_argument("--on-budget", default="stop", choices=["stop", "skip"],
                   help="when a level's budget runs out: end the run, or load the next level")
    g.add_argument("--start-level", type=int, default=1)

    g = p.add_argument_group("browser")
    g.add_argument("--site", default=SITE)
    g.add_argument("--headed", action="store_true", help="show the browser window")
    g.add_argument("--settle-ms", type=int, default=80,
                   help="pause after each key press before reading the page")
    g.add_argument("--screenshots", action="store_true",
                   help="save a screenshot after every key press")
    g.add_argument("--allow-upload", action="store_true",
                   help="let the page upload its session log to the study's S3 "
                        "bucket on completion (blocked by default)")

    p.add_argument("--out", default="runs", help="directory for run logs")
    args = p.parse_args()
    if args.agent == "llm" and not args.model and not args.print_prompt:
        p.error("--model is required with --agent llm")
    if args.agent == "script" and not args.script:
        p.error("--script is required with --agent script")
    return args


def main() -> None:
    args = parse_args()
    keys = PUZZLES[args.puzzle]["keys"]
    scratchpad = args.scratchpad == "on"
    agent ={"llm": LLMAgent, "random": RandomAgent, "script": ScriptAgent}[args.agent](args, keys)

    env = PuzzleEnv(args.puzzle, args.encoding, args.site, not args.headed, args.allow_upload, args.settle_ms)
    env.open()

    run_dir = None
    turns_file = None
    if not args.print_prompt:
        label = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model or args.agent)
        label += "_pad-" + args.scratchpad
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(args.out) / ("puzzle%s_%s_%s" % (args.puzzle, label, stamp))
        run_dir.mkdir(parents=True)
        if args.screenshots:
            (run_dir / "screenshots").mkdir()
        (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
        turns_file = (run_dir / "turns.jsonl").open("w")

    notes = ""
    history: List[str] = []
    levels: Dict[int, Dict[str, Any]] = {}
    total_presses = 0
    turn = 0
    unusable_in_a_row = 0
    stop_reason = "completed"
    started = time.monotonic()

    try:
        if args.start_level > 1:
            env.goto_level(args.start_level)
        obs = env.observe()

        while not obs["done"]:
            level = obs["level"]
            stats = levels.setdefault(level, {"presses": 0, "turns": 0, "solved": False})

            if stats["presses"] >= args.max_presses_per_level:
                if args.on_budget == "skip" and level < obs["level_count"]:
                    env.goto_level(level + 1)
                    history.append("(The game moved on to level %d.)" % (level + 1))
                    obs = env.observe()
                    continue
                stop_reason = "key-press budget used up on level %d" % level
                break

            prompt = build_prompt(
                args.puzzle, args.encoding, obs, notes, history[-args.history:],
                total_presses, stats["presses"], args.keys_per_turn, args.notes_limit,
                scratchpad)
            if args.print_prompt:
                print(prompt)
                return

            decision = agent.decide(prompt)
            if decision is None:
                stop_reason = "script finished"
                break
            turn += 1
            stats["turns"] += 1
            record: Dict[str, Any] = {
                "turn": turn, "level": level, "prompt": prompt,
                "attempts": decision["attempts"], "presses": decision["presses"],
                "notes": decision["notes"], "results": [],
            }

            if not decision["presses"]:
                unusable_in_a_row += 1
                turns_file.write(json.dumps(record) + "\n")
                turns_file.flush()
                print("turn %d  level %d  no usable action" % (turn, level))
                if unusable_in_a_row >= 5:
                    stop_reason = "5 turns in a row without a usable action"
                    break
                continue
            unusable_in_a_row = 0
            if scratchpad and decision["notes"] is not None:
                notes = decision["notes"][:args.notes_limit]

            for key in decision["presses"]:
                result = env.press(key)
                total_presses += 1
                stats["presses"] += 1
                history.append(history_line(total_presses, level, result))
                record["results"].append(result)
                if args.screenshots:
                    env.screenshot(run_dir / "screenshots" / ("%05d.png" % total_presses))
                print("turn %d  %s" % (turn, history[-1]))
                if result["level_advanced"] or result["done"]:
                    stats["solved"] = True
                    break               # the rest were planned for the old grid

            turns_file.write(json.dumps(record) + "\n")
            turns_file.flush()
            obs = env.observe()

    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        if run_dir is not None:
            summary = {
                "puzzle": args.puzzle,
                "model": args.model,
                "agent": args.agent,
                "encoding": args.encoding,
                "scratchpad": args.scratchpad,
                "stop_reason": stop_reason,
                "turns": turn,
                "key_presses": total_presses,
                "levels": levels,
                "levels_solved": sum(1 for s in levels.values() if s["solved"]),
                "wall_time_s": round(time.monotonic() - started, 1),
                "final_notes": notes,
            }
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            try:
                (run_dir / "site_log.json").write_text(json.dumps(env.site_log(), indent=2))
            except Exception:
                pass                    # page already gone; the turn log is complete
            turns_file.close()
            print("\n%s. Logs in %s" % (stop_reason, run_dir))
        env.close()


if __name__ == "__main__":
    main()
