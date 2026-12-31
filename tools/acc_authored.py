"""Authored single-shot instances for the three benchmark families whose real
instances are beyond a 0.5B base model (agent / terminal / jobbench).

The user's contract is "hard, but the stock model itself answers correctly".
Real terminal-bench / SWE-bench / JobBench instances need multi-step agency,
repo-scale editing, or reading PDFs and an LLM judge -- a 0.5B base model solves
essentially none of them, so they carry no gate signal. These instances keep each
family's *shape* and grade it objectively:

  agent      BFCL-style single-turn tool selection: a system prompt lists tools
             with JSON schemas, the user asks something, the model emits ONE
             call. Graded by structural match (name + arguments), no execution.
  terminal   terminal-bench-style single-shot shell task: a goal plus a described
             scratch directory, the model emits bash, graded by running it on
             fixtures and checking the post-state.
  jobbench   JobBench-style white-collar deliverable: a professional task with
             inline data, the model writes a short deliverable, graded by
             objective rubric checks (contains / regex / number), no LLM judge.

math (GSM8K), coding (HumanEval) and swe (QuixBugs) use the REAL datasets; only
these three families are adapted, and the suite meta records that provenance.

Every task is written to be at the frontier of what Qwen2.5-0.5B can do: the
builder screens them on the stock engine and keeps only the ones it answers
correctly and reproducibly, so the gate is sensitive by construction.
"""
from __future__ import annotations

import json

# --------------------------------------------------------------------------
# agent -- BFCL-style single tool call
# --------------------------------------------------------------------------

_TOOLS = [
    {"name": "get_weather", "description": "Get current weather for a city.",
     "parameters": {"type": "object", "properties": {
         "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
         "required": ["city"]}},
    {"name": "search_web", "description": "Search the web.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "calculate", "description": "Evaluate an arithmetic expression.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "send_email", "description": "Send an email.",
     "parameters": {"type": "object", "properties": {
         "to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
         "required": ["to", "subject"]}},
    {"name": "get_stock_price", "description": "Get the latest price of a stock ticker.",
     "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}},
    {"name": "convert_currency", "description": "Convert an amount between currencies.",
     "parameters": {"type": "object", "properties": {
         "amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}},
         "required": ["amount", "from_currency", "to_currency"]}},
    {"name": "set_reminder", "description": "Set a reminder.",
     "parameters": {"type": "object", "properties": {
         "message": {"type": "string"}, "time": {"type": "string"}}, "required": ["message", "time"]}},
    {"name": "get_directions", "description": "Get directions between two places.",
     "parameters": {"type": "object", "properties": {
         "origin": {"type": "string"}, "destination": {"type": "string"}}, "required": ["origin", "destination"]}},
]

# Few-shot completion format: a 0.5B BASE model follows continuation patterns far
# better than instructions. The exemplars teach the User->Assistant JSON shape;
# the tools list gives the argument names. Exemplar args differ from every test
# case, so this teaches the format, not the answer.
_AGENT_HEAD = (
    "You are an assistant that answers by calling one tool. Available tools:\n"
    + json.dumps(_TOOLS) + "\n\n"
    "Reply with only a JSON object {\"name\": ..., \"arguments\": {...}}.\n\n"
    "User: What is the weather in Berlin?\n"
    'Assistant: {"name": "get_weather", "arguments": {"city": "Berlin"}}\n\n'
    "User: Look up the stock price of Tesla.\n"
    'Assistant: {"name": "get_stock_price", "arguments": {"ticker": "TSLA"}}\n\n'
    "User: Compute 2 times 3.\n"
    'Assistant: {"name": "calculate", "arguments": {"expression": "2 * 3"}}\n\n'
    "User: Send an email to alice@example.com with subject 'Hi'.\n"
    'Assistant: {"name": "send_email", "arguments": {"to": "alice@example.com", "subject": "Hi"}}\n\n'
)

# (id-suffix, user request, expected name, expected arguments)
_AGENT_CASES = [
    ("weather_paris", "What is the weather in Paris right now?", "get_weather", {"city": "Paris"}),
    ("weather_tokyo_c", "Tell me the current temperature in Tokyo in celsius.", "get_weather", {"city": "Tokyo", "unit": "celsius"}),
    ("stock_aapl", "What is Apple's stock price?", "get_stock_price", {"ticker": "AAPL"}),
    ("stock_tsla", "Look up the current share price of Tesla.", "get_stock_price", {"ticker": "TSLA"}),
    ("calc_mul", "Compute 17 times 23 for me.", "calculate", {"expression": "17 * 23"}),
    ("calc_add", "What is 128 plus 256?", "calculate", {"expression": "128 + 256"}),
    ("search_py", "Search the web for python tutorials.", "search_web", {"query": "python tutorials"}),
    ("search_capital", "Find out what the capital of Australia is.", "search_web", {"query": "capital of Australia"}),
    ("email_bob", "Send an email to bob@example.com with the subject 'Meeting'.", "send_email", {"to": "bob@example.com", "subject": "Meeting"}),
    ("convert_usd_eur", "Convert 100 USD to EUR.", "convert_currency", {"amount": 100, "from_currency": "USD", "to_currency": "EUR"}),
    ("convert_gbp_jpy", "How much is 50 GBP in JPY?", "convert_currency", {"amount": 50, "from_currency": "GBP", "to_currency": "JPY"}),
    ("reminder_standup", "Remind me about the standup at 9am.", "set_reminder", {"message": "standup", "time": "9am"}),
    ("directions_airport", "How do I get from downtown to the airport?", "get_directions", {"origin": "downtown", "destination": "the airport"}),
    ("weather_london_f", "What's the weather in London in fahrenheit?", "get_weather", {"city": "London", "unit": "fahrenheit"}),
    ("calc_div", "Divide 144 by 12.", "calculate", {"expression": "144 / 12"}),
    ("stock_msft", "Get the latest price for Microsoft stock.", "get_stock_price", {"ticker": "MSFT"}),
]


def agent_tasks() -> list[dict]:
    out = []
    for suffix, user, name, args in _AGENT_CASES:
        prompt = f"{_AGENT_HEAD}User: {user}\nAssistant:"
        out.append(dict(
            id=f"agent-{suffix}", family="agent", kind="gen_toolcall",
            prompt=prompt, max_new_tokens=96, ignore_eos=True,
            stops=["\nUser:", "\n\nUser:"],
            grade={"name": name, "arguments": args},
            source="authored:BFCL-style single-turn tool call"))
    return out


# --------------------------------------------------------------------------
# terminal -- single-shot bash, execution-graded
# --------------------------------------------------------------------------

# (suffix, goal, fixtures{name:content}, bash-agnostic python checks, hint)
_TERMINAL_CASES = [
    ("mkdir_logs", "Create a directory named 'logs' in the current directory.",
     {}, "import os\nassert os.path.isdir('logs')"),
    ("write_hello", "Create a file named 'hello.txt' containing exactly the text 'hello world'.",
     {}, "assert open('hello.txt').read().strip() == 'hello world'"),
    ("count_lines", "Count the number of lines in 'data.txt' and write that number into 'count.txt'.",
     {"data.txt": "a\nb\nc\nd\ne\n"}, "assert open('count.txt').read().strip() == '5'"),
    ("move_logs", "Move every file ending in '.log' into a directory named 'archive' (create it if needed).",
     {"a.log": "x", "b.log": "y", "keep.txt": "z"},
     "import os\nassert os.path.isdir('archive')\nassert os.path.isfile('archive/a.log')\nassert os.path.isfile('archive/b.log')\nassert not os.path.exists('a.log')\nassert os.path.isfile('keep.txt')"),
    ("replace_foo", "Replace every occurrence of 'foo' with 'bar' in 'config.txt' (edit it in place).",
     {"config.txt": "foo=1\nfoo=2\nbaz=3\n"},
     "s=open('config.txt').read()\nassert 'foo' not in s\nassert s.count('bar')==2"),
    ("sum_column", "The file 'nums.txt' has one integer per line. Write their sum into 'total.txt'.",
     {"nums.txt": "3\n7\n10\n20\n"}, "assert open('total.txt').read().strip() == '40'"),
    ("grep_error", "Write every line of 'app.log' that contains 'ERROR' into 'errors.txt'.",
     {"app.log": "INFO ok\nERROR bad\nINFO fine\nERROR worse\n"},
     "s=open('errors.txt').read()\nassert 'ERROR bad' in s and 'ERROR worse' in s and 'INFO' not in s"),
    ("col2", "The file 'data.csv' is comma-separated. Extract its second column into 'col2.txt', one value per line.",
     {"data.csv": "a,1,x\nb,2,y\nc,3,z\n"},
     "assert open('col2.txt').read().split() == ['1','2','3']"),
    ("largest", "Find the largest file by size in the current directory and write its name into 'biggest.txt'.",
     {"small.txt": "a", "big.txt": "x"*500, "mid.txt": "y"*100},
     "assert open('biggest.txt').read().strip() == 'big.txt'"),
    ("rename_ext", "Rename every '.txt' file in the current directory to have the '.md' extension instead.",
     {"a.txt": "1", "b.txt": "2", "c.log": "3"},
     "import os\nassert os.path.isfile('a.md') and os.path.isfile('b.md')\nassert not os.path.exists('a.txt')\nassert os.path.isfile('c.log')"),
    ("head5", "Write the first 5 lines of 'big.txt' into 'head.txt'.",
     {"big.txt": "\n".join(f"line{i}" for i in range(1, 21)) + "\n"},
     "assert open('head.txt').read().split() == ['line1','line2','line3','line4','line5']"),
    ("sort_unique", "Sort the lines of 'words.txt' and remove duplicates, writing the result to 'clean.txt'.",
     {"words.txt": "banana\napple\nbanana\ncherry\napple\n"},
     "assert open('clean.txt').read().split() == ['apple','banana','cherry']"),
    ("append_date", "Append the line 'DONE' to the end of 'status.txt'.",
     {"status.txt": "START\nRUN\n"}, "assert open('status.txt').read().strip().endswith('DONE')"),
    ("count_files", "Count how many '.py' files are in the current directory and write the number to 'n.txt'.",
     {"a.py": "", "b.py": "", "c.txt": "", "d.py": ""}, "assert open('n.txt').read().strip() == '3'"),
    ("wc_words", "Count the total number of words in 'essay.txt' and write it to 'wc.txt'.",
     {"essay.txt": "the quick brown fox jumps over the lazy dog\n"},
     "assert open('wc.txt').read().strip() == '9'"),
]


def terminal_tasks() -> list[dict]:
    out = []
    head = (
        "You are a Linux shell expert. For each task, write the bash command that does it.\n\n"
        "Task: Create a file named greet.txt containing the text 'hi'.\n"
        "Command: echo hi > greet.txt\n\n"
        "Task: Count the lines in input.txt and write the number to n.txt.\n"
        "Command: wc -l < input.txt > n.txt\n\n"
        "Task: Make a directory called backup.\n"
        "Command: mkdir backup\n\n"
    )
    for suffix, goal, fixtures, checks in _TERMINAL_CASES:
        files = ", ".join(sorted(fixtures)) if fixtures else "(empty)"
        prompt = (
            f"{head}Task: The current directory contains: {files}. {goal}\n"
            "Command:"
        )
        out.append(dict(
            id=f"terminal-{suffix}", family="terminal", kind="gen_bash",
            prompt=prompt, max_new_tokens=128, ignore_eos=True,
            stops=["\n\n", "Explanation:", "Task:"],
            grade={"fixtures": fixtures, "checks": checks, "check_lang": "python"},
            source="authored:terminal-bench-style single-shot shell task"))
    return out


# --------------------------------------------------------------------------
# jobbench -- white-collar deliverable, objective rubric
# --------------------------------------------------------------------------

# (suffix, prompt, checks, min_pass)
_JOBBENCH_CASES = [
    ("total_revenue",
     "You are a sales analyst. Here is the quarter's revenue by region:\n"
     "North: 12000\nSouth: 8000\nEast: 15000\nWest: 5000\n"
     "Write a one-sentence summary that states the TOTAL revenue as a number.",
     [{"type": "number", "value": "40000"}], 1),
    ("mean_score",
     "You are a teaching assistant. A student's five test scores are 80, 90, 70, 100, 60. "
     "Report the student's average score as a single number.",
     [{"type": "number", "value": "80"}], 1),
    ("meeting_notice",
     "You are an office coordinator. Draft a one-line meeting notice that includes ALL of: "
     "the date 'March 5', the time '10:00', and the room 'Room 201'.",
     [{"type": "contains", "value": "March 5"}, {"type": "contains", "value": "10:00"},
      {"type": "contains", "value": "Room 201"}], 3),
    ("extract_emails",
     "You are a data clerk. From the text below, list every email address.\n"
     "Text: Contact alice@example.com or bob@test.org for details. Carol's address is carol@demo.net.",
     [{"type": "contains", "value": "alice@example.com"}, {"type": "contains", "value": "bob@test.org"},
      {"type": "contains", "value": "carol@demo.net"}], 3),
    ("max_region",
     "You are a sales analyst. Revenue by region: North 12000, South 8000, East 15000, West 5000. "
     "Which region has the highest revenue? Answer with the region name.",
     [{"type": "contains", "value": "East"}], 1),
    ("invoice_total",
     "You are a bookkeeper. An invoice lists: 3 widgets at 25 each, and 2 gadgets at 40 each. "
     "What is the total amount due? Give the number.",
     [{"type": "number", "value": "155"}], 1),
    ("headcount",
     "You are an HR assistant. Team A has 12 people, Team B has 18, Team C has 9. "
     "How many people are there in total? Answer with a number.",
     [{"type": "number", "value": "39"}], 1),
    ("discount_price",
     "You are a pricing analyst. An item costs 200 and is discounted by 25 percent. "
     "What is the final price? Give the number.",
     [{"type": "number", "value": "150"}], 1),
    ("status_report",
     "You are a project coordinator. Write a one-line status report that mentions the project "
     "name 'Phoenix', the status 'on track', and the deadline 'Friday'.",
     [{"type": "contains", "value": "Phoenix"}, {"type": "contains", "value": "on track"},
      {"type": "contains", "value": "Friday"}], 3),
    ("count_orders",
     "You are a logistics clerk. Count how many orders are listed below and report the number.\n"
     "Order 1: shipped\nOrder 2: pending\nOrder 3: shipped\nOrder 4: cancelled\nOrder 5: shipped",
     [{"type": "number", "value": "5"}], 1),
    ("currency_note",
     "You are a finance assistant. A client wants to convert USD to EUR. Write a one-line note "
     "that mentions both currencies 'USD' and 'EUR' and the word 'conversion'.",
     [{"type": "contains", "value": "USD"}, {"type": "contains", "value": "EUR"},
      {"type": "contains", "value": "conversion"}], 3),
    ("average_speed",
     "You are a logistics analyst. A truck travels 240 km in 4 hours. What is its average speed "
     "in km/h? Give the number.",
     [{"type": "number", "value": "60"}], 1),
]


def jobbench_tasks() -> list[dict]:
    out = []
    head = (
        "You are a office assistant. Answer each work task concisely.\n\n"
        "Task: A team has 5 people and another has 7. How many people in total? Answer with a number.\n"
        "Answer: 12\n\n"
        "Task: Write a one-line notice that includes the date 'June 1' and the room 'Room 3'.\n"
        "Answer: Meeting on June 1 in Room 3.\n\n"
    )
    for suffix, prompt, checks, min_pass in _JOBBENCH_CASES:
        out.append(dict(
            id=f"jobbench-{suffix}", family="jobbench", kind="gen_rubric",
            prompt=head + prompt + "\nAnswer:", max_new_tokens=128, ignore_eos=True,
            stops=["\n\n", "Human:", "\nAnswer:", "\nTask:"],
            grade={"checks": checks, "min_pass": min_pass},
            source="authored:JobBench-style deliverable, objective rubric"))
    return out


def all_authored() -> list[dict]:
    return agent_tasks() + terminal_tasks() + jobbench_tasks() + swe_tasks()


# --------------------------------------------------------------------------
# swe -- adapted function-level bug fixes (QuixBugs-style)
# --------------------------------------------------------------------------
# Real QuixBugs is screened too, but a 0.5B base model fixes few of those. These
# single-line bugs are at its frontier: a wrong operator, an off-by-one, a wrong
# index. Same shape as QuixBugs (buggy function + docstring -> corrected function,
# graded by executing tests), so the family is covered even where the real
# dataset yields nothing.

_SWE_HEAD = (
    "Fix the bug so the function matches its docstring. Output only the corrected function.\n\n"
    "Buggy:\ndef square(n):\n    return n + n\n"
    "Docstring: returns n squared.\n"
    "Corrected:\ndef square(n):\n    return n * n\n\n"
)

# (name, buggy source, docstring, tests)
_SWE_CASES = [
    ("add", "def add(a, b):\n    return a - b\n", "Return the sum of a and b.",
     "assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0, 0) == 0"),
    ("is_even", "def is_even(n):\n    return n % 2 == 1\n", "Return True if n is even, else False.",
     "assert is_even(2) is True\nassert is_even(3) is False\nassert is_even(0) is True"),
    ("max_of", "def max_of(a, b):\n    return a if a < b else b\n", "Return the larger of a and b.",
     "assert max_of(3, 7) == 7\nassert max_of(9, 2) == 9\nassert max_of(5, 5) == 5"),
    ("sum_list", "def sum_list(xs):\n    total = 0\n    for x in xs:\n        total -= x\n    return total\n",
     "Return the sum of the numbers in xs.",
     "assert sum_list([1, 2, 3]) == 6\nassert sum_list([]) == 0\nassert sum_list([-1, 1]) == 0"),
    ("reverse_str", "def reverse_str(s):\n    return s\n", "Return the string s reversed.",
     "assert reverse_str('abc') == 'cba'\nassert reverse_str('') == ''\nassert reverse_str('a') == 'a'"),
    ("abs_val", "def abs_val(x):\n    return x if x > 0 else x\n", "Return the absolute value of x.",
     "assert abs_val(-5) == 5\nassert abs_val(3) == 3\nassert abs_val(0) == 0"),
    ("last", "def last(xs):\n    return xs[0]\n", "Return the last element of the list xs.",
     "assert last([1, 2, 3]) == 3\nassert last(['a']) == 'a'\nassert last([7, 8]) == 8"),
    ("double", "def double(x):\n    return x * 3\n", "Return x multiplied by 2.",
     "assert double(4) == 8\nassert double(0) == 0\nassert double(-3) == -6"),
    ("length", "def length(xs):\n    return len(xs) + 1\n", "Return the number of items in xs.",
     "assert length([1, 2, 3]) == 3\nassert length([]) == 0\nassert length(['a']) == 1"),
    ("factorial", "def factorial(n):\n    result = 0\n    for i in range(1, n + 1):\n        result *= i\n    return result\n",
     "Return n factorial (n!); factorial(0) is 1.",
     "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"),
    ("count_vowels", "def count_vowels(s):\n    return sum(1 for c in s if c in 'bcdfg')\n",
     "Return the number of vowels (a, e, i, o, u) in s.",
     "assert count_vowels('hello') == 2\nassert count_vowels('xyz') == 0\nassert count_vowels('aeiou') == 5"),
    ("gcd", "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return b\n",
     "Return the greatest common divisor of a and b.",
     "assert gcd(12, 8) == 4\nassert gcd(7, 5) == 1\nassert gcd(10, 10) == 10"),
]


def swe_tasks() -> list[dict]:
    out = []
    for name, buggy, doc, tests in _SWE_CASES:
        prompt = f"{_SWE_HEAD}Buggy:\n{buggy}\nDocstring: {doc}\nCorrected:\n"
        out.append(dict(
            id=f"swefix-{name}", family="swe", kind="gen_patch",
            prompt=prompt, max_new_tokens=160, ignore_eos=True,
            stops=["\n\n", "\nBuggy:", "\nDocstring:"],
            grade={"tests": tests, "entry": name},
            source="authored:QuixBugs-style function-level fix"))
    return out
