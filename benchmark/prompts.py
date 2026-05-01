"""
benchmark/prompts.py
18 prompts in 6 categories for benchmarking LLMs.
Each prompt is designed to produce a measurable, non-trivial response
(~200-500 tokens) so that tok/s measurements are meaningful.
Pure data -- zero dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Prompt:
    id: str                     # unique slug  e.g. "code_01"
    category: str               # "code" | "debug" | "reasoning" | "chat" | "summarization" | "multilingual"
    title: str                  # short human label
    text: str                   # the actual prompt sent to the model
    expected_min_tokens: int    # rough lower bound to validate a real response
    language: str = "en"        # prompt language

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
            "title": self.title,
            "text": self.text,
            "expected_min_tokens": self.expected_min_tokens,
            "language": self.language,
        }


# ---------------------------------------------------------------------------
#  CATEGORY : code  (3 prompts)
# ---------------------------------------------------------------------------

CODE_01 = Prompt(
    id="code_01",
    category="code",
    title="Date diff function",
    text=(
        "Write a Python function named `days_between` that takes two date strings "
        "in YYYY-MM-DD format and returns the number of days between them as an integer. "
        "Include a complete docstring (args, returns, raises), handle invalid date formats "
        "by raising a ValueError with a clear message, and add three usage examples in "
        "a `if __name__ == '__main__':` block."
    ),
    expected_min_tokens=120,
)

CODE_02 = Prompt(
    id="code_02",
    category="code",
    title="Sorting algorithm with tests",
    text=(
        "Implement merge sort in Python. Your answer must include: "
        "(1) the recursive `merge_sort(arr)` function with a docstring, "
        "(2) the helper `merge(left, right)` function, "
        "(3) a `TestMergeSort` class using `unittest.TestCase` with at least four test cases "
        "covering empty list, single element, already sorted, and reverse-sorted inputs."
    ),
    expected_min_tokens=150,
)

CODE_03 = Prompt(
    id="code_03",
    category="code",
    title="Class with inheritance",
    text=(
        "Write a Python class hierarchy for a simple bank account system. "
        "Create a base class `Account` with attributes `owner`, `balance`, and methods "
        "`deposit(amount)`, `withdraw(amount)` (raises `InsufficientFunds` if balance < amount), "
        "and `__repr__`. Then create `SavingsAccount(Account)` that adds an `interest_rate` "
        "attribute and an `apply_interest()` method. Include type hints and docstrings throughout."
    ),
    expected_min_tokens=180,
)

# ---------------------------------------------------------------------------
#  CATEGORY : debug  (3 prompts)
# ---------------------------------------------------------------------------

DEBUG_01 = Prompt(
    id="debug_01",
    category="debug",
    title="ZeroDivisionError fix",
    text=(
        "The following Python function crashes with ZeroDivisionError when the list is empty:\n\n"
        "```python\n"
        "def average(lst):\n"
        "    return sum(lst) / len(lst)\n"
        "```\n\n"
        "1. Explain exactly why the error occurs.\n"
        "2. Provide a fixed version that returns 0.0 for an empty list.\n"
        "3. Add a version that raises a descriptive ValueError instead.\n"
        "4. Write two unit tests (one for empty, one for normal input) using pytest."
    ),
    expected_min_tokens=150,
)

DEBUG_02 = Prompt(
    id="debug_02",
    category="debug",
    title="Stack trace analysis",
    text=(
        "Analyze the following Python stack trace and provide a complete diagnosis:\n\n"
        "```\n"
        "Traceback (most recent call last):\n"
        '  File "app.py", line 42, in process_users\n'
        "    send_email(user['email'])\n"
        '  File "app.py", line 17, in send_email\n'
        "    domain = address.split('@')[1]\n"
        "IndexError: list index out of range\n"
        "```\n\n"
        "1. Identify the root cause.\n"
        "2. Show what input value likely triggered this.\n"
        "3. Provide a corrected `send_email` function with input validation.\n"
        "4. Suggest a defensive strategy for the `process_users` caller."
    ),
    expected_min_tokens=160,
)

DEBUG_03 = Prompt(
    id="debug_03",
    category="debug",
    title="Async memory leak",
    text=(
        "Review the following async Python code and identify all bugs and issues:\n\n"
        "```python\n"
        "import asyncio\n\n"
        "cache = {}\n\n"
        "async def fetch_data(key: str) -> str:\n"
        "    if key in cache:\n"
        "        return cache[key]\n"
        "    await asyncio.sleep(0.1)  # simulate I/O\n"
        "    result = f'data_for_{key}'\n"
        "    cache[key] = result\n"
        "    return result\n\n"
        "async def main():\n"
        "    tasks = [fetch_data(f'key_{i}') for i in range(10000)]\n"
        "    results = await asyncio.gather(*tasks)\n"
        "    print(len(results))\n\n"
        "asyncio.run(main())\n"
        "```\n\n"
        "List every issue (memory, concurrency, scalability). "
        "Provide a production-ready fixed version with comments explaining each fix."
    ),
    expected_min_tokens=200,
)

# ---------------------------------------------------------------------------
#  CATEGORY : reasoning  (3 prompts)
# ---------------------------------------------------------------------------

REASONING_01 = Prompt(
    id="reasoning_01",
    category="reasoning",
    title="Fibonacci optimisation",
    text=(
        "A junior developer wrote this Fibonacci function:\n\n"
        "```python\n"
        "def fib(n):\n"
        "    if n <= 1: return n\n"
        "    return fib(n-1) + fib(n-2)\n"
        "```\n\n"
        "1. What is the time complexity? Explain with a recursion tree for n=5.\n"
        "2. Provide three progressively better implementations: memoization, "
        "bottom-up DP, and O(1) space iterative.\n"
        "3. For each version, state the time and space complexity.\n"
        "4. Which version would you choose for a web API endpoint serving 1000 req/s? Why?"
    ),
    expected_min_tokens=200,
)

REASONING_02 = Prompt(
    id="reasoning_02",
    category="reasoning",
    title="Architecture comparison",
    text=(
        "You are the tech lead for a new project expecting 10,000 daily active users "
        "with occasional spikes to 50,000. Compare two architectures:\n\n"
        "Option A: Monolithic FastAPI app + PostgreSQL + Redis cache, deployed on a single VPS.\n"
        "Option B: Microservices on Kubernetes + separate DB per service + API Gateway.\n\n"
        "Evaluate each on: development speed, operational complexity, cost at current scale, "
        "scalability ceiling, and team size requirements. "
        "End with a concrete recommendation for a 3-person startup team."
    ),
    expected_min_tokens=220,
)

REASONING_03 = Prompt(
    id="reasoning_03",
    category="reasoning",
    title="Constrained decision making",
    text=(
        "A small SaaS startup needs to add full-text search to their product. "
        "Constraints: budget $200/month max, team has no Elasticsearch experience, "
        "data is 500GB of JSON documents, latency requirement < 200ms p99, "
        "must be production-ready in 4 weeks.\n\n"
        "Evaluate these options: (1) PostgreSQL full-text search, "
        "(2) Typesense self-hosted, (3) Algolia managed, (4) OpenSearch on AWS.\n\n"
        "For each: pros, cons, estimated monthly cost, and implementation complexity. "
        "Give a ranked recommendation with clear reasoning."
    ),
    expected_min_tokens=220,
)

# ---------------------------------------------------------------------------
#  CATEGORY : chat  (3 prompts)
# ---------------------------------------------------------------------------

CHAT_01 = Prompt(
    id="chat_01",
    category="chat",
    title="Explain concept simply",
    text=(
        "Explain how a database index works to a developer who understands SQL "
        "but has never studied data structures. "
        "Use a concrete analogy, then show a practical example with a table of 1 million rows. "
        "Cover: what problem it solves, how a B-tree index is structured, "
        "when NOT to add an index, and one common mistake beginners make."
    ),
    expected_min_tokens=180,
)

CHAT_02 = Prompt(
    id="chat_02",
    category="chat",
    title="Simplify complex explanation",
    text=(
        "The following explanation of JWT authentication is too complex for a junior developer:\n\n"
        "'JSON Web Tokens utilize a cryptographically signed payload comprising base64url-encoded "
        "header and claims sets, with HMAC-SHA256 or RSA signature verification enabling "
        "stateless authentication via Bearer token transmission in Authorization headers.'\n\n"
        "Rewrite this as: (1) a 2-sentence plain English summary, "
        "(2) a step-by-step flow (login → token → use → expire), "
        "(3) a minimal Python code example using PyJWT."
    ),
    expected_min_tokens=160,
)

CHAT_03 = Prompt(
    id="chat_03",
    category="chat",
    title="Clarifying ambiguous request",
    text=(
        "A user sends you this message: 'I need to make my app faster.'\n\n"
        "You do not have any other context. "
        "1. List the 5 most important clarifying questions you would ask, and explain "
        "why each question matters.\n"
        "2. For each of three different interpretations (frontend performance, "
        "API response time, database queries), describe the first concrete action you would take.\n"
        "3. What profiling tool would you recommend in each case?"
    ),
    expected_min_tokens=180,
)

# ---------------------------------------------------------------------------
#  CATEGORY : summarization  (3 prompts)
# ---------------------------------------------------------------------------

SUMMARIZATION_01 = Prompt(
    id="sum_01",
    category="summarization",
    title="Technical document summary",
    text=(
        "Summarize the following technical content in exactly 5 bullet points, "
        "each under 20 words, suitable for a non-technical manager:\n\n"
        "Redis is an open-source, in-memory data structure store used as a database, "
        "cache, and message broker. It supports data structures such as strings, hashes, "
        "lists, sets, sorted sets with range queries, bitmaps, hyperloglogs, geospatial "
        "indexes, and streams. Redis has built-in replication, Lua scripting, LRU eviction, "
        "transactions, and different levels of on-disk persistence, and provides high "
        "availability via Redis Sentinel and automatic partitioning with Redis Cluster. "
        "Redis is used by companies like Twitter, GitHub, Snapchat, and Craigslist for "
        "caching, session management, real-time leaderboards, and pub/sub messaging."
    ),
    expected_min_tokens=80,
)

SUMMARIZATION_02 = Prompt(
    id="sum_02",
    category="summarization",
    title="Extract action items",
    text=(
        "Extract all action items from this meeting transcript and format them as a "
        "numbered list with owner and deadline:\n\n"
        "'During today's sprint planning, Alice agreed to fix the login bug by Friday. "
        "Bob will review the PR for the payment module before end of day tomorrow. "
        "The team decided that Carol should update the API documentation this week. "
        "David needs to set up the staging environment by next Monday. "
        "Alice also volunteered to write the release notes once all PRs are merged. "
        "The team agreed to hold a retrospective next Thursday at 3pm, "
        "and Bob will send the calendar invite by Wednesday.'"
    ),
    expected_min_tokens=100,
)

SUMMARIZATION_03 = Prompt(
    id="sum_03",
    category="summarization",
    title="README compression",
    text=(
        "Write a 2-sentence description for a PyPI package page based on this README excerpt:\n\n"
        "'FastAPI is a modern, fast (high-performance), web framework for building APIs with "
        "Python based on standard Python type hints. The key features are: Fast: Very high "
        "performance, on par with NodeJS and Go. Fast to code: Increase the speed to develop "
        "features by about 200% to 300%. Fewer bugs: Reduce about 40% of human (developer) "
        "induced errors. Intuitive: Great editor support. Completion everywhere. Less time "
        "debugging. Easy: Designed to be easy to use and learn. Less time reading docs. "
        "Short: Minimize code duplication. Multiple features from each parameter declaration. "
        "Fewer bugs. Robust: Get production-ready code. With automatic interactive documentation. "
        "Standards-based: Based on the open standards for APIs: OpenAPI and JSON Schema.'\n\n"
        "The description must be factual, under 50 words total, and highlight the top 2 benefits."
    ),
    expected_min_tokens=40,
)

# ---------------------------------------------------------------------------
#  CATEGORY : multilingual  (3 prompts)
# ---------------------------------------------------------------------------

MULTILINGUAL_01 = Prompt(
    id="ml_01",
    category="multilingual",
    title="FR->EN technical translation",
    text=(
        "Translate the following French technical paragraph to English, "
        "preserving all technical terms accurately:\n\n"
        "'Le microservice d'authentification utilise un jeton JWT signé avec l'algorithme "
        "RS256. Lors de chaque requête, le middleware vérifie la signature du jeton, "
        "contrôle la date d'expiration et valide les autorisations (scopes) de l'utilisateur. "
        "En cas d'échec, une réponse HTTP 401 est retournée avec un message d'erreur structuré "
        "au format JSON. Les jetons ont une durée de vie de 15 minutes et un refresh token "
        "à usage unique est fourni pour obtenir un nouveau jeton sans reconnexion.'\n\n"
        "After the translation, list any technical terms where the French and English differ "
        "in standard usage."
    ),
    expected_min_tokens=120,
    language="fr/en",
)

MULTILINGUAL_02 = Prompt(
    id="ml_02",
    category="multilingual",
    title="Bilingual response",
    text=(
        "Answer the following question first in English, then in French. "
        "Both answers must be complete and equivalent in content.\n\n"
        "Question: What are the three main differences between SQL and NoSQL databases, "
        "and when should you choose one over the other?"
    ),
    expected_min_tokens=160,
    language="en/fr",
)

MULTILINGUAL_03 = Prompt(
    id="ml_03",
    category="multilingual",
    title="Non-native English correction",
    text=(
        "Correct the grammar, spelling, and style of the following text written by "
        "a non-native English speaker. Keep the meaning and tone intact. "
        "After the corrected version, provide a brief explanation of the 3 most "
        "important corrections you made:\n\n"
        "'I am working since 3 years on this project and we have make many improvements. "
        "The application it is now more faster than before and the users they are satisfacted. "
        "We have resolve the principal problem which was the database it was too slow. "
        "Now I think we should to add more features for make the users more happier.'"
    ),
    expected_min_tokens=120,
    language="en",
)

# ---------------------------------------------------------------------------
#  Catalog
# ---------------------------------------------------------------------------

ALL_PROMPTS: list[Prompt] = [
    CODE_01, CODE_02, CODE_03,
    DEBUG_01, DEBUG_02, DEBUG_03,
    REASONING_01, REASONING_02, REASONING_03,
    CHAT_01, CHAT_02, CHAT_03,
    SUMMARIZATION_01, SUMMARIZATION_02, SUMMARIZATION_03,
    MULTILINGUAL_01, MULTILINGUAL_02, MULTILINGUAL_03,
]

CATEGORIES = ["code", "debug", "reasoning", "chat", "summarization", "multilingual"]

# Presets for common use cases
PRESET_QUICK = ["code_01", "debug_01", "reasoning_01"]         # ~3 prompts, fast pre-test
PRESET_CODING = ["code_01", "code_02", "code_03",
                 "debug_01", "debug_02", "debug_03"]            # 6 prompts, coding focus
PRESET_FULL = [p.id for p in ALL_PROMPTS]                      # all 18 prompts


def get_prompt(prompt_id: str) -> Optional[Prompt]:
    """Return a Prompt by its id, or None if not found."""
    for p in ALL_PROMPTS:
        if p.id == prompt_id:
            return p
    return None


def get_by_category(category: str) -> list[Prompt]:
    """Return all prompts for a given category."""
    return [p for p in ALL_PROMPTS if p.category == category]


def get_preset(preset: str) -> list[Prompt]:
    """
    Return prompts for a named preset.
    preset: "quick" | "coding" | "full" | category name
    """
    if preset == "quick":
        ids = PRESET_QUICK
    elif preset == "coding":
        ids = PRESET_CODING
    elif preset == "full":
        ids = PRESET_FULL
    elif preset in CATEGORIES:
        return get_by_category(preset)
    else:
        return []
    return [p for p in ALL_PROMPTS if p.id in ids]


if __name__ == "__main__":
    print(f"Total prompts : {len(ALL_PROMPTS)}")
    for cat in CATEGORIES:
        prompts = get_by_category(cat)
        print(f"  {cat:<15} : {len(prompts)} prompts")
