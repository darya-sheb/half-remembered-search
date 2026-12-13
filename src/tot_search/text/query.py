import re

from tot_search.contracts import Variant

QUOTES = re.compile(r'''("(?:\\.|[^"\\])*"|“[^”]*”|‘[^’]*’|(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w))+'(?!\w))''')
INTRO = re.compile(
    r"^\s*(?:(?:hi|hello|hey)(?:\s+(?:everyone|all|there))?[!,. :]+|"
    r"(?:please\s+help(?:\s+me)?|can\s+(?:you|anyone)\s+help(?:\s+me)?)\b[\s,:-]*|"
    r"(?:I\s+am|I'm|I’m)\s+(?:looking\s+for|trying\s+to\s+(?:find|remember|identify))\b[\s,:-]*)",
    re.I,
)
ENDING = re.compile(r"(?:\s*[,!.]?\s*)(?:thanks\s+in\s+advance|any\s+help\s+would\s+be\s+appreciated)[.!\s]*$", re.I)
UNCERTAIN_YEAR = re.compile(
    r"\b(?:around|roughly|approximately|circa|maybe|perhaps|possibly|sometime(?:\s+in)?|"
    r"I\s+think(?:\s+it\s+(?:was|is))?)\s+(?:(?:in|from)\s+)?(?:the\s+)?"
    r"(?:(?:early|mid|late)[\s-]+)?(?:18|19|20)\d{2}(?:['’]?s)?"
    r"(?:\s*(?:or|to|[-–])\s*(?:18|19|20)\d{2}(?:['’]?s)?)?\b", re.I,
)
NEGATION = re.compile(r"\b(?:not|never|no|without)\b|\b\w+n['’]t\b", re.I)


def clean(query):
    parts = QUOTES.split(query)
    for index in range(0, len(parts), 2):
        parts[index] = re.sub(r"\s+", " ", parts[index])
    while True:
        first = INTRO.sub("", parts[0], count=1)
        if first == parts[0]:
            break
        parts[0] = first
    parts[-1] = ENDING.sub("", parts[-1])
    return "".join(parts).strip() or query.strip()


def relax(query):
    parts = QUOTES.split(query)
    for index in range(0, len(parts), 2):
        segment = parts[index]

        def weaken(match):
            before = segment[max(0, match.start() - 80):match.start()]
            return match[0] if NEGATION.search(before) else ""

        segment = UNCERTAIN_YEAR.sub(weaken, segment)
        parts[index] = re.sub(r"\s+", " ", segment)
    result = "".join(parts).strip()
    return result if re.search(r"\w", result) else query


def rewrite(query):
    normalized = clean(query)
    return [Variant("raw", "raw", query), Variant("clean", "clean", normalized),
            Variant("relaxed", "relaxed", relax(normalized))]
