"""Surface pattern relation extraction."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

_REL_PER, _REL_ORG, _REL_LOC, _REL_MISC = "PER", "ORG", "LOC", "MISC"


_REL_ALL = (_REL_PER, _REL_ORG, _REL_LOC, _REL_MISC)


_ADVERBS = r"(?:(?:also|later|then|subsequently|first|briefly|soon|once|eventually) )*"


_PATTERN_WRAPPER = (
    r"^[,;(]?\s*" + _ADVERBS + r"(?:(?:is|was|were|are|became) )?(?:(?:the|a|an|his|her|their) )?(?:{body})\s*[,)]?$"
)


def _pattern_rule(body: str, predicate: str, domain, range_, weight: float, reverse: bool = False):
    return (
        re.compile(_PATTERN_WRAPPER.format(body=body)),
        predicate,
        frozenset(domain),
        frozenset(range_),
        float(weight),
        bool(reverse),
    )


PATTERN_RULES = [
    _pattern_rule(
        r"(?:was |is )?born(?: [^,;()]{0,40}?)?,? (?:in|at)",
        "place of birth",
        (_REL_PER,),
        (_REL_LOC,),
        0.85,
    ),
    _pattern_rule(
        r"died(?: [^,;()]{0,40}?)?,? (?:in|at)",
        "place of death",
        (_REL_PER,),
        (_REL_LOC,),
        0.85,
    ),
    _pattern_rule(
        r"graduated from|studied at|was educated at|educated at|attended|enrolled at|"
        r"(?:received|earned) (?:an? |his |her )?[a-z ]{0,30}?(?:degree|diploma|doctorate) from",
        "educated at",
        (_REL_PER,),
        (_REL_ORG,),
        0.8,
    ),
    _pattern_rule(
        r"worked (?:for|at)|works (?:for|at)|was employed (?:by|at)|is employed (?:by|at)|joined|was hired by",
        "employer",
        (_REL_PER,),
        (_REL_ORG,),
        0.65,
    ),
    _pattern_rule(
        r"played for|plays for|signed (?:with|for)|was signed by|transferred to",
        "member of sports team",
        (_REL_PER,),
        (_REL_ORG,),
        0.75,
    ),
    _pattern_rule(
        r"(?:was |is |became )?a member of|member of|was elected to",
        "member of",
        (_REL_PER,),
        (_REL_ORG,),
        0.7,
    ),
    _pattern_rule(
        r"married|was married to|is married to|wed|and his wife|and her husband|his wife|her husband|wife of|husband of|spouse of",
        "spouse",
        (_REL_PER,),
        (_REL_PER,),
        0.75,
    ),
    _pattern_rule(r"(?:father|mother|parent) of", "child", (_REL_PER,), (_REL_PER,), 0.7),
    _pattern_rule(
        r"(?:son|daughter|child) of",
        "child",
        (_REL_PER,),
        (_REL_PER,),
        0.75,
        reverse=True,
    ),
    _pattern_rule(r"(?:brother|sister|sibling) of", "sibling", (_REL_PER,), (_REL_PER,), 0.7),
    _pattern_rule(
        r"(?:is |was )?(?:located|situated|found) in",
        "located in the administrative territorial entity",
        (_REL_LOC,),
        (_REL_LOC,),
        0.7,
    ),
    _pattern_rule(
        r"(?:is|was) (?:an? |the )(?:[a-z\-]+ ){0,3}?(?:city|town|village|county|province|state|district)?\s*(?:in|of)",
        "located in the administrative territorial entity",
        (_REL_LOC,),
        (_REL_LOC,),
        0.6,
    ),
    _pattern_rule(
        r",\s*$",
        "located in the administrative territorial entity",
        (_REL_LOC,),
        (_REL_LOC,),
        0.35,
    ),
    _pattern_rule(
        r"(?:is|was) (?:an? |the )(?:[a-z\-]+ ){0,5}?(?:in|of|near|within)",
        "located in the administrative territorial entity",
        (_REL_LOC,),
        (_REL_LOC,),
        0.55,
    ),
    _pattern_rule(
        r"(?:is|was) the (?:capital|capital city|seat of government) of",
        "capital of",
        (_REL_LOC,),
        (_REL_LOC,),
        0.85,
    ),
    _pattern_rule(
        r"(?:is|was) (?:an? )?(?:[a-z\-]+ ){0,2}?(?:subsidiary|division|unit|branch) of",
        "parent organization",
        (_REL_ORG,),
        (_REL_ORG,),
        0.75,
    ),
    _pattern_rule(
        r"(?:is |was )?(?:headquartered|based|located) in|has (?:its )?headquarters in|...",
        "headquarters location",
        (_REL_ORG,),
        (_REL_LOC,),
        0.8,
    ),
    _pattern_rule(
        r"acquired|bought|purchased|took over",
        "subsidiary",
        (_REL_ORG,),
        (_REL_ORG,),
        0.6,
    ),
    _pattern_rule(
        r"(?:was |is )?(?:co-?)?founded by|was established by|was started by",
        "founded by",
        (_REL_ORG,),
        (_REL_PER, _REL_ORG),
        0.85,
    ),
    _pattern_rule(
        r"(?:co-?)?founded|established|started",
        "founded by",
        (_REL_ORG,),
        (_REL_PER,),
        0.7,
        reverse=True,
    ),
    _pattern_rule(
        r"(?:is |was )?owned by|was acquired by|was bought by|was purchased by",
        "owned by",
        (_REL_ORG, _REL_MISC),
        (_REL_PER, _REL_ORG),
        0.7,
    ),
    _pattern_rule(
        r"participated in|competed in|took part in|fought in",
        "participant of",
        (_REL_PER, _REL_ORG),
        (_REL_MISC,),
        0.65,
    ),
    _pattern_rule(
        r"(?:was |is )?(?:written|authored) by",
        "author",
        (_REL_MISC,),
        (_REL_PER,),
        0.85,
    ),
    _pattern_rule(r"wrote|authored", "author", (_REL_MISC,), (_REL_PER,), 0.7, reverse=True),
    _pattern_rule(r"(?:was |is )?directed by", "director", (_REL_MISC,), (_REL_PER,), 0.85),
    _pattern_rule(r"directed", "director", (_REL_MISC,), (_REL_PER,), 0.7, reverse=True),
    _pattern_rule(
        r"(?:was |is )?(?:performed|recorded|sung|released) by",
        "performer",
        (_REL_MISC,),
        (_REL_PER, _REL_ORG),
        0.8,
    ),
    _pattern_rule(
        r"plays in|competes in|participates in|played in",
        "league",
        (_REL_ORG,),
        (_REL_ORG, _REL_MISC),
        0.5,
    ),
    _pattern_rule(
        r"(?:was |is )?(?:followed|succeeded|replaced) by",
        "followed by",
        (_REL_MISC,),
        (_REL_MISC,),
        0.7,
    ),
    _pattern_rule(r"(?:was |is )?preceded by", "follows", (_REL_MISC,), (_REL_MISC,), 0.7),
    _pattern_rule(
        r"(?:lives|lived|resides|resided|settled|moved|relocated) (?:in|to)|(?:is|was) a resident of",
        "residence",
        (_REL_PER,),
        (_REL_LOC,),
        0.65,
    ),
    _pattern_rule(
        r"(?:is|was) (?:an? )?(?:[a-z\-]+ ){0,4}?(?:citizen|national) of",
        "country of citizenship",
        (_REL_PER,),
        (_REL_LOC,),
        0.8,
    ),
    _pattern_rule(r"(?:is|was) (?:a )?(?:part|component) of", "part of", _REL_ALL, _REL_ALL, 0.7),
]


def _looks_like_list(text: str, first, second) -> bool:
    after = text[second[1] : second[1] + 40]
    before = text[max(0, first[0] - 12) : first[0]]
    return bool(
        re.match(r"\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+)[A-Z]", after) or re.search(r"(?:,|\band|\bor)\s*$", before)
    )


def _mention_field(item, name: str):
    try:
        return item[name]
    except (KeyError, TypeError, IndexError):
        return getattr(item, name, None)


def locate_mention_spans(text: str, mentions, max_spans: int = 16) -> List[Tuple[int, int, str, str, float]]:
    found: List[Tuple[int, int, str, str, float]] = []
    seen = set()
    for item in mentions:
        surface = _mention_field(item, "text")
        coarse = _mention_field(item, "coarse_type")
        if not surface or not coarse:
            continue
        confidence = _mention_field(item, "confidence")
        confidence = 0 if confidence is None or confidence != confidence else float(confidence)
        key = (surface, coarse)
        if key in seen:
            continue
        seen.add(key)
        for match in re.finditer(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", text):
            found.append((match.start(), match.end(), surface, coarse, confidence))
    found.sort(key=lambda span: (span[0], -(span[1] - span[0])))
    accepted: List[Tuple[int, int, str, str, float]] = []
    last_end = -1
    for span in found:
        if span[0] >= last_end:
            accepted.append(span)
            last_end = span[1]
        if len(accepted) >= max_spans:
            break
    return accepted


def extract_pattern_triples(text: str, mentions, max_gap: int = 100) -> List[Tuple[str, str, str, float]]:
    spans = locate_mention_spans(text, mentions)
    best: Dict[Tuple[str, str, str], float] = {}
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            first, second = spans[i], spans[j]
            gap = text[first[1] : second[0]]
            if len(gap) > max_gap:
                break
            if first[2].lower() == second[2].lower():
                continue
            between = spans[i + 1 : j]
            cleaned = gap
            if between:
                if all(item[3] == second[3] for item in between):
                    for item in between:
                        cleaned = cleaned.replace(item[2], "", 1)
                    tail_match = re.search(r"(?:\s*(?:,|and|or|&)\s*)+$", cleaned)
                    if second[3] == "LOC" and tail_match and not re.search(r"\band\b|\bor\b|&", tail_match.group(0)):
                        continue
                    cleaned = cleaned[: tail_match.start()] if tail_match else cleaned
                elif all(item[3] == first[3] for item in between):
                    for item in between:
                        cleaned = cleaned.replace(item[2], "", 1)
                    cleaned = re.sub(r"^(?:\s*(?:,|and|or|&)\s*)+", "", cleaned)
                else:
                    continue
            normalized = re.sub(r"\s+", " ", cleaned.lower()).strip()
            listy = _looks_like_list(text, first, second)
            for regex, predicate, domain, range_, weight, reverse in PATTERN_RULES:
                subject, obj = (second, first) if reverse else (first, second)
                if subject[3] not in domain or obj[3] not in range_:
                    continue
                if not regex.match(normalized):
                    continue
                if normalized in {",", ""}:
                    if listy:
                        continue
                    subj_txt = subject[2].strip()
                    obj_txt = obj[2].strip()
                    if len(subj_txt) <= 3 or len(obj_txt) <= 2:
                        continue
                    if (
                        not re.search(
                            r"\b(county|province|state|region|district|prefecture|"
                            r"kingdom|republic|empire|united|states|england|scotland|"
                            r"wales|ireland|australia|canada|mexico|china|india|"
                            r"japan|france|germany|italy|spain|russia|brazil)\b",
                            obj_txt,
                            re.I,
                        )
                        and len(obj_txt.split()) < 2
                    ):
                        continue
                decay = 1.0 - min(0.3, len(gap) / 300.0)
                probability = weight * math.sqrt(first[4] * second[4]) * decay
                key = (subject[2], predicate, obj[2])
                if probability > best.get(key, -1.0):
                    best[key] = probability
    return [(head, predicate, tail, probability) for (head, predicate, tail), probability in best.items()]
