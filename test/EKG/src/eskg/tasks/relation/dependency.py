"""Shortest dependency path relation extraction."""

from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from typing import Dict, List, Optional, Sequence, Tuple

from eskg.model.constants import DEFAULT_ONTOLOGY

VERBAL_PREDICATE_MAP: List[Tuple[re.Pattern, str, float, bool]] = [
    # --- Con người & Địa điểm ---
    (
        re.compile(r"\b(?:was |is )?born\b.*\b(?:in|at)\b|\bborn\b", re.I),
        "place of birth",
        1.0,
        False,
    ),
    (
        re.compile(r"\b(?:died|death)\b.*\b(?:in|at)\b|\bdied\b", re.I),
        "place of death",
        1.0,
        False,
    ),
    (
        re.compile(r"\b(?:lives|lived|resides|resided|settled|moved)\b.*\b(?:in|at|to)\b", re.I),
        "residence",
        0.95,
        False,
    ),
    (
        re.compile(r"\b(?:citizen|national)\b.*\bof\b|\bcitizenship\b", re.I),
        "country of citizenship",
        0.95,
        False,
    ),
    (
        re.compile(
            r"\b(?:american|british|english|french|german|japanese|chinese|indian|russian|canadian|australian|italian|spanish)\b",
            re.I,
        ),
        "country of citizenship",
        0.85,
        False,
    ),
    # --- Con người & Tổ chức ---
    (
        re.compile(r"\b(?:graduated|studied|educated|attended|enrolled)\b", re.I),
        "educated at",
        1.0,
        False,
    ),
    (
        re.compile(r"\b(?:works|worked|employed|hired)\b.*\b(?:for|at|by)\b|\bjoined\b", re.I),
        "employer",
        0.9,
        False,
    ),
    (
        re.compile(
            r"\b(?:served|elected|appointed|became)\b.*\b(?:president|governor|mayor|minister|senator|leader|chairman|ceo|director)\b.*\bof\b",
            re.I,
        ),
        "employer",
        0.85,
        False,
    ),
    (
        re.compile(r"\b(?:member|elected)\b.*\b(?:of|to)\b|\bbelongs to\b", re.I),
        "member of",
        0.9,
        False,
    ),
    (
        re.compile(r"\b(?:played|plays|signed|transferred)\b.*\b(?:for|with|to|by)\b", re.I),
        "member of sports team",
        0.95,
        False,
    ),
    # --- Gia đình ---
    (
        re.compile(r"\b(?:married|wed|spouse|wife|husband)\b", re.I),
        "spouse",
        0.95,
        False,
    ),
    (re.compile(r"\b(?:father|mother|parent)\b.*\bof\b", re.I), "child", 0.9, False),
    (re.compile(r"\b(?:son|daughter|child)\b.*\bof\b", re.I), "child", 0.9, True),
    (
        re.compile(r"\b(?:brother|sister|sibling)\b.*\bof\b", re.I),
        "sibling",
        0.9,
        False,
    ),
    # --- Địa lý & Hành chính (Đã siết chặt, bỏ luật 'in|of' tràn lan) ---
    (
        re.compile(r"\b(?:headquarter|headquartered|based)\b.*\b(?:in|at)\b", re.I),
        "headquarters location",
        0.95,
        False,
    ),
    (
        re.compile(r"\b(?:located|situated)\b.*\b(?:in|at|near)\b", re.I),
        "located in the administrative territorial entity",
        0.95,
        False,
    ),
    (
        re.compile(
            r"\b(?:city|town|village|municipality|county|district|province|state|region|suburb|borough)\b.*\b(?:in|of)\b",
            re.I,
        ),
        "located in the administrative territorial entity",
        0.9,
        False,
    ),
    (re.compile(r"\bcapital\b.*\bof\b", re.I), "capital of", 1.0, False),
    (re.compile(r"\b(?:country|nation)\b.*\bof\b", re.I), "country", 0.85, False),
    # --- Tổ chức & Sở hữu ---
    (
        re.compile(
            r"\b(?:subsidiary|division|unit|branch|department|faculty|school)\b.*\bof\b",
            re.I,
        ),
        "parent organization",
        0.9,
        False,
    ),
    (
        re.compile(r"\b(?:founded|established|started|created)\b.*\bby\b", re.I),
        "founded by",
        1.0,
        False,
    ),
    (
        re.compile(r"\b(?:founded|established|started)\b", re.I),
        "founded by",
        0.85,
        True,
    ),
    (
        re.compile(r"\b(?:owned|acquired|bought|purchased)\b.*\bby\b", re.I),
        "owned by",
        0.9,
        False,
    ),
    (re.compile(r"\b(?:acquired|bought|purchased)\b", re.I), "subsidiary", 0.85, False),
    # --- Tác phẩm & Sự kiện ---
    (re.compile(r"\b(?:written|authored)\b.*\bby\b", re.I), "author", 0.95, False),
    (re.compile(r"\b(?:wrote|authored)\b", re.I), "author", 0.9, True),
    (
        re.compile(r"\bdirected\b.*\bby\b|\bdirector\b.*\bof\b", re.I),
        "director",
        0.95,
        False,
    ),
    (re.compile(r"\bdirected\b", re.I), "director", 0.9, True),
    (
        re.compile(
            r"\b(?:performed|recorded|sung|released|produced|developed|designed|invented|discovered)\b.*\bby\b",
            re.I,
        ),
        "performer",
        0.9,
        False,
    ),
    (
        re.compile(r"\b(?:starred|starring|appeared)\b.*\bin\b", re.I),
        "performer",
        0.85,
        True,
    ),
    (
        re.compile(r"\b(?:succeeded|replaced|followed)\b.*\bby\b", re.I),
        "followed by",
        0.85,
        False,
    ),
    (re.compile(r"\bpreceded\b.*\bby\b", re.I), "follows", 0.85, False),
    (
        re.compile(r"\b(?:participated|competed|fought)\b.*\bin\b", re.I),
        "participant of",
        0.85,
        False,
    ),
    (re.compile(r"\bpart\b.*\bof\b", re.I), "part of", 0.8, False),
]


_VALID_WORD_RE = re.compile(r"^[a-zA-Z][a-zA-Z\-']*$")


_AUX_STOPWORDS = {
    "is",
    "was",
    "were",
    "are",
    "been",
    "be",
    "being",
    "has",
    "have",
    "had",
    "do",
    "does",
    "did",
}


def _extract_sdp_predicate_tokens(
    path: Sequence[int],
    exclude_indices: set,
    tokens_by_idx: Dict[int, Dict[str, object]],
    children: Dict[int, List[int]],
) -> List[Tuple[str, str]]:
    """Trả về danh sách (clean_word, pos) trên SDP đã loại bỏ dấu câu."""
    mid_set = {idx for idx in path if idx not in exclude_indices and idx in tokens_by_idx}
    if not mid_set:
        return []

    expanded = set(mid_set)
    for idx in mid_set:
        pos = str(tokens_by_idx[idx].get("pos") or "")
        if pos.startswith(("VB", "NN", "JJ")):
            for child_idx in children.get(idx, ()):
                if child_idx in exclude_indices or child_idx not in tokens_by_idx:
                    continue
                c_pos = str(tokens_by_idx[child_idx].get("pos") or "")
                if c_pos in ("IN", "TO", "RP"):
                    expanded.add(child_idx)

    result: List[Tuple[str, str]] = []
    for idx in sorted(expanded):
        tok = tokens_by_idx[idx]
        pos = str(tok.get("pos") or "")
        word = str(tok.get("text") or "").strip().lower()
        # Chặn tuyệt đối dấu câu/ký tự đặc biệt như '),' hoặc '!'
        if not _VALID_WORD_RE.match(word):
            continue
        if pos.startswith(("VB", "IN", "TO", "JJ", "NN", "RP")):
            result.append((word, pos))
    return result


def map_verbal_relation_v2(
    word_pos_list: Sequence[Tuple[str, str]],
    allow_open_fallback: bool = False,
) -> Optional[Tuple[str, float, bool, bool]]:
    if not word_pos_list:
        return None
    raw_rel = " ".join(w for w, _ in word_pos_list)

    for pattern, predicate, weight, reverse in VERBAL_PREDICATE_MAP:
        if pattern.search(raw_rel):
            return predicate, weight, reverse, True

    if not allow_open_fallback:
        return None

    # Open Relation BẮT BUỘC phải có ít nhất 1 động từ thực (không phải chỉ trợ động từ is/was/has)
    has_content_verb = any(pos.startswith("VB") and w not in _AUX_STOPWORDS for w, pos in word_pos_list)
    if not has_content_verb or len(word_pos_list) > 4:
        return None

    open_pred = " ".join(w for w, _ in word_pos_list)
    return open_pred, 0.55, False, False


def extract_dependency_triples(
    tokens: Sequence[Dict[str, object]],
    mentions: Sequence[Dict[str, object]],
    max_path_len: int = 6,
    allow_open_relations: bool = True,
) -> List[Tuple[str, str, str, float]]:
    if tokens is None or len(tokens) == 0 or mentions is None or len(mentions) < 2:
        return []

    tokens_by_idx, undirected, children = _build_sentence_dep_graph(tokens)
    if not tokens_by_idx:
        return []

    valid_mentions = []
    for m in mentions:
        raw_indices = m.get("token_indices")
        if raw_indices is None:
            continue
        indices_list = raw_indices.tolist() if hasattr(raw_indices, "tolist") else list(raw_indices)
        if m.get("text") and m.get("coarse_type") and len(indices_list) > 0:
            valid_mentions.append(
                {
                    "text": m["text"],
                    "coarse_type": m["coarse_type"],
                    "confidence": m.get("confidence"),
                    "token_indices": [int(x) for x in indices_list],
                }
            )

    if len(valid_mentions) < 2:
        return []

    valid_mentions.sort(key=lambda item: min(item["token_indices"]))

    best: Dict[Tuple[str, str, str], float] = {}
    n = len(valid_mentions)

    for i in range(n):
        for j in range(i + 1, n):
            m1, m2 = valid_mentions[i], valid_mentions[j]
            t1, t2 = str(m1["text"]).strip(), str(m2["text"]).strip()
            if not t1 or not t2 or t1.lower() == t2.lower():
                continue

            path = _find_sdp(
                undirected,
                m1["token_indices"],
                m2["token_indices"],
                max_hops=max_path_len + 1,
            )
            if not path or len(path) < 2:
                continue

            exclude = set(m1["token_indices"]) | set(m2["token_indices"])

            if len(path) == 2:
                types = {m1["coarse_type"], m2["coarse_type"]}
                if types == {"ORG", "PER"}:
                    subj_m = m1 if m1["coarse_type"] == "PER" else m2
                    obj_m = m2 if m1["coarse_type"] == "PER" else m1
                    predicate, weight, is_canonical = "employer", 0.65, True
                elif types == {"LOC", "LOC"}:
                    # Chỉ chấp nhận cấu trúc địa lý có dấu phẩy ngăn cách trực tiếp: "Paris, France"
                    m1_max, m1_min = max(m1["token_indices"]), min(m1["token_indices"])
                    m2_max, m2_min = max(m2["token_indices"]), min(m2["token_indices"])
                    if m1_max + 2 == m2_min and str(tokens_by_idx.get(m1_max + 1, {}).get("text")) == ",":
                        subj_m, obj_m = m1, m2
                    elif m2_max + 2 == m1_min and str(tokens_by_idx.get(m2_max + 1, {}).get("text")) == ",":
                        subj_m, obj_m = m2, m1
                    else:
                        continue
                    predicate, weight, is_canonical = (
                        "located in the administrative territorial entity",
                        0.80,
                        True,
                    )
                else:
                    continue
            else:
                word_pos = _extract_sdp_predicate_tokens(path, exclude, tokens_by_idx, children)
                if not word_pos:
                    continue
                mapped = map_verbal_relation_v2(word_pos, allow_open_fallback=allow_open_relations)
                if mapped is None:
                    continue
                predicate, weight, is_reverse, is_canonical = mapped
                subj_m, obj_m = (m2, m1) if is_reverse else (m1, m2)

            if is_canonical:
                spec = DEFAULT_ONTOLOGY.get(predicate)
                if spec:
                    if subj_m["coarse_type"] not in spec["domain"] or obj_m["coarse_type"] not in spec["range"]:
                        continue

            c1 = float(subj_m["confidence"]) if subj_m.get("confidence") is not None else 0
            c2 = float(obj_m["confidence"]) if obj_m.get("confidence") is not None else 0
            hop_count = len(path) - 1
            path_decay = max(0.65, 1.0 - 0.04 * max(0, hop_count - 2))
            probability = min(1.0, weight * math.sqrt(max(0.01, c1 * c2)) * path_decay)

            triple_key = (
                str(subj_m["text"]).strip(),
                predicate,
                str(obj_m["text"]).strip(),
            )
            if probability > best.get(triple_key, -1.0):
                best[triple_key] = probability

    return [(h, r, t, p) for (h, r, t), p in best.items()]


def _build_sentence_dep_graph(
    tokens: Sequence[Dict[str, object]],
) -> Tuple[Dict[int, Dict[str, object]], Dict[int, List[int]], Dict[int, List[int]]]:
    tokens_by_idx: Dict[int, Dict[str, object]] = {}
    undirected: Dict[int, List[int]] = defaultdict(list)
    children: Dict[int, List[int]] = defaultdict(list)

    for tok in tokens:
        idx = tok.get("token_idx")
        if idx is None:
            continue
        idx = int(idx)
        tokens_by_idx[idx] = tok
        head = int(tok.get("head") or 0)
        if head > 0 and head != idx:
            undirected[idx].append(head)
            undirected[head].append(idx)
            children[head].append(idx)

    return tokens_by_idx, undirected, children


def _find_sdp(
    undirected: Dict[int, List[int]],
    src_indices: Sequence[int],
    dst_indices: Sequence[int],
    max_hops: int = 7,
) -> Optional[List[int]]:
    src_set = {int(i) for i in src_indices}
    dst_set = {int(i) for i in dst_indices}
    if not src_set or not dst_set or (src_set & dst_set):
        return None

    queue = deque([[s] for s in sorted(src_set)])
    visited = set(src_set)

    while queue:
        path = queue.popleft()
        if len(path) - 1 > max_hops:
            continue
        curr = path[-1]
        if curr in dst_set:
            return path
        for nxt in undirected.get(curr, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(path + [nxt])
    return None
