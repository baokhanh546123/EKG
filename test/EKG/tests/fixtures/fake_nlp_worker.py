"""Stand-in for eskg.workers.nlp_worker: emits fixed annotations so the pipeline can run without Spark NLP models."""

import argparse
import os

import pyarrow as pa
import pyarrow.parquet as pq

S1 = "Obama was born in Hawaii."
S2 = "Obama studied at Harvard University."
TEXT = S1 + " " + S2

SENT_T = pa.struct([("sentence_id", pa.int32()), ("begin", pa.int32()), ("end", pa.int32()), ("text", pa.string())])
MENT_T = pa.struct(
    [
        ("sentence_id", pa.int32()),
        ("begin", pa.int32()),
        ("end", pa.int32()),
        ("text", pa.string()),
        ("label", pa.string()),
        ("confidence", pa.float64()),
        ("token_indices", pa.list_(pa.int32())),
    ]
)
TOK_T = pa.struct(
    [
        ("sentence_id", pa.int32()),
        ("token_idx", pa.int32()),
        ("begin", pa.int32()),
        ("end", pa.int32()),
        ("text", pa.string()),
        ("pos", pa.string()),
        ("head", pa.int32()),
    ]
)
SCHEMA = pa.schema(
    [
        ("document_id", pa.string()),
        ("sentences", pa.list_(SENT_T)),
        ("mentions", pa.list_(MENT_T)),
        ("tokens", pa.list_(TOK_T)),
    ]
)

S1_TOKENS = [
    ("Obama", "NNP", 3),
    ("was", "VBD", 3),
    ("born", "VBN", 0),
    ("in", "IN", 3),
    ("Hawaii", "NNP", 4),
    (".", ".", 3),
]
S2_TOKENS = [
    ("Obama", "NNP", 2),
    ("studied", "VBD", 0),
    ("at", "IN", 2),
    ("Harvard", "NNP", 3),
    ("University", "NNP", 4),
    (".", ".", 2),
]


def _tokens(sentence_id, sentence_start, sentence, spec):
    rows, cursor = [], 0
    for idx, (text, pos, head) in enumerate(spec, start=1):
        begin = sentence.index(text, cursor)
        cursor = begin + len(text)
        rows.append(
            {
                "sentence_id": sentence_id,
                "token_idx": idx,
                "begin": sentence_start + begin,
                "end": sentence_start + cursor - 1,
                "text": text,
                "pos": pos,
                "head": head,
            }
        )
    return rows


def annotate(doc_id):
    s2 = len(S1) + 1
    hawaii = S1.index("Hawaii")
    harvard = S2.index("Harvard")
    return {
        "document_id": doc_id,
        "sentences": [
            {"sentence_id": 0, "begin": 0, "end": len(S1) - 1, "text": S1},
            {"sentence_id": 1, "begin": s2, "end": s2 + len(S2) - 1, "text": S2},
        ],
        "mentions": [
            {
                "sentence_id": 0,
                "begin": 0,
                "end": 4,
                "text": "Obama",
                "label": "PERSON",
                "confidence": 0.95,
                "token_indices": [1],
            },
            {
                "sentence_id": 0,
                "begin": hawaii,
                "end": hawaii + 5,
                "text": "Hawaii",
                "label": "GPE",
                "confidence": 0.9,
                "token_indices": [5],
            },
            {
                "sentence_id": 1,
                "begin": s2,
                "end": s2 + 4,
                "text": "Obama",
                "label": "PERSON",
                "confidence": 0.95,
                "token_indices": [1],
            },
            {
                "sentence_id": 1,
                "begin": s2 + harvard,
                "end": s2 + harvard + 17,
                "text": "Harvard University",
                "label": "ORG",
                "confidence": 0.9,
                "token_indices": [4, 5],
            },
        ],
        "tokens": _tokens(0, 0, S1, S1_TOKENS) + _tokens(1, s2, S2, S2_TOKENS),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args, _ = parser.parse_known_args()
    ids = pq.read_table(args.input).column("document_id").to_pylist()
    table = pa.Table.from_pylist([annotate(i) for i in ids], schema=SCHEMA)
    os.makedirs(args.output, exist_ok=True)
    pq.write_table(table, os.path.join(args.output, "part-00000.parquet"))
    open(os.path.join(args.output, "_SUCCESS"), "w").close()


if __name__ == "__main__":
    main()
