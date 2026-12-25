"""Character 2-5-gram TF-IDF retrieval on the released synthetic-noise queries.

Run from the repository root:  python tfidf_retrieval.py
Reads the three dataset workbooks and the noisy queries in the Query_level sheet
of nighantu_retrieval_results.xlsx. Writes tfidf_retrieval_results.xlsx.
Data loading and ranking functions are taken from the main retrieval script.
"""
import collections, os, re, unicodedata
from math import comb

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

CONFIG = {"HEADWORD_COL": None, "SYNONYM_COL": None}
FILES = {"Bhavaprakasha": "Bhavaprakashanighantu  (1).xlsx",
         "Dhanvantari": "Dhanavantarinighantu (1).xlsx",
         "Rajanighantu": "Rajnighantu (1).xlsx"}
DEV = re.compile(r"[\u0900-\u097F]")

HEAD_HINTS = [
    "headword",
    "head word",
    "sanskrit name",
    "name",
    "dravya",
    "word",
    "term",
    "nama",
    "नाम",
    "शब्द"
]

SYN_HINTS = [
    "synonym",
    "paryaya",
    "paryāya",
    "पर्याय",
    "alias",
    "other names",
    "etymology"
]

def norm(s):
    """
    Basic Unicode/text normalization.
    """
    s = unicodedata.normalize("NFC", str(s))

    # Remove zero-width characters
    s = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", s)

    # Remove punctuation, digits and danda
    s = re.sub(
        r"[\u0964\u0965|0-9\u0966-\u096F.,;:()\[\]'\"*]",
        " ",
        s
    )

    # Normalize whitespace
    return re.sub(r"\s+", " ", s).strip()


def pick_col(cols, hints, exclude=()):
    """
    Find a column by matching likely header names.
    """

    low = {
        c: str(c).lower().strip()
        for c in cols
        if c not in exclude
    }

    for h in hints:
        for c, l in low.items():
            if h.lower() in l:
                return c

    return None


def load_nighantu(name, path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[{name}] File not found: {path}"
        )

    print("\n" + "=" * 80)
    print(f"Loading {name}")
    print(f"File: {path}")
    print("=" * 80)

    xl = pd.ExcelFile(path)

    print(f"Number of sheets: {len(xl.sheet_names)}")

    entries = []

    # -------------------------------------------------------------------------
    # Scan every sheet
    #
    # This is important because:
    # - Bhavaprakasha has normal headers
    # - Dhanvantari has normal headers
    # - Rajanighantu has the structured header below the title row
    # -------------------------------------------------------------------------

    for sheet in xl.sheet_names:

        try:
            raw = pd.read_excel(
                path,
                sheet_name=sheet,
                header=None
            )
        except Exception as e:
            print(f"Could not read sheet '{sheet}': {e}")
            continue

        if raw.empty:
            continue

        # ---------------------------------------------------------------------
        # Find a row containing "Head Word" / "Head word"
        # ---------------------------------------------------------------------

        header_row = None

        max_scan = min(len(raw), 40)

        for i in range(max_scan):

            vals = [
                str(v).strip().lower()
                for v in raw.iloc[i].tolist()
            ]

            if any(
                v in ["head word", "headword"]
                for v in vals
            ):
                header_row = i
                break

        # ---------------------------------------------------------------------
        # If no structured header was found, skip this sheet
        # ---------------------------------------------------------------------

        if header_row is None:
            continue

        # ---------------------------------------------------------------------
        # Construct dataframe using the detected header row
        # ---------------------------------------------------------------------

        df = raw.iloc[header_row + 1:].copy()

        headers = [
            str(x).strip()
            for x in raw.iloc[header_row].tolist()
        ]

        df.columns = headers

        # Remove completely empty columns
        df = df.dropna(axis=1, how="all")

        # ---------------------------------------------------------------------
        # Detect headword and synonym columns
        # ---------------------------------------------------------------------

        hc = CONFIG["HEADWORD_COL"]

        if hc is None:
            hc = pick_col(
                df.columns,
                HEAD_HINTS
            )

        sc = CONFIG["SYNONYM_COL"]

        if sc is None:
            sc = pick_col(
                df.columns,
                SYN_HINTS,
                exclude=[hc]
            )

        # ---------------------------------------------------------------------
        # Make sure headword column exists
        # ---------------------------------------------------------------------

        if hc is None:

            print(
                f"[{name}] Skipping sheet '{sheet}' "
                f"(Head Word column not detected)"
            )

            continue

        print(
            f"[{name}] sheet='{sheet}' "
            f"header_row={header_row} "
            f"rows={len(df)} "
            f"headword='{hc}' "
            f"synonym='{sc}'"
        )

        # ---------------------------------------------------------------------
        # Extract entries
        # ---------------------------------------------------------------------

        for _, r in df.iterrows():

            if hc not in r:
                continue

            if pd.isna(r[hc]):
                continue

            h = norm(r[hc])

            # Only retain Sanskrit/Devanagari headwords
            if not h:
                continue

            if not DEV.search(h):
                continue

            # -----------------------------------------------------------------
            # Synonyms
            # -----------------------------------------------------------------

            syns = []

            if (
                sc is not None
                and sc in r
                and pd.notna(r[sc])
            ):

                raw_syns = re.split(
                    r"[,;/|\n]+",
                    str(r[sc])
                )

                for x in raw_syns:

                    x = norm(x)

                    if (
                        x
                        and DEV.search(x)
                        and x != h
                    ):
                        syns.append(x)

            entries.append(
                (h, syns)
            )

    # -------------------------------------------------------------------------
    # Remove exact duplicate entries
    # -------------------------------------------------------------------------

    unique_entries = []

    seen = set()

    for h, syns in entries:

        key = (
            h,
            tuple(sorted(set(syns)))
        )

        if key not in seen:

            seen.add(key)

            unique_entries.append(
                (h, sorted(set(syns)))
            )

    entries = unique_entries

    # -------------------------------------------------------------------------
    # Final report
    # -------------------------------------------------------------------------

    print(
        f"\n[{name}] TOTAL usable entries = {len(entries)}"
    )

    if len(entries) == 0:

        raise ValueError(
            f"[{name}] No usable Sanskrit entries were found."
        )

    return entries


def build_index(entries):

    # term -> entry IDs
    term2entries = collections.defaultdict(set)

    for i, (h, syns) in enumerate(entries):

        term2entries[h].add(i)

        for s in syns:
            term2entries[s].add(i)

    terms = sorted(term2entries)

    return terms, term2entries


def rank_of_gold(
    score_row,
    terms,
    term2entries,
    gold_set
):

    """
    Full ranking.

    The rank is assigned to database entries,
    not merely lexical terms.

    If several terms point to the same entry,
    that entry is counted only once.
    """

    order = np.argsort(
        -score_row,
        kind="stable"
    )

    seen = set()
    r = 0

    for ti in order:

        for e in sorted(
            term2entries[terms[ti]]
        ):

            if e not in seen:

                seen.add(e)

                r += 1

                if e in gold_set:

                    return r

    return None


def scores(ranks):
    a = np.array(ranks)
    return {"Queries": len(a), "Top-1 (%)": round(100 * np.mean(a <= 1), 1),
            "Top-5 (%)": round(100 * np.mean(a <= 5), 1),
            "Top-10 (%)": round(100 * np.mean(a <= 10), 1),
            "MRR": round(float(np.mean(1 / a)), 3)}


def mcnemar(a, b):
    """Two-sided exact McNemar test on paired Top-1 correctness."""
    x = sum(i and not j for i, j in zip(a, b))
    y = sum(j and not i for i, j in zip(a, b))
    p = min(1.0, 2 * sum(comb(x + y, k) for k in range(min(x, y) + 1)) / 2 ** (x + y))
    return x, y, p


queries = pd.read_excel("nighantu_retrieval_results.xlsx", sheet_name="Query_level")
detail = []
for name, path in FILES.items():
    terms, term2entries = build_index(load_nighantu(name, path))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5))
    matrix = vec.fit_transform(terms)
    q = queries[(queries.Nighantu == name) & (queries.Method == "Levenshtein")]
    for level, d in q.groupby("Char_error_rate"):
        sim = (vec.transform(d.Noisy_query.astype(str)) @ matrix.T).toarray()
        for row, r in zip(sim, d.itertuples()):
            rank = rank_of_gold(row, terms, term2entries, term2entries[r.Gold_term])
            detail.append({"Nighantu": name, "Char_error_rate": level,
                           "Gold_term": r.Gold_term, "Noisy_query": r.Noisy_query,
                           "TFIDF_rank": rank,
                           "Levenshtein_rank": r.Rank_of_gold_entry})
detail = pd.DataFrame(detail)

pooled, per_text, tests = [], [], []
for level, d in detail.groupby("Char_error_rate"):
    pooled.append({"Char_error_rate": level, **scores(d.TFIDF_rank)})
    x, y, p = mcnemar(list(d.Levenshtein_rank == 1), list(d.TFIDF_rank == 1))
    tests.append({"Char_error_rate": level, "Only Levenshtein correct": x,
                  "Only TF-IDF correct": y, "Exact McNemar p": p})
for (name, level), d in detail.groupby(["Nighantu", "Char_error_rate"]):
    per_text.append({"Nighantu": name, "Char_error_rate": level, **scores(d.TFIDF_rank)})

with pd.ExcelWriter("tfidf_retrieval_results.xlsx") as w:
    pd.DataFrame(pooled).to_excel(w, sheet_name="Pooled_summary", index=False)
    pd.DataFrame(per_text).to_excel(w, sheet_name="Per_nighantu", index=False)
    pd.DataFrame(tests).to_excel(w, sheet_name="McNemar_vs_Levenshtein", index=False)
    detail.to_excel(w, sheet_name="Query_level", index=False)
print(pd.DataFrame(pooled).to_string(index=False))
print(pd.DataFrame(tests).to_string(index=False))
