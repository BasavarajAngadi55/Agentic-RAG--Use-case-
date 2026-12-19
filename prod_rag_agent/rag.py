"""Milestone 1 (Part C): Policy Document Chunker + Hybrid RAG Search (BM25 + Vectors)."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from prod_rag_agent.db import DB_PATH, get_connection, init_sql_db

DOCS_DIR = Path(__file__).resolve().parent / "company_docs"


# ---------------------------------------------------------------------------
# 1. Local Vectorizer & Cosine Similarity (100% offline, zero GPU needed)
# ---------------------------------------------------------------------------
def build_vector(text: str) -> dict[str, float]:
    """Turns text into an L2-normalized vector of words + 3-letter subwords."""
    cleaned = re.sub(r"[^a-z0-9$]+", " ", text.lower()).strip()
    words = [w for w in cleaned.split() if len(w) > 1]
    # Character 3-grams help match word variations like "charge" <-> "charging"
    subwords = [f"#{w[i:i+3]}" for w in words if len(w) >= 4 for i in range(len(w) - 2)]

    counts = Counter(words * 2 + subwords)  # Give full words 2x weight
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {term: round(val / norm, 5) for term, val in counts.items()}


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Measures how close two vectors are (0.0 = unrelated, 1.0 = identical)."""
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(weight * vec_b.get(term, 0.0) for term, weight in vec_a.items())


# ---------------------------------------------------------------------------
# 2. Heading-Based Markdown Chunker
# ---------------------------------------------------------------------------
def chunk_markdown_docs(docs_dir: Path = DOCS_DIR) -> list[dict]:
    """Splits each .md policy file by '## ' section headers."""
    chunks: list[dict] = []
    for md_path in sorted(docs_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        doc_title = raw.splitlines()[0].lstrip("# ").strip() if raw.strip() else md_path.name
        sections = re.split(r"(?m)^##\s+", raw)

        for section in sections[1:]:  # Skip top title before the first '##'
            lines = section.strip().splitlines()
            heading = lines[0].strip()
            body = "\n".join(lines[1:]).strip()

            # Extract policy ID like 'REF-101' or 'WAR-201' from the heading
            match = re.search(r"\[([A-Z]+-\d+)\]", heading)
            section_id = match.group(1) if match else "GEN-000"
            full_text = f"{doc_title} — {heading}\n{body}"

            chunks.append(
                {
                    "chunk_id": f"{md_path.stem}::{section_id}",
                    "doc_name": md_path.name,
                    "section_id": section_id,
                    "heading": heading,
                    "content": full_text,
                    "embedding_json": json.dumps(build_vector(full_text)),
                }
            )
    return chunks


# ---------------------------------------------------------------------------
# 3. Store Chunks in SQLite (Vector Table + FTS5 Keyword Index)
# ---------------------------------------------------------------------------
def index_policy_docs() -> int:
    """Chunks all policy docs and stores both vectors and FTS5 index in company_ops.db."""
    if not DB_PATH.exists():
        init_sql_db(reset=False)

    conn = get_connection()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS policy_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_name TEXT NOT NULL,
            section_id TEXT NOT NULL,
            heading TEXT NOT NULL,
            content TEXT NOT NULL,
            embedding_json TEXT NOT NULL
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS policy_chunks_fts USING fts5(
            chunk_id UNINDEXED,
            section_id,
            heading,
            content
        );
        """
    )

    chunks = chunk_markdown_docs()
    cur.execute("DELETE FROM policy_chunks")
    cur.execute("DELETE FROM policy_chunks_fts")

    for ch in chunks:
        cur.execute(
            "INSERT INTO policy_chunks VALUES (?, ?, ?, ?, ?, ?)",
            (
                ch["chunk_id"],
                ch["doc_name"],
                ch["section_id"],
                ch["heading"],
                ch["content"],
                ch["embedding_json"],
            ),
        )
        cur.execute(
            "INSERT INTO policy_chunks_fts (chunk_id, section_id, heading, content) VALUES (?, ?, ?, ?)",
            (ch["chunk_id"], ch["section_id"], ch["heading"], ch["content"]),
        )

    conn.commit()
    conn.close()
    return len(chunks)


# ---------------------------------------------------------------------------
# 4. Hybrid Search = BM25 Keyword Rank + Vector Rank (Reciprocal Rank Fusion)
# ---------------------------------------------------------------------------
def search_policy_hybrid(query: str, top_k: int = 3) -> list[dict]:
    """Searches policy chunks using both FTS5 BM25 and Cosine Vector Similarity."""
    conn = get_connection(readonly=True)
    cur = conn.cursor()

    # Part A: BM25 Keyword Search (clean punctuation so FTS5 MATCH never errors)
    safe_terms = [t for t in re.findall(r"[a-zA-Z0-9]+", query) if len(t) > 1]
    bm25_ranks: dict[str, int] = {}
    if safe_terms:
        fts_query = " OR ".join(f'"{t}"' for t in safe_terms)
        rows = cur.execute(
            """
            SELECT chunk_id, bm25(policy_chunks_fts) AS score
            FROM policy_chunks_fts
            WHERE policy_chunks_fts MATCH ?
            ORDER BY score ASC
            LIMIT 10
            """,
            (fts_query,),
        ).fetchall()
        for rank_idx, row in enumerate(rows, start=1):
            bm25_ranks[row["chunk_id"]] = rank_idx

    # Part B: Vector Semantic Similarity
    query_vec = build_vector(query)
    all_rows = cur.execute("SELECT * FROM policy_chunks").fetchall()
    conn.close()

    vec_scored = []
    chunk_map = {}
    for row in all_rows:
        cid = row["chunk_id"]
        chunk_map[cid] = dict(row)
        sim = cosine_similarity(query_vec, json.loads(row["embedding_json"]))
        vec_scored.append((cid, sim))

    vec_scored.sort(key=lambda x: x[1], reverse=True)
    vec_ranks = {cid: idx for idx, (cid, sim) in enumerate(vec_scored, start=1) if sim > 0}
    vec_sims = dict(vec_scored)

    # Part C: Fuse Rankings using RRF -> score = 1/(60 + rank_bm25) + 1/(60 + rank_vec)
    results = []
    for cid, ch in chunk_map.items():
        r_bm25 = bm25_ranks.get(cid, 999)
        r_vec = vec_ranks.get(cid, 999)
        if r_bm25 == 999 and r_vec == 999:
            continue

        rrf = (0.0 if r_bm25 == 999 else 1.0 / (60 + r_bm25)) + (
            0.0 if r_vec == 999 else 1.0 / (60 + r_vec)
        )
        results.append(
            {
                "section_id": ch["section_id"],
                "doc_name": ch["doc_name"],
                "heading": ch["heading"],
                "rrf_score": round(rrf, 5),
                "vector_sim": round(vec_sims.get(cid, 0.0), 4),
                "bm25_rank": None if r_bm25 == 999 else r_bm25,
                "content": ch["content"],
            }
        )

    results.sort(key=lambda x: (x["rrf_score"], x["vector_sim"]), reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid Policy RAG CLI")
    parser.add_argument("--index", action="store_true", help="Chunk and index company_docs/*.md")
    parser.add_argument("--search", type=str, help="Test a Hybrid RAG search query")
    args = parser.parse_args()

    if args.index:
        total = index_policy_docs()
        print(f"[OK] Indexed {total} policy sections into {DB_PATH}")

    if args.search:
        print(f"\nQuery: {args.search!r}\n" + "-" * 70)
        for i, hit in enumerate(search_policy_hybrid(args.search, top_k=3), start=1):
            print(
                f"#{i} [{hit['section_id']}] ({hit['doc_name']}) "
                f"| RRF={hit['rrf_score']} | VecSim={hit['vector_sim']} | BM25Rank={hit['bm25_rank']}"
            )
            print(f"{hit['content']}\n")