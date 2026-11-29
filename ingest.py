"""
Run on your PC only:  python ingest.py
Reads PDFs from ./policies, chunks them by section, embeds them,
and uploads them to Supabase. Safe to re-run (replaces old chunks).

pip install pymupdf sentence-transformers supabase python-dotenv
.env file:  SUPABASE_URL=...   SUPABASE_SERVICE_KEY=...
"""
import os, re, statistics
from pathlib import Path

import fitz  # pymupdf
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

load_dotenv()

TARGET_TOKENS = 350      # aim for chunks about this size
MAX_TOKENS = 500         # a single paragraph above this gets split by sentences
OVERLAP_MAX = 80         # repeat the last paragraph only if it is this short
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # 384 dimensions


def tokens(text):
    return int(len(text.split()) * 1.3)   # rough estimate, good enough


# ---------- 1. Read the PDF as blocks (paragraph-like pieces) ----------
def read_blocks(pdf_path):
    doc = fitz.open(pdf_path)
    blocks = []
    for page_no, page in enumerate(doc, start=1):
        h = page.rect.height
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            if b["bbox"][1] < 40 or b["bbox"][3] > h - 40:   # skip header/footer
                continue
            spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = " ".join(" ".join(s["text"] for s in l["spans"]).strip() for l in b["lines"])
            text = re.sub(r"\s+", " ", text).strip()
            chars = sum(len(s["text"]) for s in spans)
            size = sum(s["size"] * len(s["text"]) for s in spans) / chars
            bold = all(("bold" in s["font"].lower()) or (s["flags"] & 16) for s in spans)
            blocks.append({"text": text, "size": size, "bold": bold, "page": page_no})
    return blocks


# ---------- 2. Find headings and group paragraphs into sections ----------
def build_sections(blocks):
    body = statistics.median(b["size"] for b in blocks)
    sections = []                        # each: {"title", "page", "paras": [(text, page)]}
    current = {"title": "Introduction", "page": 1, "paras": []}

    for b in blocks:
        t = b["text"]
        is_heading = (
            len(t) < 120
            and not t.endswith(".")
            and (b["size"] >= body * 1.15 or (b["bold"] and len(t) < 100))
        )
        if is_heading:
            if current["paras"]:
                sections.append(current)
            current = {"title": t, "page": b["page"], "paras": []}
        else:
            # glue paragraphs that were cut in the middle of a sentence
            if current["paras"] and not re.search(r"[.!?:;]$", current["paras"][-1][0]) and t[:1].islower():
                prev, pg = current["paras"][-1]
                current["paras"][-1] = (prev + " " + t, pg)
            else:
                current["paras"].append((t, b["page"]))
    if current["paras"]:
        sections.append(current)
    return sections


# ---------- 3. Chunk each section without splitting paragraphs ----------
def split_long(text):
    """Only used when ONE paragraph is too big: split on sentences."""
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if cur and tokens(cur + " " + s) > TARGET_TOKENS:
            parts.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_section(section):
    paras = []
    for text, page in section["paras"]:
        if tokens(text) > MAX_TOKENS:
            paras += [(p, page) for p in split_long(text)]
        else:
            paras.append((text, page))

    chunks, cur, cur_tok = [], [], 0
    for text, page in paras:
        t = tokens(text)
        if cur and cur_tok + t > TARGET_TOKENS:
            chunks.append(cur)
            last = cur[-1]
            # small overlap: repeat the last paragraph if it is short
            cur = [last] if tokens(last[0]) <= OVERLAP_MAX else []
            cur_tok = sum(tokens(p[0]) for p in cur)
        cur.append((text, page))
        cur_tok += t

    if cur and (not chunks or any(p not in chunks[-1] for p in cur)):
        chunks.append(cur)

    return [
        {
            "section": section["title"],
            "page": c[0][1],
            "content": "\n\n".join(p[0] for p in c),
        }
        for c in chunks
    ]


# ---------- 4. Embed and upload ----------
def main():
    sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
    model = SentenceTransformer(MODEL_NAME)

    for pdf in sorted(Path("policies").glob("*.pdf")):
        print(f"Reading {pdf.name} ...")
        blocks = read_blocks(pdf)
        chunks = []
        for sec in build_sections(blocks):
            chunks += chunk_section(sec)
        for i, c in enumerate(chunks):
            c["document"] = pdf.stem
            c["chunk_index"] = i

        # embed with the section name in front: helps search find the right chunk
        texts = [f'{c["document"]} | {c["section"]}\n{c["content"]}' for c in chunks]
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

        rows = [{**c, "embedding": v.tolist()} for c, v in zip(chunks, vectors)]

        sb.table("policy_chunks").delete().eq("document", pdf.stem).execute()
        for i in range(0, len(rows), 100):
            sb.table("policy_chunks").insert(rows[i:i + 100]).execute()
        print(f"  uploaded {len(rows)} chunks")


if __name__ == "__main__":
    main()
