# def ask_question(query, corpus):
#     relevance_treshold = 0.5
#     tokenized_corpus = [fragment.split(" ") for fragment in corpus]

#     bm25 = BM25Okapi(tokenized_corpus)

#     tokenized_query = query.split(" ")

#     scores = bm25.get_scores(tokenized_query)
#     # get relevant with bm25
#     # there is some treshold that has to be reached to count answer as relevant

#     # use relevant fragments with question and model

#     # how to handle summarization
#     return scores

# if __name__ == "__main__":
#     print(ask_question("needle", ['needle in a haystack', 'pin', 'pointy', 'okapi', 'tall horse', 'zebra', 'giraffe']))

import re
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any


def _format_ts(seconds: float) -> str:
    total_sec = max(0, int(seconds))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


@lru_cache(maxsize=2)
def _load_encoder(model_name: str):
    # Heavy: torch + transformers — only on first RAG use, not at uvicorn import.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@lru_cache(maxsize=1)
def _openai_client():
    from openai import OpenAI

    return OpenAI(
        base_url=os.getenv("RAG_API_BASE_URL", "https://shower-disco-fraction-hunting.trycloudflare.com/v1"),
        api_key=os.getenv("RAG_API_KEY", "reengineer"),
        timeout=110.0,
        max_retries=0,
    )


def _chat_completion(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    retries: int = 2,
):
    """Same organizer LLM as /ask — retry transient Cloudflare tunnel errors (502/503/530)."""
    client = _openai_client()
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
            )
        except Exception as e:
            last_err = e
            text = str(e)
            transient = any(code in text for code in ("502", "503", "530", "timeout", "Timeout"))
            if attempt < retries and transient:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


class MeetingRAG:
    def __init__(
        self,
        persist_dir: str = "rag_hf_db",
        collection_name: str = "meetings",
        # hf_embed_model: str = "BAAI/bge-m3",
        hf_embed_model: str = "all-MiniLM-L6-v2",
        chat_model: str | None = None,
    ):
        import chromadb

        self.encoder = _load_encoder(hf_embed_model)
        self.chat_model = chat_model or os.getenv("RAG_CHAT_MODEL", "gpt-oss-local")

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.encoder.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def add_transcript(self, meeting_id: str, segments: list[dict[str, Any]]) -> int:
        valid_segments: list[dict[str, Any]] = []
        for idx, seg in enumerate(segments):
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            seg_id = seg.get("id", idx)
            valid_segments.append(
                {
                    "doc_id": f"{meeting_id}_seg_{seg_id}",
                    "segment_id": seg_id,
                    "start": float(seg.get("start", 0.0)),
                    "end": float(seg.get("end", 0.0)),
                    "text": text,
                    "speaker": str(seg.get("speaker") or "UNKNOWN"),
                }
            )

        if not valid_segments:
            return 0

        texts = [s["text"] for s in valid_segments]
        embeddings = self._embed(texts)
        ids = [s["doc_id"] for s in valid_segments]
        metadatas = [
            {
                "meeting_id": meeting_id,
                "segment_id": s["segment_id"],
                "start": s["start"],
                "end": s["end"],
                "speaker": s["speaker"],
            }
            for s in valid_segments
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(valid_segments)

    # Keep the requested camelCase name available for integrations.
    def addTranscription(self, meeting_id: str, segments: list[dict[str, Any]]) -> int:
        return self.add_transcript(meeting_id, segments)

    @staticmethod
    def _speaker_label(speaker_id: str, aliases: dict[str, str] | None) -> str:
        """Display label for prompts only — does not change stored speaker IDs."""
        raw = str(speaker_id or "UNKNOWN")
        alias = (aliases or {}).get(raw, "").strip()
        if alias and alias != raw:
            return f"{alias} ({raw})"
        return raw

    def ask(
        self,
        question: str,
        n_results: int = 6,
        meeting_id: str | None = None,
        speaker_aliases: dict[str, str] | None = None,
    ) -> tuple[str, list[str], list[dict]]:
        # Retrieval stays unfiltered by speaker (questions "about" a person need others' turns).
        # Aliases are prompt-only: no re-embed, no Chroma metadata rewrite.
        query_embedding = self._embed([question])[0]
        where_filter = {"meeting_id": meeting_id} if meeting_id else None

        prefix = ""

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        max_distance = float(os.getenv("RAG_MAX_DISTANCE", "1.15"))
        relevant = [
            (doc, meta, distance)
            for doc, meta, distance in zip(docs, metas, distances)
            if distance is not None and distance <= max_distance
        ]
        docs = [item[0] for item in relevant]
        metas = [item[1] for item in relevant]
        if not docs:
            prefix = "Did not match any segments in the transcript. The answer is less trustworthy. "
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]

        aliases = {
            str(k): str(v).strip()
            for k, v in (speaker_aliases or {}).items()
            if str(v).strip()
        }
        context_parts = []
        for doc, meta in zip(docs, metas):
            m_id = meta.get("segment_id", "unknown")
            ts_range = f"{_format_ts(meta.get('start', 0))} - {_format_ts(meta.get('end', 0))}"
            speaker = self._speaker_label(meta.get("speaker", "UNKNOWN"), aliases)
            context_parts.append(f"[segment: {m_id} | speaker: {speaker} | time: {ts_range}]\n{doc}")

        context = "\n\n---\n\n".join(context_parts)
        alias_lines = [
            f"- {sid} = {name}"
            for sid, name in aliases.items()
            if name and name != sid
        ]
        alias_block = ""
        if alias_lines:
            alias_block = (
                "Speaker aliases (display names only; analysis IDs are unchanged):\n"
                + "\n".join(alias_lines)
                + "\n"
                "When the user refers to a person by alias, map that name to the speaker ID. "
                "Do not assume mentioning a name means only that speaker's turns matter — "
                "others may talk about them.\n\n"
            )
        prompt = (
            "Answer only using following fragments of transcripts.\n"
            "If the context does not contain enough evidence, say that the transcript does not provide enough information. "
            "Do not use outside knowledge or guess.\n"
            "For every factual claim, cite supporting source IDs exactly as [segment: ID]. "
            "Include speaker and timestamp when available. Prefer display names from aliases when referring to speakers.\n\n"
            f"{alias_block}"
            f"Context:\n{context}\n\n"
            f"Question:\n{question}"
        )

        response = _chat_completion(
            model=self.chat_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.2,
        )

        content = response.choices[0].message.content or ""
        cited_ids = set(re.findall(r"segment:\s*([^\|\]]+)", content, flags=re.IGNORECASE))
        cited_ids = {cid.strip() for cid in cited_ids}

        cited_docs = []
        cited_metas = []
        for doc, meta in zip(docs, metas):
            seg_id_str = str(meta.get("segment_id", "")).strip()
            if (cited_ids and seg_id_str in cited_ids) or (not cited_ids and doc.strip() and doc.strip() in content):
                cited_docs.append(doc)
                cited_metas.append(meta)

        if not cited_docs and not re.search(r"not enough information|insufficient information|does not provide enough", content, re.I):
            content = "No direct citations used, less trustworthy answer." + content

        return prefix + content, cited_docs, cited_metas

    def generate_report(
        self,
        instruction: str,
        utterances: list[dict[str, Any]],
        *,
        fmt: str = "md",
        speaker_aliases: dict[str, str] | None = None,
        filename: str | None = None,
    ) -> str:
        """Build a custom report from the full transcript via the chat LLM."""
        instruction = (instruction or "").strip()
        if not instruction:
            raise ValueError("Report instruction cannot be empty")

        fmt = (fmt or "md").strip().lower()
        if fmt not in ("txt", "md", "markdown"):
            raise ValueError("format must be txt or md")
        if fmt == "markdown":
            fmt = "md"

        aliases = {
            str(k): str(v).strip()
            for k, v in (speaker_aliases or {}).items()
            if str(v).strip()
        }

        lines: list[str] = []
        for seg in sorted(
            utterances or [],
            key=lambda u: (float(u.get("start", 0)), int(u.get("id", 0) or 0)),
        ):
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            speaker = self._speaker_label(str(seg.get("speaker") or "UNKNOWN"), aliases)
            start = _format_ts(float(seg.get("start", 0)))
            end = _format_ts(float(seg.get("end", 0)))
            lines.append(f"[{start}–{end}] {speaker}: {text}")

        if not lines:
            raise ValueError("No transcript text available for this meeting")

        transcript = "\n".join(lines)
        format_rule = (
            "Write the report as clean Markdown (headings, bullets, bold where useful)."
            if fmt == "md"
            else "Write the report as plain text only — no Markdown syntax."
        )
        prompt = (
            "You write meeting reports from a full transcript.\n"
            "Use only the transcript below. Do not invent facts that are not supported.\n"
            f"{format_rule}\n"
            "Follow the user's report request as closely as possible.\n"
            "Return only the report body — no preamble like 'Here is the report'.\n\n"
            f"Recording: {filename or 'unknown'}\n"
            f"User report request:\n{instruction}\n\n"
            f"Full transcript:\n{transcript}"
        )

        max_tokens = int(os.getenv("RAG_REPORT_MAX_TOKENS", "2048"))
        response = _chat_completion(
            model=self.chat_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.3,
            retries=3,
        )
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise RuntimeError("LLM returned an empty report")
        return content


# Spelling used by the application layer; keep MeetingRAG for existing callers.
MeetingRag = MeetingRAG

if __name__ == "__main__":
    rag = MeetingRAG()

    segments = [
        {
        "id": 0,
        "start": 0,
        "end": 0.92,
        "text": "which you probably already know."
        },
        {
        "id": 1,
        "start": 2.06,
        "end": 6.98,
        "text": "We want it to be original, something that people haven't thought of,"
        },
        {
        "id": 2,
        "start": 7.02,
        "end": 8.06,
        "text": "it's not out in the shops."
        },
        {
        "id": 3,
        "start": 9.38,
        "end": 14.82,
        "text": "Trendy, appealing to a wide market, but not a hunk of metal."
        },
        {
        "id": 4,
        "start": 15.56,
        "end": 20.12,
        "text": "And user-friendly, grannies to kids, maybe even pooches,"
        },
        {
        "id": 5,
        "start": 20.2,
        "end": 21.02,
        "text": "should be able to use it."
        },
        {
        "id": 6,
        "start": 22.8,
        "end": 23.16,
        "text": "Okay."
        },
        {
        "id": 7,
        "start": 24.14,
        "end": 25.96,
        "text": "First is the functional design."
        },
        {
        "id": 8,
        "start": 26.74,
        "end": 28.96,
        "text": "This is where we all go off and do our individual work."
        },
        {
        "id": 9,
        "start": 30,
        "end": 33.34,
        "text": "what needs need to be fulfilled by the product,"
        },
        {
        "id": 10,
        "start": 34.06,
        "end": 36.02,
        "text": "what effect the product has to have,"
        },
        {
        "id": 11,
        "start": 36.68,
        "end": 38.6,
        "text": "and how it's actually going to do that."
        },
        {
        "id": 12,
        "start": 39.76,
        "end": 43.94,
        "text": "Conceptual design, what we're thinking, how it's going to go,"
        },
        {
        "id": 13,
        "start": 44.28,
        "end": 45.46,
        "text": "and then the detailed design,"
        },
        {
        "id": 14,
        "start": 45.56,
        "end": 47.76,
        "text": "how we're actually going to put it into practice and make it work."
        },
        {
        "id": 15,
        "start": 50.36,
        "end": 51.58,
        "text": "Okay, right."
        },
        {
        "id": 16,
        "start": 51.88,
        "end": 53.84,
        "text": "We're going to practice with the pens"
        },
        {
        "id": 17,
        "start": 53.84,
        "end": 58.18,
        "text": "and draw our favourite animal on the whiteboard."
        },
        {
        "id": 18,
        "start": 58.18,
        "end": 59.04,
        "text": "I'll go first."
        }
    ]

    rag.add_transcript(meeting_id="111", segments=segments)
    print(rag.ask("Where are they going to draw?", meeting_id="111"))
