"""Offline cache lifecycle, concurrency and grounded citation regressions."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.core.database import Base
from app.models.paper import PaperChunk, ResearchPaper
from app.models.user import User
from app.services.embedding_service import embedding_service
from app.services.paper_service import PaperService
from app.services.pdf_service import pdf_service
from app.services.rag_service import RagService
from app.services.sarvam_client import sarvam_client
from app.services.storage_service import storage_service
from app.services.vector_service import VectorService


@pytest_asyncio.fixture
async def cache_db():
    """Use an isolated SQLite database, not PostgreSQL or the application DB."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest.fixture
def vectors(monkeypatch):
    """Use a fresh cache with tiny deterministic embeddings and a bounded LRU."""
    settings = get_settings()
    monkeypatch.setattr(settings, "EMBEDDING_DIM", 3)
    monkeypatch.setattr(settings, "FAISS_CACHE_MAX_USERS", 2)
    # The test runner may load unrelated dependencies; keep RSS guards active
    # but measure the cache bound by entry count instead of machine RSS.
    monkeypatch.setattr(settings, "MEMORY_SOFT_LIMIT_MB", 8192)
    service = VectorService()
    monkeypatch.setattr("app.services.paper_service.vector_service", service)
    monkeypatch.setattr("app.services.rag_service.vector_service", service)
    return service


def vector(values):
    import numpy as np

    return np.array(values, dtype=np.float32)


async def seed_paper(db, user_id, suffix, embeddings):
    user = await db.get(User, user_id)
    if user is None:
        user = User(
            id=user_id, email=f"{user_id}@example.test", full_name=user_id, password_hash="test"
        )
        db.add(user)
        await db.flush()
    paper_id = f"paper-{suffix}"
    paper = ResearchPaper(
        id=paper_id,
        user_id=user_id,
        title=f"Paper {suffix}",
        original_filename="sample.pdf",
        storage_key=f"papers/{user_id}/{paper_id}.pdf",
        file_size_bytes=1,
        status="completed",
        chunk_count=len(embeddings),
    )
    db.add(paper)
    await db.flush()
    for i, values in enumerate(embeddings):
        db.add(
            PaperChunk(
                id=f"{suffix}-{i}",
                user_id=user_id,
                paper_id=paper_id,
                chunk_index=i,
                page_number=i + 1,
                content=f"Excerpt {suffix}-{i}",
                token_count=2,
                embedding_bytes=vector(values).tobytes(),
            )
        )
    await db.commit()
    return user, paper


@pytest.mark.asyncio
async def test_concurrent_first_access_and_user_isolation(cache_db, vectors, monkeypatch):
    await seed_paper(cache_db, "alice", "alice", [(1, 0, 0), (0, 1, 0)])
    await seed_paper(cache_db, "bob", "bob", [(0, 0, 1)])
    started = asyncio.Event()
    release = asyncio.Event()
    entered = asyncio.Event()
    calls = []
    original = vectors._build_user_index

    async def build(db, user_id):
        calls.append(user_id)
        if user_id == "alice":
            started.set()
            await release.wait()
        return await original(db, user_id)

    async def load(user_id):
        entered.set()
        return await vectors.get_or_load_user_index(cache_db, user_id)

    monkeypatch.setattr(vectors, "_build_user_index", build)
    tasks = [asyncio.create_task(vectors.get_or_load_user_index(cache_db, "alice"))]
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        tasks.append(asyncio.create_task(load("alice")))
        await asyncio.wait_for(entered.wait(), timeout=10)
        entered.clear()
        tasks.append(asyncio.create_task(load("bob")))
        await asyncio.wait_for(entered.wait(), timeout=10)
        release.set()
        a1, a2, b = await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)

    assert calls == ["alice", "bob"]
    assert a1 is a2
    assert a1 is not b
    assert a1.index.ntotal == 2
    assert b.index.ntotal == 1
    assert a1.chunk_ids == ["alice-0", "alice-1"]
    assert b.chunk_ids == ["bob-0"]
    assert a1.paper_ids == ["paper-alice"] * 2
    assert b.paper_ids == ["paper-bob"]
    assert await vectors.search_user_chunks(
        cache_db, "alice", vector((1, 0, 0)), min_score=0.5
    ) == [("alice-0", 1.0)]
    assert await vectors.search_user_chunks(
        cache_db, "bob", vector((1, 0, 0)), min_score=0.5
    ) == []


@pytest.mark.asyncio
async def test_lru_eviction_rebuilds_from_persisted_embeddings(cache_db, vectors):
    await seed_paper(cache_db, "alice", "alice", [(1, 0, 0)])
    _, bob = await seed_paper(cache_db, "bob", "bob", [(0, 1, 0)])
    await seed_paper(cache_db, "charlie", "charlie", [(0, 0, 1)])
    a = await vectors.get_or_load_user_index(cache_db, "alice")
    b = await vectors.get_or_load_user_index(cache_db, "bob")
    assert await vectors.get_or_load_user_index(cache_db, "alice") is a
    await vectors.get_or_load_user_index(cache_db, "charlie")
    assert list(vectors._cache) == ["alice", "charlie"]

    # Simulate new persisted data while Bob's entry is evicted.
    cache_db.add(
        PaperChunk(
            id="bob-new",
            user_id="bob",
            paper_id=bob.id,
            chunk_index=1,
            page_number=2,
            content="New passage",
            embedding_bytes=vector((1, 0, 0)).tobytes(),
        )
    )
    await cache_db.commit()
    rebuilt = await vectors.get_or_load_user_index(cache_db, "bob")
    assert rebuilt is not b
    assert rebuilt.index.ntotal == 2
    assert rebuilt.chunk_ids == ["bob-0", "bob-new"]
    assert rebuilt.paper_ids == [bob.id, bob.id]
    assert await vectors.search_user_chunks(
        cache_db, "bob", vector((1, 0, 0)), min_score=0.5
    ) == [("bob-new", 1.0)]
    assert list(vectors._cache) == ["charlie", "bob"]


@pytest.mark.asyncio
async def test_deletion_invalidates_only_owners_cache(cache_db, vectors, monkeypatch):
    _, paper = await seed_paper(cache_db, "alice", "alice", [(1, 0, 0)])
    await seed_paper(cache_db, "alice", "other", [(0, 1, 0)])
    await seed_paper(cache_db, "bob", "bob", [(0, 0, 1)])
    old = await vectors.get_or_load_user_index(cache_db, "alice")
    bob = await vectors.get_or_load_user_index(cache_db, "bob")
    delete_file = AsyncMock()
    monkeypatch.setattr(storage_service, "delete_file", delete_file)

    await PaperService().delete_paper(cache_db, "alice", paper.id)

    delete_file.assert_awaited_once_with(paper.storage_key)
    fresh = await vectors.get_or_load_user_index(cache_db, "alice")
    assert fresh is not old
    assert fresh.chunk_ids == ["other-0"]
    assert fresh.paper_ids == ["paper-other"]
    assert fresh.index.ntotal == 1
    assert await vectors.get_or_load_user_index(cache_db, "bob") is bob


@pytest.mark.asyncio
async def test_reprocessing_invalidates_old_chunk_mapping(cache_db, vectors, monkeypatch, tmp_path):
    user, paper = await seed_paper(cache_db, "alice", "alice", [(1, 0, 0)])
    await seed_paper(cache_db, "bob", "bob", [(0, 0, 1)])
    old = await vectors.get_or_load_user_index(cache_db, "alice")
    bob = await vectors.get_or_load_user_index(cache_db, "bob")

    # Avoid scheduling real background processing; invoke the actual ingestion
    # function after the lifecycle request, with deterministic extracted text.
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"synthetic test path")
    service = PaperService()
    monkeypatch.setattr(storage_service, "get_existing_path", lambda _key: path)
    monkeypatch.setattr(service, "_schedule_background_processing", lambda **kwargs: None)
    monkeypatch.setattr(
        pdf_service,
        "extract_text",
        AsyncMock(
            return_value=SimpleNamespace(
                page_count=1, is_scanned=False, authors_hint=None, title_hint=None,
                pages=[(1, "The updated paper contains a replacement indexed passage.")],
            )
        ),
    )
    monkeypatch.setattr(embedding_service, "embed_texts", AsyncMock(return_value=[vector((0, 1, 0))]))
    paper, job = await service.reprocess_paper(cache_db, user, paper.id)
    await service._process_local_pdf(cache_db, user.id, paper, job, path)

    fresh = await vectors.get_or_load_user_index(cache_db, "alice")
    assert fresh is not old
    assert fresh.index.ntotal == len(fresh.chunk_ids) == len(fresh.paper_ids) == 1
    assert fresh.chunk_ids[0] != "alice-0"
    assert fresh.paper_ids == [paper.id]
    assert await vectors.search_user_chunks(
        cache_db, "alice", vector((1, 0, 0)), min_score=0.5
    ) == []
    assert await vectors.search_user_chunks(
        cache_db, "alice", vector((0, 1, 0)), min_score=0.5
    ) == [(fresh.chunk_ids[0], 1.0)]
    assert await vectors.get_or_load_user_index(cache_db, "bob") is bob


@pytest.mark.asyncio
async def test_stale_hits_do_not_shift_citation_numbers(cache_db, vectors, monkeypatch):
    user, paper = await seed_paper(
        cache_db, "alice", "alice", [(1, 0, 0), (0.8, 0.6, 0), (0.6, 0.8, 0)]
    )
    await vectors.get_or_load_user_index(cache_db, "alice")
    # Simulate the interval between a committed deletion/reprocess and cache invalidation.
    await cache_db.execute(delete(PaperChunk).where(PaperChunk.id == "alice-0"))
    await cache_db.commit()
    rag = RagService()
    conversation = await rag.create_conversation(cache_db, user, "Sources", [paper.id])
    monkeypatch.setattr(embedding_service, "embed_query", AsyncMock(return_value=vector((1, 0, 0))))
    reply = AsyncMock(
        return_value={
            "answer": "Grounded in the first live passage [Source 1].",
            "cited_source_indices": [1],
            "follow_up_questions": [],
        }
    )
    monkeypatch.setattr(sarvam_client, "chat_json", reply)

    _, assistant = await rag.ask_question(cache_db, user, conversation.id, "Which source?")

    prompt = reply.await_args.kwargs["messages"][-1]["content"]
    assert "[Source 1] Paper: Paper alice | Page: 2 | ChunkID: alice-1" in prompt
    assert "[Source 2] Paper: Paper alice | Page: 3 | ChunkID: alice-2" in prompt
    assert "ChunkID: alice-0" not in prompt
    assert [citation["chunk_id"] for citation in assistant.citations] == ["alice-1"]


@pytest.mark.asyncio
async def test_all_stale_hits_do_not_call_ai(cache_db, vectors, monkeypatch):
    user, paper = await seed_paper(cache_db, "alice", "alice", [(1, 0, 0)])
    await vectors.get_or_load_user_index(cache_db, "alice")
    await cache_db.execute(delete(PaperChunk).where(PaperChunk.id == "alice-0"))
    await cache_db.commit()
    rag = RagService()
    conversation = await rag.create_conversation(cache_db, user, "Sources", [paper.id])
    monkeypatch.setattr(embedding_service, "embed_query", AsyncMock(return_value=vector((1, 0, 0))))
    reply = AsyncMock(
        return_value={"answer": "Unexpected ungrounded answer", "cited_source_indices": [],
                      "follow_up_questions": []}
    )
    monkeypatch.setattr(sarvam_client, "chat_json", reply)

    _, assistant = await rag.ask_question(cache_db, user, conversation.id, "Which source?")

    reply.assert_not_awaited()
    assert assistant.citations == []
    assert "could not find any indexed passages" in assistant.content
