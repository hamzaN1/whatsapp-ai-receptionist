import pytest

from receptionist.rag import HashEmbedder, KnowledgeBase, chunk_markdown


def test_chunks_carry_heading_path():
    md = "# Prices\n\n## Whitening\nAED 1,800 per session.\n\n## Cleaning\nAED 450."
    chunks = chunk_markdown(md, "p.md")
    assert [c.heading for c in chunks] == ["Prices > Whitening", "Prices > Cleaning"]
    assert chunks[0].embed_text.startswith("Prices > Whitening")


def test_long_sections_are_split_on_paragraphs():
    md = "# Big\n\n" + "\n\n".join(f"Paragraph {i} " + "x" * 300 for i in range(6))
    chunks = chunk_markdown(md, "big.md", max_chars=900)
    assert len(chunks) > 1 and all(len(c.text) <= 900 for c in chunks)


@pytest.mark.parametrize(
    ("query", "expected_heading"),
    [
        ("Do you accept Daman insurance?", "Insurance we accept"),
        ("how much does whitening cost", "Teeth whitening"),
        ("where can I park my car", "Location and parking"),
        ("is root canal painful", "Is a root canal painful?"),
        ("cancellation fee", "Cancellations and rescheduling"),
    ],
)
def test_retrieval_finds_the_right_section(container, query, expected_heading):
    top = container.knowledge.search(query, k=1)[0]
    assert expected_heading in top.chunk.heading


def test_index_cache_is_reused_and_invalidated(tmp_path, settings):
    kdir = tmp_path / "kb"
    kdir.mkdir()
    (kdir / "a.md").write_text("# A\nHello world", encoding="utf-8")
    index = tmp_path / "index.npz"

    class CountingEmbedder(HashEmbedder):
        calls = 0

        def embed(self, texts):
            CountingEmbedder.calls += 1
            return super().embed(texts)

    emb = CountingEmbedder()
    KnowledgeBase.build(kdir, emb, index)
    KnowledgeBase.build(kdir, emb, index)
    assert CountingEmbedder.calls == 1  # second build loaded the cache

    (kdir / "a.md").write_text("# A\nChanged content", encoding="utf-8")
    KnowledgeBase.build(kdir, emb, index)
    assert CountingEmbedder.calls == 2  # content changed -> re-embedded
