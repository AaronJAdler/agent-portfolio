from repo_assistant.chunking import chunk_file, split_text


def test_empty_text_gives_no_chunks():
    assert split_text("") == []
    assert split_text("  \n\n  ") == []


def test_short_text_is_one_chunk():
    assert split_text("# Title\n\nOne paragraph.") == ["# Title\n\nOne paragraph."]


def test_paragraphs_are_packed_up_to_the_limit():
    text = "\n\n".join(f"paragraph {i} " + "x" * 40 for i in range(10))
    chunks = split_text(text, max_chars=120)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    # Nothing is lost or duplicated.
    assert "\n\n".join(chunks) == text


def test_oversized_block_and_oversized_line_are_split():
    block = "\n".join(f"line {i} " + "y" * 30 for i in range(20))
    long_line = "z" * 500
    chunks = split_text(f"{block}\n\n{long_line}", max_chars=100)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(c for c in chunks if set(c) == {"z"}) == long_line


def test_chunk_file_numbers_chunks_and_carries_location():
    chunks = chunk_file("repo", "docs/a.md", "a\n\n" + "b" * 50, "https://x", max_chars=20)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].embedding_text.startswith("repo/docs/a.md\n")
