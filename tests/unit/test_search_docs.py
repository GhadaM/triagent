from pathlib import Path

from triagent.search.docs import (
    MAX_CHUNK_CHARS,
    anchor,
    chunk_page,
    clean_markdown,
    docs_query,
    page_url,
)

PAGE = """---
title: "Persistent Volumes"
weight: 20
---
Intro about {{< glossary_tooltip text="volumes" term_id="volume" >}}.

{{< note >}}
A note.
{{< /note >}}

## Lifecycle of a volume and claim

Binding happens here.

```shell
## not a heading
kubectl get pvc
```

### Reclaiming {#reclaim}

Retain or delete.
"""
URL = "https://kubernetes.io/docs/concepts/storage/persistent-volumes/"


def test_page_url() -> None:
    assert page_url(Path("concepts/storage/persistent-volumes.md")) == URL
    assert page_url(Path("concepts/storage/_index.md")) == (
        "https://kubernetes.io/docs/concepts/storage/"
    )


def test_anchor_matches_hugo_and_custom_ids() -> None:
    assert anchor("Lifecycle of a volume and claim") == (
        "Lifecycle of a volume and claim",
        "lifecycle-of-a-volume-and-claim",
    )
    assert anchor("Reclaiming {#reclaim}") == ("Reclaiming", "reclaim")


def test_clean_markdown_keeps_glossary_words_and_drops_shortcodes() -> None:
    cleaned = clean_markdown(PAGE)
    assert "about volumes." in cleaned
    assert "{{" not in cleaned
    assert "A note." in cleaned


def test_chunks_follow_headings_but_not_code() -> None:
    chunks = chunk_page(PAGE, URL)
    assert [c.heading for c in chunks] == [
        "Persistent Volumes",
        "Lifecycle of a volume and claim",
        "Reclaiming",
    ]
    assert chunks[1].url == f"{URL}#lifecycle-of-a-volume-and-claim"
    assert "## not a heading" in chunks[1].text
    assert chunks[2].url == f"{URL}#reclaim"
    assert {c.page_title for c in chunks} == {"Persistent Volumes"}
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_sections_are_split() -> None:
    body = "\n\n".join(["word " * 100] * 10)
    chunks = chunk_page(f"## Big\n\n{body}", "https://x/")
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)


def test_docs_query_removes_urls() -> None:
    query = docs_query("PVC pending", "see https://kubernetes.io/docs/concepts/storage/")
    assert "kubernetes.io" not in query
