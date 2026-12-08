import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from s1rag.ingest import index
from s1rag.llm.embed import EmbeddingUsage
from tests.support import settings_with_fake_keys
from tests.test_index_resume import _chunk


class _Upserts:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def upsert(self, collection_name: str, points: list) -> None:
        self.batches.append([str(point.id) for point in points])


def _fake_embed(client, texts, *, model, batch_size, max_retries):
    return [[0.0] * index.DENSE_DIMENSIONS for _text in texts], EmbeddingUsage(model, 1, len(texts))


class EmbeddingQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings_with_fake_keys()
        self.settings.embedder.in_flight = 2

    def test_batches_are_upserted_in_order_and_counted(self) -> None:
        store, stats = _Upserts(), index._Stats()
        batches = [[_chunk(f"t{n}{m}", f"{n}-{m}") for m in range(2)] for n in range(3)]
        with patch.object(index, "embed_texts", side_effect=_fake_embed):
            with index._EmbeddingQueue(store, self.settings, stats) as queue:
                for batch in batches:
                    queue.submit(batch)
        self.assertEqual(store.batches, [[chunk.id for chunk in batch] for batch in batches])
        self.assertEqual((stats.chunks, stats.tokens), (6, 6))

    def test_no_more_than_in_flight_requests_are_out(self) -> None:
        store, released, out, most = _Upserts(), threading.Event(), [0], [0]
        lock = threading.Lock()

        def slow_embed(client, texts, **kwargs):
            with lock:
                out[0] += 1
                most[0] = max(most[0], out[0])
            released.wait(0.05)
            with lock:
                out[0] -= 1
            return _fake_embed(client, texts, **kwargs)

        with patch.object(index, "embed_texts", side_effect=slow_embed):
            with index._EmbeddingQueue(store, self.settings, index._Stats()) as queue:
                for n in range(5):
                    queue.submit([_chunk(f"t{n}", str(n))])
        self.assertEqual(most[0], 2)
        self.assertEqual(len(store.batches), 5)


class ExtractedPagesTests(unittest.TestCase):
    def test_pages_come_back_in_crawl_order_across_windows(self) -> None:
        work = [(f"https://gta.wiki/w/{n}", None, None) for n in range(7)]
        with (
            patch.object(index, "_EXTRACT_WINDOW", 3),
            patch.object(index, "read_page_chunks", side_effect=lambda page: page[0]),
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            pages = list(index._extracted_pages(pool, work))
        self.assertEqual(pages, [url for url, _path, _role in work])


if __name__ == "__main__":
    unittest.main()
