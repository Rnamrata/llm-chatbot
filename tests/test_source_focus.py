"""Which sources a document question reads: the ones it names, and only close matches"""
from langchain_core.documents import Document

from src.modules.document_context import DocumentRetriever, sources_asked_about

BOOK = {'source': 'Hands-On_Large_Language_Models.pdf', 'name': 'Hands-On_Large_Language_Models.pdf', 'type': 'file_upload', 'status': 'ready'}
MEDIUM = {'source': 'https://medium.com/ml-intro', 'name': 'Introduction to Machine Learning', 'type': 'web', 'status': 'ready'}
VIDEO = {'source': 'https://youtu.be/agents', 'name': 'Anthropic Engineers on Agents', 'type': 'youtube', 'status': 'ready'}


class _Library:
    def __init__(self, *items):
        self.items = list(items)

    def list(self):
        return {'sources': self.items}


class _Store:
    """Each source's passages at set distances (closest first), filtered like Chroma"""

    def __init__(self, distances):
        self.hits = [
            (Document(page_content=f'{source} passage {i}', metadata={'source': source, 'type': 'web'}), d)
            for source, ds in distances.items()
            for i, d in enumerate(ds)
        ]
        self.searched = []

    def similarity_search_with_score(self, query, k=4, filter=None):
        allowed = _sources_in(filter)
        self.searched.append(allowed)
        found = [h for h in self.hits if allowed is None or h[0].metadata['source'] in allowed]
        return sorted(found, key=lambda h: h[1])[:k]


def _sources_in(where):
    """The sources a Chroma filter allows, or None for every source"""
    for part in where.get('$and', [where]):
        wanted = part.get('source')
        if isinstance(wanted, str):
            return {wanted}
        if isinstance(wanted, dict):
            return set(wanted['$in'])
    return None


class _VectorStore:
    def __init__(self, store):
        self.vectorstore = store
        self.retriever_filters = []

    def get_retriever(self, k, filter):
        self.retriever_filters.append(_sources_in(filter))
        store = self.vectorstore

        class _R:
            def invoke(self, query):
                return [doc for doc, _ in store.similarity_search_with_score(query, k=k, filter=filter)]
        return _R()


def _read(question, distances, chat_sources, library=None):
    vector_store = _VectorStore(_Store(distances))
    retriever = DocumentRetriever(vector_store=vector_store, k=8, sources=chat_sources, library=library)
    docs = retriever.invoke(question)
    return [d.metadata['source'] for d in docs], vector_store


# ---------- a question that names a source ----------

def test_a_question_about_the_pdf_reads_only_the_pdf():
    assert sources_asked_about('what is a transformer model in LLM pdf?', [BOOK, MEDIUM]) == [BOOK]


def test_a_question_naming_a_source_reads_that_source():
    assert sources_asked_about('What does Introduction to Machine Learning say about MSE?', [BOOK, MEDIUM, VIDEO]) == [MEDIUM]
    assert sources_asked_about('what do the engineers say in the video?', [BOOK, MEDIUM, VIDEO]) == [VIDEO]


def test_a_question_that_names_no_source_or_all_of_them_reads_them_all():
    assert sources_asked_about('what is gradient descent?', [BOOK, MEDIUM]) == []
    assert sources_asked_about('what does the book say?', [BOOK]) == []


def test_a_chat_with_several_sources_searches_only_the_one_asked_about():
    found, vector_store = _read(
        'what is a transformer model in LLM pdf?',
        {BOOK['source']: [0.5] * 10, MEDIUM['source']: [0.8] * 5},
        [BOOK['source'], MEDIUM['source']],
        library=_Library(BOOK, MEDIUM),
    )

    assert set(found) == {BOOK['source']}
    assert len(found) == 8
    assert vector_store.retriever_filters == [{BOOK['source']}]


def test_a_chat_on_every_source_searches_only_the_one_asked_about():
    found, _ = _read('what is attention in the pdf?', {BOOK['source']: [0.5] * 10, MEDIUM['source']: [0.4] * 5}, [], library=_Library(BOOK, MEDIUM))

    assert set(found) == {BOOK['source']}


def test_a_source_asked_about_outside_the_chat_is_not_read():
    found, _ = _read('what does the video say?', {BOOK['source']: [0.5] * 10, MEDIUM['source']: [0.4] * 5}, [BOOK['source'], MEDIUM['source']], library=_Library(BOOK, MEDIUM, VIDEO))

    assert VIDEO['source'] not in found


# ---------- several sources: only close matches ----------

def test_a_source_far_from_the_question_gives_its_places_to_the_best_matches():
    found, _ = _read('what is a transformer?', {BOOK['source']: [0.49 + i / 100 for i in range(10)], MEDIUM['source']: [0.80, 0.81, 0.82, 0.83]}, [BOOK['source'], MEDIUM['source']])

    assert found == [BOOK['source']] * 8


def test_sources_close_to_the_question_all_get_their_share():
    found, _ = _read('what is reinforcement learning?', {BOOK['source']: [0.47 + i / 100 for i in range(10)], MEDIUM['source']: [0.46, 0.47, 0.48, 0.59]}, [BOOK['source'], MEDIUM['source']])

    assert found.count(MEDIUM['source']) == 4
    assert found.count(BOOK['source']) == 4


def test_a_source_close_to_the_question_is_read_in_full_even_when_its_later_passages_are_further():
    found, _ = _read('how does gradient descent work?', {MEDIUM['source']: [0.28, 0.56, 0.57, 0.64, 0.66, 0.70, 0.71, 0.72], BOOK['source']: [0.69] * 10, VIDEO['source']: [0.74] * 4}, [BOOK['source'], MEDIUM['source'], VIDEO['source']])

    assert found == [MEDIUM['source']] * 8


def test_a_general_question_still_reads_every_source():
    found, _ = _read('summarize the main ideas', {BOOK['source']: [0.65] * 10, MEDIUM['source']: [0.87] * 4, VIDEO['source']: [0.885] * 4}, [BOOK['source'], MEDIUM['source'], VIDEO['source']])

    assert set(found) == {BOOK['source'], MEDIUM['source'], VIDEO['source']}
