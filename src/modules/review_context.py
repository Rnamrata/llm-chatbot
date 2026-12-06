"""What the model reads in a code-review chat (Ask Lens).

The whole file, with a number at the start of every line, and every finding. A
search for "the 5 best-matching passages" left out the methods people asked about,
and code without line numbers made the model guess them. Only a file too long for
the model's context falls back to searching, and those passages are numbered too.
"""
import json
import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src import config

SEVERITY_ORDER = ['critical', 'high', 'medium', 'low', 'info']


def number_lines(code, start=1):
    """'35:     return total / len(products)': the number, a colon and a space, then the line as it is"""
    lines = code.split('\n')
    if lines and lines[-1] == '':
        lines.pop()  # a file's final newline is not a line of its own
    width = len(str(start + len(lines) - 1))
    return '\n'.join(f'{n:>{width}}: {line}' for n, line in enumerate(lines, start))


def parse_why(text):
    """A finding's stored "why" card, or None when it has none or it can't be read"""
    if not text:
        return None
    try:
        why = json.loads(text)
    except ValueError:
        return None
    return why if isinstance(why, dict) and why.get('reason') else None


def findings_text(findings):
    """Every finding on its own line, most serious first, then by line"""
    if not findings:
        return 'The automated review found no issues.'

    rank = {severity: i for i, severity in enumerate(SEVERITY_ORDER)}
    ordered = sorted(findings, key=lambda f: (rank.get(f.get('severity'), len(rank)), f.get('line') or 0))

    rows = []
    for f in ordered:
        where = f"line {f['line']}" if f.get('line') else 'whole file'
        labels = ', '.join(x for x in (f.get('severity') or 'info', f.get('category'), f.get('finding_source')) if x)
        row = f"- {where} ({labels}): {f.get('message', '')}"
        if f.get('suggestion'):
            row += f" Suggested fix: {f['suggestion']}"
        why = parse_why(f.get('why_json'))
        if why:
            source = f"{why.get('source')}, {why.get('url')}" if why.get('url') else why.get('source')
            row += f" Why it matters: {why['reason']} (Source: {source})"
        rows.append(row)
    return '\n'.join(rows)


LINE_MENTION = re.compile(r'\blines?\s+(\d+)(?:\s*(?:-|–|to|and|,)\s*(\d+))?', re.IGNORECASE)
MAX_CARD_SOURCES = 3


def lines_named_in(text):
    """The line numbers a question or answer names: "line 20", "lines 20-24", "lines 3 and 7" """
    lines = []
    for m in LINE_MENTION.finditer(text or ''):
        lines += [int(n) for n in m.groups() if n]
    return lines


def card_sources(findings):
    """Each finding's line with the source its card cites, and the card's topic: [{'line', 'source', 'url', 'id', 'title'}]"""
    cards = []
    for f in findings:
        why = parse_why(f.get('why_json'))
        if why and why.get('source') and f.get('line'):
            cards.append({'line': f['line'], 'source': why['source'], 'url': why.get('url') or '',
                          'id': why.get('id') or '', 'title': why.get('title') or ''})
    return cards


# Words too general to tell one card's topic from another's ("File or connection never closed"),
# including everyday words a card's id or title happens to use ("The any type", "off-by-one")
_TOPIC_STOPWORDS = {
    'from', 'with', 'into', 'that', 'this', 'than', 'used', 'uses', 'code', 'text', 'value', 'values', 'outside',
    'without', 'anyway', 'before', 'after', 'while', 'several', 'never', 'instead', 'built', 'missing', 'changes',
    'compared', 'something', 'check', 'checks', 'switched', 'kept',
    'the', 'and', 'not', 'any', 'one', 'can', 'end', 'run', 'its', 'are', 'for', 'but', 'let', 'call', 'off',
    'file', 'error', 'data', 'number', 'array', 'objects', 'written', 'caught',
}

# How many of another card's topic words the answer's prose must use to count as being about it
_OTHER_TOPIC_MIN_WORDS = 2


def _topic_words(card):
    """The words that name a card's topic: its id's parts and its title's distinctive words"""
    text = f"{card.get('id', '')} {card.get('title', '')}".lower()
    return {w for w in re.findall(r'[a-z]+', text) if len(w) >= 3 and w not in _TOPIC_STOPWORDS}


def _words(text):
    return set(re.findall(r'[a-z]+', text.lower().replace('-', ' ')))


def _prose(answer):
    """The answer without its code: fenced blocks and `inline` code"""
    return re.sub(r'`[^`\n]*`', ' ', re.sub(r'```.*?(```|$)', ' ', answer, flags=re.S))


def _about_another_topic(answer, card, cards):
    """
    Whether the answer talks about another finding's topic and not this card's. An answer
    that names no topic (only code, say) is given the benefit of the doubt: only the prose
    counts towards another topic, and it must use at least two of that topic's words.
    """
    if _topic_words(card) & _words(answer):
        return False
    prose = _words(_prose(answer))
    return any(other.get('id') != card.get('id') and len(_topic_words(other) & prose) >= _OTHER_TOPIC_MIN_WORDS
               for other in cards)


def with_card_sources(answer, question, docs):
    """
    The answer with the sources of the findings it is about added at the end.

    The model was asked to cite them and mostly didn't, so Lens adds them itself:
    the findings on the lines the question names or, when it names none, the
    lines the answer talks about. A source the answer already links is not repeated,
    and none is added when the answer is about another finding's topic instead.
    """
    cards = next((d.metadata.get('cards') for d in docs if d.metadata.get('type') == 'review_findings'), None)
    if not cards:
        return answer

    lines = lines_named_in(question) or lines_named_in(answer)
    sources = []
    for line in lines:
        for card in cards:
            pair = (card['source'], card['url'])
            if card['line'] != line or pair in sources or (card['url'] or card['source']) in answer:
                continue
            if _about_another_topic(answer, card, cards):
                continue
            sources.append(pair)
    if not sources:
        return answer

    rows = [f'- [{name}]({url})' if url else f'- {name}' for name, url in sources[:MAX_CARD_SOURCES]]
    return answer.rstrip() + '\n\n' + ('Source:' if len(rows) == 1 else 'Sources:') + '\n' + '\n'.join(rows)


def _chunk_body(doc):
    """A stored code chunk without the 'File.java, lines 3-20:' header file_manager adds"""
    m = doc.metadata
    header = f"{m.get('source')}, lines {m.get('start_line')}-{m.get('end_line')}:\n"
    text = doc.page_content
    return text[len(header):] if text.startswith(header) else text


class ReviewContextRetriever(BaseRetriever):
    """
    Gives the chain one review's code and findings instead of a similarity search.
    Same interface as any LangChain retriever, so ChatSession uses it like the others.
    """
    vector_store: Any = None
    review_id: str = ''
    k: int = 5
    max_code_chars: int = config.REVIEW_FULL_CODE_CHARS

    @property
    def filter(self):
        """The same scope a search retriever for this review would use"""
        return {'review_id': self.review_id}

    def _get_relevant_documents(self, query, *, run_manager=None):
        stored = self.vector_store.vectorstore.get(where=self.filter, include=['documents', 'metadatas'])

        source = None
        findings = []
        for text, metadata in zip(stored['documents'], stored['metadatas']):
            metadata = metadata or {}
            if metadata.get('type') == 'code_review_source':
                source = Document(page_content=text, metadata=metadata)
            elif metadata.get('type') == 'review_finding':
                findings.append(metadata)

        if source is None:
            return []

        filename = source.metadata.get('source') or 'the file'
        language = source.metadata.get('language') or 'unknown'
        code = source.page_content

        if len(code) <= self.max_code_chars:
            code_doc = Document(
                page_content=(
                    f'File: {filename} (language: {language}). The complete file, '
                    f'each line starting with its line number:\n{number_lines(code)}'
                ),
                metadata={**source.metadata, 'type': 'code_review_source'},
            )
            code_docs = [code_doc]
        else:
            code_docs = self._passages(query, filename, language)

        findings_doc = Document(
            page_content=f'Findings of the automated review of {filename}:\n{findings_text(findings)}',
            metadata={'source': filename, 'type': 'review_findings', 'review_id': self.review_id,
                      'cards': card_sources(findings)},
        )
        return code_docs + [findings_doc]

    def _passages(self, query, filename, language):
        """For a file too long to send whole: the passages that best match the question, numbered"""
        found = self.vector_store.search(query, k=self.k * 3, filter=self.filter)
        chunks = [d for d in found if d.metadata.get('type') == 'code_review'][:self.k]
        chunks.sort(key=lambda d: d.metadata.get('start_line') or 0)

        docs = []
        for i, chunk in enumerate(chunks):
            start = chunk.metadata.get('start_line') or 1
            header = (
                f'File: {filename} (language: {language}). The file is too long to show whole; '
                'these are the parts that best match the question, each line starting with its line number:\n'
                if i == 0 else '...\n'
            )
            docs.append(Document(page_content=header + number_lines(_chunk_body(chunk), start), metadata=chunk.metadata))
        return docs
