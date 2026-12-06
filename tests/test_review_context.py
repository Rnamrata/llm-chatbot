import io
from typing import Any, List

from langchain_core.documents import Document

from tests.conftest import FakeOllamaLLM

PYTHON = (
    "def average_price(products):\n"
    "    total = sum(p.price for p in products)\n"
    "    return total / len(products)\n"
    "\n"
    "def page(items, n):\n"
    "    return items[n * 10:(n + 1) * 10]\n"
)
FINDINGS = [
    {'file': 'shop.py', 'line': 5, 'severity': 'low', 'message': 'Magic number 10', 'category': 'maintainability'},
    {'file': 'shop.py', 'line': 3, 'severity': 'high', 'message': 'Division by zero on an empty list',
     'category': 'bug', 'source': 'llm', 'suggestion': 'Return 0 when products is empty'},
]


class RecordingLLM(FakeOllamaLLM):
    """Keeps every prompt it was sent"""
    prompts: List[str] = []

    def _call(self, prompt: str, stop=None, run_manager=None, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        return self.canned_response


def _record(attr):
    import main
    llm = RecordingLLM(prompts=[])
    setattr(main.llm_manager, attr, llm)
    return llm


def _review(client, fake_review_client, code=PYTHON):
    fake_review_client.review.return_value = {'success': True, 'findings': FINDINGS, 'warnings': []}
    return client.post(
        '/review', data={'file': (io.BytesIO(code.encode()), 'shop.py')}, content_type='multipart/form-data'
    ).get_json()


def _ask(client, review, question):
    return client.post('/chat', json={'question': question, 'session_id': review['session_id']}).get_json()


# ---------- numbering ----------

def test_every_line_gets_its_number():
    from src.modules.review_context import number_lines

    assert number_lines('a\n  b\n') == '1: a\n2:   b'
    assert number_lines('x\ny', start=9).split('\n') == [' 9: x', '10: y']


def test_findings_are_listed_most_serious_first_with_their_fix():
    from src.modules.review_context import findings_text

    rows = findings_text([{**f, 'finding_source': f.get('source', '')} for f in FINDINGS]).split('\n')

    assert rows[0] == ('- line 3 (high, bug, llm): Division by zero on an empty list '
                       'Suggested fix: Return 0 when products is empty')
    assert rows[1] == '- line 5 (low, maintainability): Magic number 10'


# ---------- what Ask Lens reads ----------

def test_ask_lens_reads_the_whole_numbered_file_and_every_finding(client, fake_review_client):
    llm = _record('review_llm')
    review = _review(client, fake_review_client)
    import main
    main.vector_store.vectorstore.add_documents([
        Document(page_content='Unrelated notes', metadata={'source': 'notes.pdf', 'type': 'file_upload'})
    ])

    result = _ask(client, review, 'What does page do?')

    assert result['success'] is True
    prompt = llm.prompts[-1]
    assert 'File: shop.py (language: python). The complete file' in prompt
    assert '3:     return total / len(products)' in prompt
    assert '6:     return items[n * 10:(n + 1) * 10]' in prompt
    assert '- line 3 (high, bug, llm): Division by zero on an empty list' in prompt
    assert '- line 5 (low, maintainability): Magic number 10' in prompt
    assert 'Unrelated notes' not in prompt
    assert prompt.rstrip().endswith('Current Question: What does page do?\n\nAnswer:')


def test_a_follow_up_is_asked_as_it_was_written(client, fake_review_client):
    llm = _record('review_llm')
    review = _review(client, fake_review_client)

    _ask(client, review, 'How do I fix line 3?')
    _ask(client, review, 'Show only the changes')

    assert len(llm.prompts) == 2  # one model call per question: no rewrite first
    assert 'Current Question: Show only the changes' in llm.prompts[1]
    assert 'Developer: How do I fix line 3?' in llm.prompts[1]


def test_a_file_too_long_to_send_whole_gives_numbered_passages(client, fake_review_client):
    from src.modules.review_context import ReviewContextRetriever
    review = _review(client, fake_review_client)
    import main

    retriever = ReviewContextRetriever(vector_store=main.vector_store, review_id=review['review_id'], max_code_chars=10)
    docs = retriever.invoke('average price')

    assert 'too long to show whole' in docs[0].page_content
    assert '3:     return total / len(products)' in '\n'.join(d.page_content for d in docs)
    assert docs[-1].metadata['type'] == 'review_findings'


def test_ask_lens_uses_the_review_model_and_a_larger_context():
    from src import config
    import src.modules.llm_manager as llm_manager

    manager = llm_manager.LLMManager()

    assert manager.review_llm.model == config.REVIEW_LLM_MODEL
    assert manager.review_llm.num_ctx == config.REVIEW_NUM_CTX
    assert manager.review_llm.temperature == config.REVIEW_LLM_TEMPERATURE
    assert manager.review_llm.seed == config.REVIEW_LLM_SEED
    assert manager.llm.model == config.LLM_MODEL


def test_ask_lens_answers_the_same_way_each_time_by_default(monkeypatch):
    monkeypatch.delenv('REVIEW_LLM_TEMPERATURE', raising=False)
    monkeypatch.delenv('REVIEW_LLM_SEED', raising=False)
    monkeypatch.setattr('dotenv.load_dotenv', lambda *a, **kw: None)
    import importlib
    from src import config
    config = importlib.reload(config)

    assert config.REVIEW_LLM_TEMPERATURE == 0
    assert config.REVIEW_LLM_SEED == 42


# ---------- document chats ----------

def test_a_document_chat_answers_the_follow_up_as_it_was_written(client):
    llm = _record('llm')
    import main
    main.chat_manager.sessions.clear()
    main.vector_store.vectorstore.add_documents([
        Document(page_content='Gradient descent lowers the loss.', metadata={'source': 'notes.pdf', 'type': 'file_upload'})
    ])

    client.post('/chat', json={'question': 'What is gradient descent?', 'session_id': 'd1'})
    client.post('/chat', json={'question': 'Only the key number', 'session_id': 'd1'})

    answer_prompt = llm.prompts[-1]
    assert 'Current Question: Only the key number' in answer_prompt


# ---------- why cards (from the review service) ----------

WHY = {
    'id': 'sql-injection',
    'title': 'SQL built from input',
    'reason': 'One quote in a name can read, change or delete other rows.',
    'fix': 'Pass values as parameters.',
    'source': 'OWASP SQL Injection Prevention',
    'url': 'https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html',
}


def _review_with_why(client, fake_review_client):
    findings = [
        {'file': 'shop.py', 'line': 3, 'severity': 'high', 'message': 'SQL built from a string', 'source': 'ruff', 'why': WHY},
        {'file': 'shop.py', 'line': 5, 'severity': 'low', 'message': 'Magic number 10'},
    ]
    fake_review_client.review.return_value = {'success': True, 'findings': findings, 'warnings': []}
    return client.post(
        '/review', data={'file': (io.BytesIO(PYTHON.encode()), 'shop.py')}, content_type='multipart/form-data'
    ).get_json()


def test_a_stored_review_keeps_each_findings_why_card(client, fake_review_client):
    review = _review_with_why(client, fake_review_client)

    reloaded = client.get(f"/review/{review['review_id']}").get_json()

    by_line = {f['line']: f for f in reloaded['findings']}
    assert by_line[3]['why'] == WHY
    assert 'why' not in by_line[5]
    assert review['findings'][0]['why'] == WHY  # passed straight through on POST too


def test_ask_lens_reads_why_each_finding_matters_and_its_source(client, fake_review_client):
    llm = _record('review_llm')
    review = _review_with_why(client, fake_review_client)

    _ask(client, review, 'Why is line 3 a problem?')

    prompt = llm.prompts[-1]
    assert ('- line 3 (high, ruff): SQL built from a string Why it matters: One quote in a name can read, change or '
            'delete other rows. (Source: OWASP SQL Injection Prevention, '
            'https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html)') in prompt
    assert '- line 5 (low): Magic number 10' in prompt
    assert 'Why it matters' not in prompt.split('- line 5 (low): Magic number 10')[1].split('\n')[0]


def test_a_card_that_cannot_be_read_is_left_out():
    from src.modules.review_context import parse_why

    assert parse_why('') is None
    assert parse_why('{not json') is None
    assert parse_why('{"title": "no reason"}') is None
    assert parse_why('{"reason": "r", "source": "s"}') == {'reason': 'r', 'source': 's'}


def test_the_instructions_name_no_real_source():
    from src.modules.llm_manager import CODE_REVIEW_PROMPT_TEMPLATE

    for name in ('OWASP', 'PEP 8', 'MDN', 'trust inversion'):
        assert name.lower() not in CODE_REVIEW_PROMPT_TEMPLATE.lower()


OWASP_LINK = '- [OWASP SQL Injection Prevention](https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html)'


def test_an_answer_about_a_line_with_a_card_ends_with_its_source(client, fake_review_client):
    llm = _record('review_llm')
    llm.canned_response = 'Build the query with parameters.'
    review = _review_with_why(client, fake_review_client)

    answer = _ask(client, review, 'How do I fix line 3?')['answer']

    assert answer == f'Build the query with parameters.\n\nSource:\n{OWASP_LINK}'


def test_no_source_is_added_for_a_line_without_a_card(client, fake_review_client):
    llm = _record('review_llm')
    llm.canned_response = 'Name the number.'
    review = _review_with_why(client, fake_review_client)

    assert _ask(client, review, 'What about line 5?')['answer'] == 'Name the number.'


def test_without_a_line_in_the_question_the_lines_the_answer_names_are_used(client, fake_review_client):
    llm = _record('review_llm')
    llm.canned_response = 'The worst problem is on line 3: the query is built from a string.'
    review = _review_with_why(client, fake_review_client)

    answer = _ask(client, review, 'What is the worst problem?')['answer']

    assert answer.endswith(f'Source:\n{OWASP_LINK}')


def test_a_source_the_answer_already_links_is_not_repeated():
    from src.modules.review_context import with_card_sources

    docs = [Document(page_content='', metadata={'type': 'review_findings', 'cards': [
        {'line': 3, 'source': 'OWASP', 'url': 'https://owasp.org/x'},
        {'line': 7, 'source': 'PEP 8', 'url': 'https://peps.python.org/pep-0008/'},
    ]})]

    assert with_card_sources('See https://owasp.org/x', 'line 3?', docs) == 'See https://owasp.org/x'
    assert with_card_sources('Fix both.', 'lines 3 and 7', docs) == (
        'Fix both.\n\nSources:\n- [OWASP](https://owasp.org/x)\n- [PEP 8](https://peps.python.org/pep-0008/)'
    )
    assert with_card_sources('Fine.', 'line 9', docs) == 'Fine.'
    assert with_card_sources('Fine.', 'line 3', []) == 'Fine.'


def test_line_numbers_are_read_from_how_people_write_them():
    from src.modules.review_context import lines_named_in

    assert lines_named_in('How do I fix line 20?') == [20]
    assert lines_named_in('Lines 20-24 and line 73') == [20, 24, 73]
    assert lines_named_in('lines 3 and 7') == [3, 7]
    assert lines_named_in('the page method') == []


# ---------- a source link only for an answer about its topic ----------

SQL_CARD = {'line': 27, 'source': 'OWASP SQL Injection Prevention', 'url': 'https://owasp.org/sql',
            'id': 'sql-injection', 'title': 'SQL built from input'}
DEFAULT_CARD = {'line': 23, 'source': 'Python docs: Default argument values', 'url': 'https://docs.python.org/defaults',
                'id': 'mutable-default', 'title': 'Mutable default argument'}


def _cards(*cards):
    return [Document(page_content='', metadata={'type': 'review_findings', 'cards': list(cards)})]


def test_no_link_for_a_line_when_the_answer_is_about_another_findings_topic():
    from src.modules.review_context import with_card_sources
    # The inventory_service.py case: asked about line 27's (false) SQL finding, the model talked about
    # the mutable default on line 23, and the SQL card's link was added anyway
    answer = ('No, the finding on line 27 is not a false alarm. The issue is that the `history` parameter is a '
              'mutable default argument, which can lead to unexpected behavior.')

    assert with_card_sources(answer, 'Is the finding on line 27 a false alarm?', _cards(SQL_CARD, DEFAULT_CARD)) == answer


def test_an_answer_that_is_only_code_keeps_its_link():
    from src.modules.review_context import with_card_sources
    answer = 'Replace line 27 with:\n```python\ncursor.execute("SELECT * FROM t WHERE name = ?", (name,))\n```'

    assert with_card_sources(answer, 'How do I fix line 27?', _cards(SQL_CARD, DEFAULT_CARD)).endswith(
        'Source:\n- [OWASP SQL Injection Prevention](https://owasp.org/sql)')


def test_an_answer_about_both_topics_keeps_the_link():
    from src.modules.review_context import with_card_sources
    answer = 'This SQL query is safe, but the mutable default argument on line 23 is a real problem.'

    assert 'https://owasp.org/sql' in with_card_sources(answer, 'line 27?', _cards(SQL_CARD, DEFAULT_CARD))


FLOAT_CARD = {'line': 77, 'source': 'Python docs: Floating point arithmetic', 'url': 'https://docs.python.org/float',
              'id': 'float-equality', 'title': 'Decimal amounts compared with =='}
UNUSED_CARD = {'line': 3, 'source': 'Ruff: unused-import', 'url': 'https://docs.astral.sh/ruff/unused',
               'id': 'unused-code', 'title': 'Unused import or variable'}
ANY_CARD = {'line': 9, 'source': 'TypeScript handbook: any', 'url': 'https://ts.org/any',
            'id': 'any-type', 'title': 'The any type'}
OFF_BY_ONE_CARD = {'line': 12, 'source': 'CWE-193', 'url': 'https://cwe.mitre.org/193',
                   'id': 'off-by-one', 'title': 'One step past the end'}


def test_words_in_the_answers_code_dont_count_as_another_topic():
    from src.modules.review_context import with_card_sources
    # The orderCart line 77 case: the fix's code block says "import", a word of the unused-code card,
    # so the float-equality link was dropped
    answer = ('Comparing money with == can fail because of rounding. Compare with a tolerance:\n'
              '```python\nimport math\nif math.isclose(total, 10.0):\n```\n'
              'This treats `9.999999` and `10.0` as the same.')

    assert with_card_sources(answer, 'How do I fix line 77?', _cards(FLOAT_CARD, UNUSED_CARD)).endswith(
        'Source:\n- [Python docs: Floating point arithmetic](https://docs.python.org/float)')


def test_one_shared_everyday_word_is_not_another_topic():
    from src.modules.review_context import with_card_sources
    answer = 'The total can be wrong by a cent, so one comparison at the end of the loop can fail.'

    result = with_card_sources(answer, 'Why is line 77 flagged?', _cards(FLOAT_CARD, ANY_CARD, OFF_BY_ONE_CARD))
    assert 'https://docs.python.org/float' in result


def test_two_words_of_another_topic_in_the_prose_still_drop_the_link():
    from src.modules.review_context import with_card_sources
    answer = 'Line 77 is fine. The real problem is the unused import at the top of the file.'

    assert with_card_sources(answer, 'Is line 77 a problem?', _cards(FLOAT_CARD, UNUSED_CARD)) == answer


def test_cards_carry_their_topic_for_this_check():
    import json
    from src.modules.review_context import card_sources

    why = {'id': 'sql-injection', 'title': 'SQL built from input', 'reason': 'r', 'source': 'OWASP', 'url': 'https://o'}
    [card] = card_sources([{'line': 3, 'why_json': json.dumps(why)}])

    assert card == {'line': 3, 'source': 'OWASP', 'url': 'https://o', 'id': 'sql-injection', 'title': 'SQL built from input'}
