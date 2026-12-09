import time
import uuid
from datetime import datetime, timedelta

from langchain_core.documents import Document

from src import config
from src.modules.document_context import DocumentRetriever, _name_forms, sources_named_in
from src.modules.overview_questions import is_overview_question
from src.modules.source_library import now_iso, source_id
from src.modules.review_context import ReviewContextRetriever

# Longest title made from a first question
TITLE_LENGTH = 60

# Most sources an overview answer shows
MAX_OVERVIEWS = 5

# Added to a search answer when an overview was asked for but isn't there
OVERVIEW_NOT_READY = ("_The full overview isn't ready yet, so this answer comes from the passages "
                      "that best match your question. Ask again in a minute._")


def _shorten(text, limit):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def _parse_time(value, default):
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return default


class ChatSession:
    """
    Manages chat sessions: their conversation, metadata (title, type, pinned) and,
    when a store is given, saving them so they survive a restart
    """

    def __init__(self, llm_manager, vector_store, store=None, overviews=None, library=None):
        """
        Initialize Chat Session Manager

        Args:
            llm_manager: LLMManager instance
            vector_store: VectorStoreAndEmbedding instance
            store: SessionStore to save sessions in (optional; in memory only without it)
            overviews: Overviews of sources, for "summarize this" (optional)
            library: SourceLibrary, to find the sources a question names (optional)
        """
        self.llm_manager = llm_manager
        self.vector_store = vector_store
        self.store = store
        self.overviews = overviews
        self.library = library
        self.sessions = {}
        self._progress = {}  # session id -> what a pending question is waiting on

        if store is not None:
            for session_id, record in store.load().items():
                self.sessions[session_id] = self._from_record(session_id, record)
            if self.sessions:
                print(f"📂 Loaded {len(self.sessions)} saved sessions")

    # ---------- sessions ----------

    def create_session(self, session_id=None, k=None):
        """
        Create a new chat session

        Args:
            session_id: Optional session ID, generates one if not provided
            k: Number of documents to retrieve (defaults to config.RETRIEVAL_K)

        Returns:
            str: Session ID
        """
        k = k or config.RETRIEVAL_K
        if session_id is None:
            session_id = str(uuid.uuid4())

        if session_id in self.sessions:
            return session_id

        now = datetime.now()
        self.sessions[session_id] = {
            'chain': None,  # built on first use, see _chain()
            'memory': None,
            'mode': 'docs',
            'review_id': None,
            'filename': None,
            'language': None,
            'title': None,
            'pinned': False,
            'k': k,
            'sources': [],  # the chat's own sources ('source' values); empty means all
            'messages': [],
            'created_at': now,
            'last_activity': now,
        }

        print(f"✅ Created new session: {session_id}")
        return session_id

    def attach_review(self, session_id, review_id, summary, filename=None, language=None):
        """
        Turn a session into a code-review chat: retrieval is scoped to one review's
        chunks, and the conversation opens with the review summary

        Args:
            session_id: Session to attach the review to (created if missing)
            review_id: The review_id to scope retrieval to (set by uploadCodeForReview)
            summary: Opening summary text, e.g. from review_summary.build_headline
            filename: The reviewed file, for the title (optional)
            language: The file's language, e.g. 'python' (optional)

        Returns:
            dict: {'success': True, 'session_id': ..., 'review_id': ...}
        """
        if session_id not in self.sessions:
            self.create_session(session_id)

        session = self.sessions[session_id]
        now = datetime.now()
        session.update({
            'chain': None,
            'memory': None,
            'mode': 'code_review',
            'review_id': review_id,
            'filename': filename or session.get('filename'),
            'language': language or session.get('language'),
            'messages': [{'role': 'assistant', 'content': summary, 'timestamp': now, 'sources': []}],
            'last_activity': now,
        })
        if not session['title'] and session['filename']:
            session['title'] = f"Review: {session['filename']}"

        self._save()
        print(f"🔗 Attached review {review_id} to session: {session_id}")

        return {
            'success': True,
            'session_id': session_id,
            'review_id': review_id
        }

    def query(self, question, session_id, k=None):
        """
        Query with conversation history

        Args:
            question: User's question
            session_id: Session identifier
            k: Number of documents to retrieve (defaults to config.RETRIEVAL_K)

        Returns:
            dict: Response with answer, sources, and metadata
        """
        k = k or config.RETRIEVAL_K
        try:
            # Create session if it doesn't exist
            if session_id not in self.sessions:
                self.create_session(session_id, k)

            session = self.sessions[session_id]
            chain = self._chain(session)

            # If a different k comes in, update the retriever in place —
            # this keeps the existing chain/memory, so history isn't lost
            if k != session['k']:
                chain.retriever = self._retriever(session, k)
                session['k'] = k

            overview = self._overview_answer(session_id, session, question)
            if isinstance(overview, tuple):
                answer, documents = overview
                if session['memory'] is not None:
                    session['memory'].save_context({'question': question}, {'answer': answer})
            else:
                # Run the chain
                result = chain({"question": question})
                answer = result['answer'].strip()

                documents = result.get('source_documents', [])
                if session['mode'] == 'docs':
                    documents = sources_named_in(answer, documents)
                if overview == OVERVIEW_NOT_READY:
                    answer = f'{answer}\n\n{OVERVIEW_NOT_READY}'

            # Format sources using LLM manager
            sources = self.llm_manager.format_sources(documents)

            now = datetime.now()
            session['messages'].append({'role': 'user', 'content': question, 'timestamp': now})
            session['messages'].append({'role': 'assistant', 'content': answer, 'timestamp': now, 'sources': sources})
            session['last_activity'] = now
            if not session['title']:
                session['title'] = _shorten(question, TITLE_LENGTH)
            self._save()

            response = {
                'success': True,
                'answer': answer,
                'sources': sources,
                'num_sources': len(documents),
                'session_id': session_id,
                'message_count': self._question_count(session)
            }

            if session['review_id']:
                response['review_id'] = session['review_id']

            return response

        except Exception as e:
            print(f"Error during query: {e}")
            return {
                'success': False,
                'error': str(e),
                'answer': 'An error occurred while processing your query.',
                'session_id': session_id
            }

    # ---------- overviews ----------

    def progress(self, session_id):
        """What a pending question is waiting on: {'stage': 'summarizing', 'source', 'since'} or nothing"""
        return dict(self._progress.get(session_id) or {'stage': None, 'source': None, 'since': None})

    def _overview_answer(self, session_id, session, question):
        """
        For "summarize this" in a document chat: (answer, documents) from the stored
        overviews of the sources asked about; OVERVIEW_NOT_READY when one isn't there
        in time; None for any other question
        """
        if self.overviews is None or not self.overviews.enabled or self.library is None or session['mode'] != 'docs':
            return None
        if not is_overview_question(question):
            return None
        chosen = self._overview_sources(session, question)
        if not chosen:
            return None

        shown = chosen[:MAX_OVERVIEWS]
        deadline = time.monotonic() + config.OVERVIEW_WAIT_SECONDS
        texts = []
        try:
            for item in shown:
                if self.overviews.status(item['id']) is None:
                    self.overviews.queue(item['source'], front=True)
                entry = self.overviews.get(item['id'])
                if entry and entry['status'] == 'building':
                    self._progress[session_id] = {'stage': 'summarizing', 'source': item['name'], 'since': now_iso()}
                    entry = self.overviews.wait(item['id'], max(0.0, deadline - time.monotonic()))
                if not entry or entry['status'] != 'ready':
                    return OVERVIEW_NOT_READY
                texts.append(entry['text'])
        finally:
            self._progress.pop(session_id, None)

        if len(shown) == 1:
            answer = texts[0]
        else:
            answer = '\n\n'.join(f"### {item['name']}\n\n{text}" for item, text in zip(shown, texts))
        left_out = len(chosen) - len(shown)
        if left_out:
            answer += f"\n\n_{left_out} more source{'s' if left_out > 1 else ''} {'aren' if left_out > 1 else 'isn'}'t shown._"
        documents = [Document(page_content=text, metadata=self._source_metadata(item)) for item, text in zip(shown, texts)]
        return answer, documents

    def _overview_sources(self, session, question):
        """The sources a question names; otherwise the chat's own sources, in the order they were added"""
        usable = [s for s in self.library.list()['sources'] if s.get('source') and s['status'] == 'ready']
        asked = question.lower()
        named = [s for s in usable if any(form in asked for form in _name_forms(s['name']))]
        if named:
            return named
        by_source = {s['source']: s for s in usable}
        return [by_source[src] for src in session['sources'] if src in by_source]

    def _source_metadata(self, item):
        """A source's chunk metadata (name, type, title), so its chip shows as it does under other answers"""
        stored = self.vector_store.vectorstore.get(where={'source': item['source']}, include=['metadatas'])
        metadatas = stored.get('metadatas') or []
        return dict(metadatas[0]) if metadatas else {'source': item['source'], 'type': item['type']}

    def set_sources(self, session_id, sources):
        """
        Sets the sources a chat answers from (their 'source' values: file names or
        URLs). An empty list means every source. Creates the chat if it is new, so
        sources can be chosen before the first question.

        Returns:
            dict: The session as list_sessions shows it, or None for a review's chat
        """
        if session_id not in self.sessions:
            self.create_session(session_id)
        session = self.sessions[session_id]
        if session['mode'] == 'code_review':
            return None

        session['sources'] = list(dict.fromkeys(sources))  # in order, without repeats
        if session['chain'] is not None:
            # Keeps the chain and its memory, so the conversation carries on
            session['chain'].retriever = self._retriever(session, session['k'])
        self._save()
        return self._summary(session_id, session)

    def add_source(self, session_id, source):
        """
        Adds one source to a chat's own sources (a file or link added from the chat).
        A chat on every source (no list of its own) keeps the sources its answers have
        cited so far, so adding a file mid-chat doesn't narrow it to that file alone.
        """
        session = self.sessions.get(session_id)
        current = session['sources'] if session else []
        if session and not current:
            current = self._cited_sources(session)
        return self.set_sources(session_id, current + [source])

    def _cited_sources(self, session):
        """The sources a chat's answers have cited, in the order first cited, if still in Sources"""
        in_library = {s['source'] for s in self.library.list()['sources'] if s.get('source') and s['status'] == 'ready'}
        cited = []
        for message in session['messages']:
            for s in message.get('sources', []):
                src = (s.get('metadata') or {}).get('source')
                if src in in_library and src not in cited:
                    cited.append(src)
        return cited

    def update_session(self, session_id, pinned=None, title=None):
        """
        Pin, unpin or rename a session

        Returns:
            dict: The session as list_sessions shows it, or None if there is no such session
        """
        session = self.sessions.get(session_id)
        if session is None:
            return None
        if pinned is not None:
            session['pinned'] = bool(pinned)
        if title is not None:
            session['title'] = _shorten(title, 120) or session['title']
        self._save()
        return self._summary(session_id, session)

    def get_session_info(self, session_id):
        """
        Get information about a session

        Args:
            session_id: Session identifier

        Returns:
            dict: Session information
        """
        if session_id not in self.sessions:
            return {
                'exists': False,
                'message': 'Session not found'
            }

        return {'exists': True, **self._summary(session_id, self.sessions[session_id])}

    def get_history(self, session_id):
        """
        Get conversation history for a session

        Args:
            session_id: Session identifier

        Returns:
            dict: Conversation history: question and answer pairs, each answer with
                  its sources. A standalone answer (the review summary) has no question.
        """
        if session_id not in self.sessions:
            return {
                'history': [],
                'length': 0,
                'source_ids': [],
                'message': 'Session not found'
            }

        session = self.sessions[session_id]
        messages = session['messages']

        history = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            if msg['role'] == 'user' and i + 1 < len(messages) and messages[i + 1]['role'] == 'assistant':
                answer = messages[i + 1]
                history.append({
                    'question': msg['content'],
                    'answer': answer['content'],
                    'sources': answer.get('sources', []),
                    'timestamp': answer['timestamp'].isoformat()
                })
                i += 2
            else:
                history.append({
                    'question': None,
                    'answer': msg['content'],
                    'sources': msg.get('sources', []),
                    'timestamp': msg['timestamp'].isoformat()
                })
                i += 1

        return {
            'history': history,
            'length': len(history),
            'session_id': session_id,
            'message_count': self._question_count(session),
            'title': session['title'],
            'type': session['mode'],
            'review_id': session['review_id'],
            'source_ids': [source_id(s) for s in session['sources']],
        }

    def clear_history(self, session_id):
        """
        Delete a session. For a review's session, the stored review goes too.

        Args:
            session_id: Session identifier

        Returns:
            dict: Result of clearing operation
        """
        if session_id in self.sessions:
            self._delete(session_id)
            self._save()

            print(f"🗑️  Cleared session: {session_id}")
            return {
                'success': True,
                'message': 'Conversation history cleared',
                'session_id': session_id
            }

        return {
            'success': False,
            'message': 'Session not found',
            'session_id': session_id
        }

    def clear_all_sessions(self):
        """
        Clear all sessions

        Returns:
            dict: Result of clearing operation
        """
        count = len(self.sessions)
        self.sessions = {}
        self._save()
        print(f"🗑️  Cleared {count} sessions")
        return {
            'success': True,
            'message': f'Cleared {count} sessions',
            'count': count
        }

    def list_sessions(self):
        """
        List the sessions that have a conversation, most recently used first

        Returns:
            dict: {'sessions': [...], 'total_sessions': n}
        """
        listed = [
            self._summary(session_id, session)
            for session_id, session in self.sessions.items()
            if session['messages']
        ]
        listed.sort(key=lambda s: s['last_activity'], reverse=True)

        return {
            'sessions': listed,
            'total_sessions': len(listed)
        }

    def cleanup_inactive_sessions(self, inactive_hours=24, keep_pinned=True):
        """
        Remove sessions inactive for specified hours

        Args:
            inactive_hours: Hours of inactivity before cleanup
            keep_pinned: Leave pinned sessions alone (default)

        Returns:
            dict: Cleanup results
        """
        cutoff = datetime.now() - timedelta(hours=inactive_hours)

        inactive_sessions = [
            sid for sid, session in self.sessions.items()
            if session['last_activity'] < cutoff and not (keep_pinned and session['pinned'])
        ]

        for session_id in inactive_sessions:
            self._delete(session_id)
        if inactive_sessions:
            self._save()

        print(f"🧹 Cleaned up {len(inactive_sessions)} inactive sessions")

        return {
            'success': True,
            'cleaned': len(inactive_sessions),
            'remaining': len(self.sessions),
            'message': f'Cleaned up {len(inactive_sessions)} inactive sessions'
        }

    # ---------- helpers ----------

    def _retriever(self, session, k):
        if session['review_id']:
            # Ask Lens reads the whole review: the numbered file and every finding
            return ReviewContextRetriever(vector_store=self.vector_store, review_id=session['review_id'], k=k)
        # A document chat searches the added sources only (or its own), each passage named
        return DocumentRetriever(vector_store=self.vector_store, k=k, sources=session['sources'], library=self.library)

    def _chain(self, session):
        """The session's chain, built from its saved messages the first time it is needed"""
        if session['chain'] is None:
            mode = 'code_review' if session['mode'] == 'code_review' else 'docs'
            chain, memory = self.llm_manager.create_conversational_chain(self._retriever(session, session['k']), mode=mode)
            for msg in session['messages']:
                if msg['role'] == 'user':
                    memory.chat_memory.add_user_message(msg['content'])
                else:
                    memory.chat_memory.add_ai_message(msg['content'])
            session['chain'] = chain
            session['memory'] = memory
        return session['chain']

    def _delete(self, session_id):
        session = self.sessions.pop(session_id)
        if session.get('review_id'):
            self.vector_store.delete_by({'review_id': session['review_id']})

    @staticmethod
    def _question_count(session):
        return sum(1 for m in session['messages'] if m['role'] == 'user')

    def _summary(self, session_id, session):
        """What History shows for one session"""
        messages = session['messages']
        is_review = session['mode'] == 'code_review'
        questions = [m['content'] for m in messages if m['role'] == 'user']

        if is_review and messages:
            # The opening summary's first paragraph: "5 issues found: 2 high, 3 low. Most serious: …"
            preview = ' '.join(messages[0]['content'].split('\n\n')[0].split())
        else:
            preview = questions[-1] if questions else ''

        cited = {
            (s.get('metadata') or {}).get('source')
            for m in messages for s in m.get('sources', [])
        }
        cited.discard(None)

        return {
            'session_id': session_id,
            'type': session['mode'],
            'title': session['title'] or ('Code review' if is_review else 'New chat'),
            'preview': _shorten(preview, 200),
            'pinned': session['pinned'],
            'created_at': session['created_at'].isoformat(),
            'last_activity': session['last_activity'].isoformat(),
            'message_count': len(questions),
            'messages': len(messages),
            # The chat's own sources when it has them, else the ones its answers cited
            'source_count': 0 if is_review else len(session['sources']) or len(cited),
            'source_ids': [source_id(s) for s in session['sources']],
            'review_id': session['review_id'],
            'filename': session['filename'],
            'language': session['language'],
        }

    def _save(self):
        if self.store is None:
            return
        records = {
            session_id: self._to_record(session)
            for session_id, session in self.sessions.items()
            # An empty session has nothing worth keeping, unless sources were chosen for it
            if session['messages'] or session['sources']
        }
        try:
            self.store.save(records)
        except OSError as e:
            print(f"⚠️  Could not save sessions: {e}")

    @staticmethod
    def _to_record(session):
        return {
            'mode': session['mode'],
            'review_id': session['review_id'],
            'filename': session['filename'],
            'language': session['language'],
            'title': session['title'],
            'pinned': session['pinned'],
            'k': session['k'],
            'sources': session['sources'],
            'created_at': session['created_at'].isoformat(),
            'last_activity': session['last_activity'].isoformat(),
            'messages': [
                {**m, 'timestamp': m['timestamp'].isoformat()} for m in session['messages']
            ],
        }

    @staticmethod
    def _from_record(session_id, record):
        now = datetime.now()
        created = _parse_time(record.get('created_at'), now)
        messages = []
        for m in record.get('messages') or []:
            if m.get('role') not in ('user', 'assistant') or not isinstance(m.get('content'), str):
                continue
            messages.append({**m, 'timestamp': _parse_time(m.get('timestamp'), created)})
        return {
            'chain': None,
            'memory': None,
            'mode': record.get('mode') if record.get('mode') in ('docs', 'code_review') else 'docs',
            'review_id': record.get('review_id'),
            'filename': record.get('filename'),
            'language': record.get('language'),
            'title': record.get('title'),
            'pinned': bool(record.get('pinned')),
            'k': record.get('k') or config.RETRIEVAL_K,
            'sources': [s for s in record.get('sources') or [] if isinstance(s, str)],
            'messages': messages,
            'created_at': created,
            'last_activity': _parse_time(record.get('last_activity'), created),
        }