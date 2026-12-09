import ast
import datetime
import pathlib
import re
import sqlite3
import time
import uuid
from urllib.parse import urlparse

import chromadb
import privion_config_concierge as config_manager
import rag_support as rag_support_module
import requests
import trafilatura
import utils as privion_utils_module
from bs4 import BeautifulSoup
from falkordb import FalkorDB
from protego import Protego
from sentence_transformers import SentenceTransformer, util
from whoosh import scoring
from whoosh.qparser import OrGroup, QueryParser
from whoosh.query import Or, Term


class Document:
    def __init__(self, page_content: str, metadata: dict) -> None:
        self.page_content = page_content
        self.metadata = metadata

    def __repr__(self) -> str:
        return (
            f"Document(page_content='{self.page_content}', "
            f'metadata={self.metadata})'
        )


def init_and_connect_to_rag_context_db() -> tuple[
    sqlite3.Connection, sqlite3.Cursor
]:
    try:
        config = config_manager.read_config(['rag_context_db'])
    except Exception as e:
        raise RuntimeError(f'Error reading rag_context_db config: {e}') from e

    try:
        conn = sqlite3.connect(config['rag_context_db'])
        cursor = conn.cursor()
    except Exception as e:
        raise RuntimeError(
            f'Error connecting to rag context database: {e}'
        ) from e

    try:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS rag_context (
                id INTEGER PRIMARY KEY,
                stream_session_id TEXT NOT NULL,
                rag_context TEXT NOT NULL
            )
        """)
        conn.commit()
    except Exception as e:
        raise RuntimeError(f'Error creating rag context table: {e}') from e

    try:
        privion_utils_module.add_column_if_not_exists(
            cursor, 'rag_context', 'stream_session_id', 'TEXT'
        )
        privion_utils_module.add_column_if_not_exists(
            cursor, 'rag_context', 'rag_context', 'TEXT'
        )

    except Exception as e:
        raise RuntimeError(
            f'Error adding rag context table columns: {e}'
        ) from e

    return conn, cursor


def persist_rag_context(stream_session_id: str, docs: list[Document]) -> bool:
    print(
        'Persisting rag context for sessionID '
        f'{stream_session_id} to facilitate calls to get_references()'
    )

    try:
        conn, cursor = init_and_connect_to_rag_context_db()
    except Exception as e:
        raise RuntimeError(
            f'Error initializing rag context database: {e}'
        ) from e

    try:
        cursor.execute(
            'INSERT INTO rag_context (stream_session_id, rag_context) '
            'VALUES (?, ?)',
            (stream_session_id, str(docs)),
        )

        conn.commit()
    except Exception as e:
        raise RuntimeError(
            'Error persisting rag context for stream session '
            f'{stream_session_id}: {e}'
        ) from e
    finally:
        cursor.close()
        conn.close()

    print(
        f'Successfully persisted rag context for sessionID: {stream_session_id}'
    )
    return True


def fetch_rag_context(
    stream_session_id: str, persist_in_db: bool = True
) -> tuple[str | None, bool]:
    print(f'Fetching rag context for sessionID: {stream_session_id}')

    try:
        conn, cursor = init_and_connect_to_rag_context_db()
    except Exception as e:
        raise RuntimeError(
            f'Error initializing rag context database: {e}'
        ) from e

    try:
        cursor.execute(
            'SELECT rag_context FROM rag_context WHERE stream_session_id = ?',
            (stream_session_id,),
        )

        result = cursor.fetchone()
        rag_context = result[0] if result else None

        if rag_context and not persist_in_db:
            print(
                'Deleting rag context for sessionID '
                f'{stream_session_id} from database as persist_in_db is False'
            )
            cursor.execute(
                'DELETE FROM rag_context WHERE stream_session_id = ?',
                (stream_session_id,),
            )

            conn.commit()

    except Exception as e:
        raise RuntimeError(
            f'Error fetching rag context for session {stream_session_id}: {e}'
        ) from e
    finally:
        cursor.close()
        conn.close()

    print(
        f'Successfully fetched rag context for sessionID: {stream_session_id}'
    )
    return rag_context, rag_context is not None


def delete_rag_context(stream_session_id: str) -> bool:
    print(f'Deleting rag context for sessionID: {stream_session_id}')

    try:
        conn, cursor = init_and_connect_to_rag_context_db()
    except Exception as e:
        raise RuntimeError(
            f'Error initializing rag context database: {e}'
        ) from e

    try:
        cursor.execute(
            'DELETE FROM rag_context WHERE stream_session_id = ?',
            (stream_session_id,),
        )

        conn.commit()
    except Exception as e:
        raise RuntimeError(
            f'Error deleting rag context for session {stream_session_id}: {e}'
        ) from e
    finally:
        cursor.close()
        conn.close()

    print(
        f'Successfully deleted rag context for sessionID: {stream_session_id}'
    )
    return True


def extract_content_source_and_page_data_from_summary_text(
    summary_text: str,
) -> tuple[str, str, list[int]]:
    """
    Extract content data, source document name and page numbers
    from a text string ending with the pattern:
    `{Source Document Name: xxx}\n{Page Number(s): [y,z]}\n\n`

    This pattern is established in the
    `process_nodes_and_relationships()` method of `hf_waitress.py`.

    Returns (content_data, source_document_name, page_numbers_list).
    """
    try:
        source_pattern = r'{Source Document Name: (.*?)}'
        """
        () creates a capturing group; .*? matches any char except newline
        zero or more times, non-greedily.
        """

        source_match = re.search(source_pattern, summary_text)
        source_doc_name = source_match.group(1) if source_match else ''
        """
        group(1) returns the first (and only) capturing group; group(0)
        would return the entire match.
        """

        page_pattern = r'{Page Number\(s\): \[(.*?)\]}'
        page_match = re.search(page_pattern, summary_text)
        if page_match:
            """Convert a string list representation to a list of ints."""
            pages_str = page_match.group(1)
            if pages_str:
                pages = [int(p.strip()) for p in pages_str.split(',')]
            else:
                pages = [1]

        else:
            pages = [1]

        if source_match:
            content_data = summary_text[: source_match.start()].strip()
        else:
            content_data = summary_text.strip()

        return content_data, source_doc_name, pages
    except Exception as e:
        print(f'Error extracting summary metadata, returning raw text: {e}')
        return summary_text, '', [1]


def get_summary_report(
    summarized_chunk_entities: dict,
    graph_rag_context_length_limit_chars: int,
    user_query: str,
) -> tuple[str, list[Document]]:
    """
    Build a summary report from a chunk-entities dict holding node and
    relationship summaries. `user_query` reranks the summaries when
    `graph_rag_context_length_limit_chars` is exceeded.

    Returns a summary report string and a list of Document objects. Each
    entry is assembled as:

    1. A summary-preface string from the node/relationship details.
    2. Source-doc-name and page number(s) extracted from the summary text.
    3. A source-link built from those values.
    4. The entry formatted as:
        {Summary Preface String} -
        source_link:{source_link}:
        {Summary Text}
        source_link:{source_link}
        \n\n
    5. The entry is added to the summary-report set and summary-doc list,
    with a simplified entry fallback on failure.

    The set de-duplicates summaries in the report. The Document list backs
    reranking when the length limit is exceeded.
    """
    print('\n\nGetting summary report\n\n')

    summary_report = set()
    summary_doc_objects = []

    try:
        for _, chunk_data in summarized_chunk_entities.items():
            source_doc_name = chunk_data['source_doc_name']

            if source_doc_name == 'user_query':
                print('\nSkipping user query chunk\n')
                continue

            try:
                for node in chunk_data['entities_and_relationships']['nodes']:
                    if not node.get('summary'):
                        continue  # Skip nodes with no summaries

                    # A node may have multiple summaries; iterate the list.
                    for summary in node.get('summary', []):
                        try:
                            if not summary:
                                continue

                            summary_preface_string = (
                                f"Summary for entity '{node['name']}' of "
                                f"type '{node['type']}'"
                            )

                            try:
                                _, source_doc_name, pages = (
                                    extract_content_source_and_page_data_from_summary_text(
                                        summary
                                    )
                                )
                                source_link = (
                                    'http://llm-citations-database.net/source?'
                                    f'doc_name={source_doc_name}'
                                    f'&page_number={[pages[0]]}'
                                )
                                page_content_entry = (
                                    f'{summary_preface_string} -\n'
                                    f'source_link:{source_link}:\n'
                                    f'{summary}\n'
                                    f'source_link:{source_link}\n\n'
                                )

                                summary_doc_objects.append(
                                    Document(
                                        page_content=page_content_entry,
                                        metadata={
                                            'page_number': pages,
                                            'source': source_doc_name,
                                        },
                                    )
                                )

                            except Exception as e:
                                print(
                                    'Error converting GraphRAG context to '
                                    f'Document object, skipping: {e}'
                                )
                                # The summary from
                                # process_nodes_and_relationships() in
                                # hf_waitress.py includes metadata and
                                # newline spacing.
                                page_content_entry = (
                                    f'{summary_preface_string} - {summary}'
                                )

                            summary_report.add(page_content_entry)

                        except Exception as e:
                            print(
                                f'Error processing node summary, skipping: {e}'
                            )
                            continue

            except Exception as e:
                print(
                    'Error processing nodes in chunk data, likely a corrupt '
                    f'dict; skipping node summaries: {e}'
                )

            try:
                for relationship in chunk_data['entities_and_relationships'][
                    'relationships'
                ]:
                    if not relationship.get('summary'):
                        continue  # Skip relationships with no summaries

                    for summary in relationship.get('summary', []):
                        try:
                            if not summary:
                                continue

                            summary_preface_string = (
                                'Summary for relationship '
                                f"'{relationship['relationship']}' between "
                                f"entities '{relationship['source']}' and "
                                f"'{relationship['target']}'"
                            )

                            try:
                                _, source_doc_name, pages = (
                                    extract_content_source_and_page_data_from_summary_text(
                                        summary
                                    )
                                )
                                source_link = (
                                    'http://llm-citations-database.net/source?'
                                    f'doc_name={source_doc_name}'
                                    f'&page_number={[pages[0]]}'
                                )
                                page_content_entry = (
                                    f'{summary_preface_string} -\n'
                                    f'source_link:{source_link}:\n'
                                    f'{summary}\n'
                                    f'source_link:{source_link}\n\n'
                                )

                                summary_doc_objects.append(
                                    Document(
                                        page_content=page_content_entry,
                                        metadata={
                                            'page_number': pages,
                                            'source': source_doc_name,
                                        },
                                    )
                                )

                            except Exception as e:
                                print(
                                    'Error converting GraphRAG context to '
                                    f'Document object, skipping: {e}'
                                )
                                page_content_entry = (
                                    f'{summary_preface_string} - {summary}'
                                )

                            summary_report.add(page_content_entry)

                        except Exception as e:
                            print(
                                f'Error processing relationship summary, '
                                f'skipping: {e}'
                            )
                            continue

            except Exception as e:
                print(
                    'Error processing relationships in chunk data, likely a '
                    f'corrupt dict; skipping: {e}'
                )

    except Exception as e:
        print(f'Error processing summary report, skipping remaining items: {e}')

    textual_summary_report = ''.join(summary_report)

    if len(textual_summary_report) > graph_rag_context_length_limit_chars:
        trimmed_summary_report = ''
        try:
            reranked_summaries_list = rerank_results_ml(
                user_query,
                summary_doc_objects,
                top_n=len(summary_doc_objects),
                ascending_relevance_sort=False,
            )

            for doc in reranked_summaries_list:
                if (
                    len(trimmed_summary_report) + len(doc.page_content)
                    > graph_rag_context_length_limit_chars
                ):
                    break
                trimmed_summary_report += doc.page_content

            return trimmed_summary_report, reranked_summaries_list

        except Exception as e:
            print(
                'Error reranking and trimming GraphRAG summaries, '
                f'returning original report: {e}'
            )

    return textual_summary_report, summary_doc_objects


def get_summary_and_source_documents_for_node(
    graph: FalkorDB, name: str, node_type: str
) -> tuple[list, list]:
    try:
        node_name = rag_support_module.sanitize_names(name)

        query = f"""
            MATCH (n:{node_name} {{name: '%s', type: '%s'}})
            RETURN n.summary AS summary, n.source_documents AS source_documents
        """ % (name.replace("'", ''), node_type.replace("'", ''))

        result = graph.query(query)

        if hasattr(result, 'result_set') and result.result_set:
            summary_list = (
                list(result.result_set[0][0]) if result.result_set[0][0] else []
            )
            source_documents_list = (
                list(result.result_set[0][1]) if result.result_set[0][1] else []
            )
            return summary_list, source_documents_list
        else:
            return [], []

    except Exception as e:
        print(
            f'Error checking summary for node {name} of type {node_type}: {e}'
        )
        return [], []


def get_summaries_for_all_nodes(
    nodes: list, graph: FalkorDB, get_source_documents: bool = False
) -> list[dict]:
    nodes_with_existing_summaries = []
    processed_nodes = {}

    for node in nodes:
        try:
            if not isinstance(node, dict):
                print(
                    'Skipping node summary retrieval; expected dict, got '
                    f'{type(node).__name__}'
                )
                continue

            name = str(node.get('name', ''))
            node_type = str(node.get('type', ''))

            if name == '' or node_type == '':
                print(
                    'Skipping node summary retrieval; missing required '
                    f'fields: name={name}, type={node_type}'
                )
                continue

            node_key = (name, node_type)
            if node_key in processed_nodes:
                continue

            try:
                existing_summary, existing_source_documents = (
                    get_summary_and_source_documents_for_node(
                        graph, name, node_type
                    )
                )
            except Exception as e:
                existing_summary = []
                existing_source_documents = []
                print(
                    f'Error checking summary for node {name} of type '
                    f'{node_type}, skipping: {e}'
                )

            # Update the node in the chunk_entities dict:
            if get_source_documents:
                nodes_with_existing_summaries.append(
                    {
                        'name': name,
                        'type': node_type,
                        'summary': existing_summary,
                        'source_documents': existing_source_documents,
                    }
                )
            else:
                nodes_with_existing_summaries.append(
                    {
                        'name': name,
                        'type': node_type,
                        'summary': existing_summary,
                    }
                )

            processed_nodes[node_key] = True

        except Exception as e:
            print(
                f'Error getting summary for node {name} of type '
                f'{node_type}, skipping: {e}'
            )

    return nodes_with_existing_summaries


def get_summary_and_source_documents_for_relationship(
    graph: FalkorDB,
    source: str,
    target: str,
    relationship_type: str,
) -> tuple[list, list]:
    source_label = rag_support_module.sanitize_names(source)
    target_label = rag_support_module.sanitize_names(target)

    try:
        query = f"""
            MATCH (s:{source_label} {{name: '{source}'}})-[r:{relationship_type}]->(t:{target_label} {{name: '{target}'}})
            RETURN r.summary AS summary, r.source_documents AS source_documents
        """

        result = graph.query(query)

        if hasattr(result, 'result_set') and result.result_set:
            summary_list = (
                list(result.result_set[0][0]) if result.result_set[0][0] else []
            )
            source_documents_list = (
                list(result.result_set[0][1]) if result.result_set[0][1] else []
            )
            return summary_list, source_documents_list
        else:
            return [], []

    except Exception as e:
        print(
            f'Error checking summary for relationship {source} -> {target} '
            f'({relationship_type}): {e}'
        )
        return [], []


def get_summaries_for_all_relationships(
    relationships: list, graph: FalkorDB, get_source_documents: bool = False
) -> list[dict]:
    relationships_with_existing_summaries = []
    processed_relationships = {}

    for relationship in relationships:
        try:
            if not isinstance(relationship, dict):
                print(
                    'Skipping relationship summary retrieval; expected '
                    f'dict, got {type(relationship).__name__}'
                )
                continue

            source = str(relationship.get('source', ''))
            target = str(relationship.get('target', ''))
            # Added as sanitize_names().upper() hence formatting here too!
            relationship_type = rag_support_module.sanitize_names(
                str(relationship.get('relationship', '')).upper()
            )

            if source == '' or target == '' or relationship_type == '':
                print(
                    'Skipping relationship summary retrieval; missing '
                    f'required fields: source={source}, target={target}, '
                    f'relationship={relationship_type}'
                )
                continue

            relationship_key = (source, target, relationship_type)
            if relationship_key in processed_relationships:
                continue

            try:
                existing_summary, existing_source_documents = (
                    get_summary_and_source_documents_for_relationship(
                        graph,
                        source.replace("'", ''),
                        target.replace("'", ''),
                        relationship_type,
                    )
                )
            except Exception as e:
                existing_summary = []
                existing_source_documents = []
                print(
                    f'Error checking summary for relationship '
                    f'{source} -> {target} ({relationship_type}), '
                    f'skipping: {e}'
                )

            if get_source_documents:
                relationships_with_existing_summaries.append(
                    {
                        'source': source,
                        'target': target,
                        'relationship': str(relationship['relationship']),
                        'summary': existing_summary,
                        'source_documents': existing_source_documents,
                    }
                )
            else:
                relationships_with_existing_summaries.append(
                    {
                        'source': source,
                        'target': target,
                        'relationship': str(relationship['relationship']),
                        'summary': existing_summary,
                    }
                )

            processed_relationships[relationship_key] = True

        except Exception as e:
            print(
                f'Error getting summary for relationship {source} -> '
                f'{target} ({relationship_type}), skipping: {e}'
            )

    return relationships_with_existing_summaries


def get_summaries_from_graph_db(
    chunk_entities: dict, selected_knowledge_domain: str, graph: FalkorDB
) -> dict:
    """
    Check the GraphDB for existing summaries for every node and
    relationship in `chunk_entities`, the merged output of
    `merge_chunk_entities_for_graph_rag()`:

    chunk_entities = {
        '0': {
            '<entities_and_relationships>': '<complete_dict>',
            '<chunk_text>': '<text>',
            '<source_doc_name>': '<name>'
        }
    }
    """

    print(
        '\nStoring entities and relationships in '
        f'{selected_knowledge_domain} graph DB\n'
    )

    try:
        # Get summaries for all nodes and relationships.
        for chunk_number, chunk_data in chunk_entities.items():
            print(
                '\nChecking for existing summaries for all nodes and '
                f'relationships in chunk {chunk_number} of total '
                f'{len(chunk_entities)} chunks...\n'
            )

            try:
                nodes_with_existing_summaries = get_summaries_for_all_nodes(
                    nodes=chunk_data['entities_and_relationships']['nodes'],
                    graph=graph,
                    get_source_documents=True,
                )
                chunk_entities[chunk_number]['entities_and_relationships'][
                    'nodes'
                ] = nodes_with_existing_summaries
            except Exception as e:
                print(
                    f'Error checking summaries for nodes in chunk '
                    f'{chunk_number}, skipping: {e}'
                )

            try:
                relationships_with_existing_summaries = (
                    get_summaries_for_all_relationships(
                        relationships=chunk_data['entities_and_relationships'][
                            'relationships'
                        ],
                        graph=graph,
                        get_source_documents=True,
                    )
                )
                chunk_entities[chunk_number]['entities_and_relationships'][
                    'relationships'
                ] = relationships_with_existing_summaries
            except Exception as e:
                print(
                    f'Error checking summaries for relationships in chunk '
                    f'{chunk_number}, skipping: {e}'
                )

    except Exception as e:
        print(f'Error getting summaries from graph DB: {e}')

    return chunk_entities


def merge_chunk_entities_for_graph_rag(chunk_entities: dict) -> dict:
    """
    Merge a complete chunk_entities dict of the form:

    chunk_entities = {
        '<graph_chunk_number_1>': {
            '<entities_and_relationships>': '<node_relationships_dict>',
            '<chunk_text>': '<text>',
            '<source_doc_name>': '<name>',
            '<page_number>': '<page_number>'
        },
        ...
    }

    All entities and relationships come from RAG context (user query plus
    semantic and lexical search), so merging enables de-duplication in the
    get-summary step; only nodes and relationships are needed to query the
    GraphDB.

    NOTE: see `assemble_chunks_for_graph_rag()` for the specific keys.
    'page_number' is intentionally not merged.
    """

    print('\nMerging chunk entities for graph RAG.\n')

    chunk_entities_merged = {
        0: {
            'chunk_text': '',
            'entities_and_relationships': {'nodes': [], 'relationships': []},
            'source_doc_name': '',
        }
    }

    for chunk_data in chunk_entities.values():
        try:
            chunk_entities_merged[0]['chunk_text'] += (
                f'{chunk_data["chunk_text"]} '
            )
            # extend() appends all elements; duplicates are handled later in
            # the get-summaries step.
            chunk_entities_merged[0]['entities_and_relationships'][
                'nodes'
            ].extend(chunk_data['entities_and_relationships']['nodes'])
            chunk_entities_merged[0]['entities_and_relationships'][
                'relationships'
            ].extend(chunk_data['entities_and_relationships']['relationships'])
            chunk_entities_merged[0]['source_doc_name'] += (
                f'{chunk_data["source_doc_name"]} '
            )

        except Exception as e:
            print(
                'Error merging chunk entities for graph RAG; proceeding '
                'with the original dict. WARNING: duplicates may remain, '
                f'affecting the context window: {e}'
            )

    return chunk_entities_merged


def assemble_chunks_for_graph_rag(
    docs: list[Document], user_query: str | None = None
) -> dict:
    """
    Transform a list of Document objects:

        docs = [
            Document(
                page_content='<page_content>',
                metadata={
                    'source_link': '<source_link>',
                    'source': '<source_filepath>',
                    'page_number': '<page_number>',
                    'entities_and_relationships':
                        '<entities_and_relationships>'
                }
            ),
            ...
        ]

    into:

        chunk_entities = {
            '<graph_chunk_number>': {
                'chunk_text': '<page_content>',
                'source_doc_name': '<source_filepath>',
                'page_number': '<page_number>',
                'entities_and_relationships':
                    '<entities_and_relationships>'
            },
            ...
        }

    for GraphRAG's query-response pipeline.

    NOTE: 'source_doc_name' and 'page_number' are unnecessary for the
    pipeline; the GraphDB summary provides them later. In
    `get_summaries_from_graph_db()`, `get_summaries_for_all_nodes()` and
    `get_summaries_for_all_relationships()` fetch them by setting
    `get_source_documents=True`.

    Summaries in the GraphDB always end with:

        {Source Document Name: AMD_Q4_and_FY_24_EarningsRelease_FINAL}
        {Page Number(s): [8]}  # For example...

    'chunk_text' is also unnecessary (only nodes and relationships are
    needed); all fields are kept in case future downstream tasks use them.
    """
    try:
        chunk_entities = {}
        # Same init as in convert-doc_chunks_to_graph_entities()
        graph_chunk_count = 1

        # For the legacy GraphRAG query pipeline, add the user query as a
        # chunk.
        if user_query is not None:
            user_query = (
                user_query.replace("'", '').replace('<br>', '').replace('?', '')
            )
            user_query_chunk_text = (
                'Do not attempt to answer any query that follows, simply '
                'proceed to extract nodes and relationships from the '
                f'following text:\n{user_query}'
            )
            chunk_entities[graph_chunk_count] = {
                'chunk_text': user_query_chunk_text,
                'source_doc_name': 'user_query',
            }
            graph_chunk_count += 1

        print('\nGenerating Graphing Chunks Dictionary...\n')

        for count, doc in enumerate(docs):
            try:
                source_filename = (
                    pathlib.Path(rf'{doc.metadata.get("source")}')
                    .resolve()
                    .name
                )

                page_number_list = []
                # Page numbers are useful but non-essential, so a dedicated
                # try-except avoids failing the whole chunk.
                try:
                    page_number_list.append(
                        int(doc.metadata.get('page_number'))
                    )
                    # Remove duplicates.
                    page_number_list = list(set(page_number_list))
                except Exception as e:
                    print(
                        f'Error getting page number for document {count} of '
                        f'{len(docs)}, skipping: {e}'
                    )

                # See the docstring for details on these keys.
                chunk_entities[graph_chunk_count] = {
                    'chunk_text': doc.page_content.strip().replace("'", ''),
                    'source_doc_name': source_filename,
                    'page_number': page_number_list,
                    'entities_and_relationships': ast.literal_eval(
                        doc.metadata.get('entities_and_relationships', '{}')
                    ),
                }
                graph_chunk_count += 1
            except Exception as e:
                print(
                    f'Error processing context document {count} of '
                    f'{len(docs)}: {e}'
                )

    except Exception as e:
        raise RuntimeError(
            f'Error assembling chunk_entities dictionary for GraphRAG: {e}'
        ) from e

    return chunk_entities


def execute_graph_rag(
    user_query: str, docs_with_graph_entities: list[Document]
) -> tuple[str, list[Document]]:
    """
    Execute GraphRAG on a list of Document objects holding combined local and
    Web RAG results. Their metadata carries 'entities_and_relationships'
    (empty dict for WebRAG / if no graph data is present).

    `assemble_chunks_for_graph_rag()` builds chunk_entities from the docs
    (see it for the structures); `merge_chunk_entities_for_graph_rag()`
    merges them into one chunk for the GraphDB summary queries, as only the
    total list of nodes and relationships matters.

    Deduplication of nodes and relationships occurs naturally in the merge
    step (see its comments). The merged chunk_entities are then used to
    fetch summaries from the GraphDB, which `get_summary_report()`
    de-duplicates and formats into a summary report.

    Returns a summary report string and a list combining the summaries and
    Web Documents as Document objects. See `get_summary_report()` for the
    structure of the report and list.
    """

    print(
        '\n\nExecuting GraphRAG. Timestamp: '
        f'{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n\n'
    )

    # --- 1. SEPARATE WEB DOCS FROM GRAPH DOCS ---
    graph_docs = []
    web_docs = []

    for doc in docs_with_graph_entities:
        # A blank dict is falsy, so the else block handles Web Docs.
        if doc.metadata.get('entities_and_relationships'):
            graph_docs.append(doc)
        else:
            web_docs.append(doc)

    print(
        f'Graph Pipeline: Processing {len(graph_docs)} Graph Docs and '
        f'preserving {len(web_docs)} Web Docs.'
    )

    # --- 2. SETUP GRAPH DB ---
    try:
        rag_support_module.bring_graph_db_online()
    except Exception as e:
        raise RuntimeError(
            f'Error bringing graph DB or graphing model online: {e}'
        ) from e

    try:
        selected_knowledge_domain = config_manager.read_config(
            ['selected_knowledge_domain']
        )['selected_knowledge_domain']
        client = rag_support_module.get_graph_db_client()
        # Will create the graph if it doesn't exist.
        graph = client.select_graph(selected_knowledge_domain)
    except Exception as e:
        raise RuntimeError(
            'Error connecting to / initializing graph for '
            f"'{selected_knowledge_domain}' in graph DB: {e}"
        ) from e

    # --- 3. EXECUTE GRAPH PIPELINE (ON GRAPH DOCS ONLY) ---
    summaries_list = []
    summary_report = ''

    if graph_docs:
        try:
            complete_chunk_entities = assemble_chunks_for_graph_rag(
                graph_docs, user_query=None
            )
            print(
                '\n\nlen of complete_chunk_entities: \n '
                f'{len(complete_chunk_entities.items())}\n\n'
            )
        except Exception as e:
            raise RuntimeError(
                f'Error assembling chunks for graph DB: {e}'
            ) from e

        try:
            merged_graph_rag_entities_and_relationships_dict = (
                merge_chunk_entities_for_graph_rag(complete_chunk_entities)
            )
            print(
                '\n\nlen of merged_graph_rag_entities_and_relationships_dict:'
                f' \n {len(merged_graph_rag_entities_and_relationships_dict)}'
                '\n\n'
            )
        except Exception as e:
            raise RuntimeError(
                f'Error merging chunk entities for GraphRAG: {e}'
            ) from e

        try:
            summarized_and_deduplicated_chunk_entities = (
                get_summaries_from_graph_db(
                    merged_graph_rag_entities_and_relationships_dict,
                    selected_knowledge_domain,
                    graph,
                )
            )
        except Exception as e:
            raise RuntimeError(
                'Error fetching summaries for entities and relationships '
                f'from graph DB: {e}'
            ) from e

        try:
            graph_rag_context_length_limit_chars = int(
                config_manager.read_config(
                    ['graph_rag_context_length_limit_chars']
                )['graph_rag_context_length_limit_chars']
            )
            summary_report, summaries_list = get_summary_report(
                summarized_and_deduplicated_chunk_entities,
                graph_rag_context_length_limit_chars,
                user_query,
            )
        except Exception as e:
            raise RuntimeError(f'Error getting summary report: {e}') from e

    else:
        print('No Graph Docs found (Web Search only).')

    # --- 4. MERGE WEB CONTENT BACK IN ---

    # A. Append Web Content to the Text Report (String)
    if web_docs:
        summary_report += (
            '\n\n'
            + '=' * 20
            + '\n EXTERNAL WEB SEARCH RESULTS \n'
            + '=' * 20
            + '\n\n'
        )
        """
        Multiplying a string ("=" * 20) repeats it, injecting this exact
        block into the prompt:
        ====================
        EXTERNAL WEB SEARCH RESULTS
        ====================
        """
        for doc in web_docs:
            summary_report += f'Title: {doc.metadata.get("title", "Unknown")}\n'
            summary_report += (
                f'source_link: {doc.metadata.get("source_link", "")}\n'
            )
            summary_report += f'Content: {doc.page_content}\n\n'

    # B. Merge Document Lists
    # If both are empty, the returned list is blank and execute-full_search
    # will fallback to the non-Graph docs list!
    final_docs_list = summaries_list + web_docs
    return summary_report, final_docs_list


def map_graph_entities_to_filtered_docs(
    combined_docs: list[Document], graph_entities_map: dict
) -> list[Document]:
    """
    Map graph entities to the filtered docs by assigning them to the metadata
    of the matching Document object.
    """
    print('\n\nMapping graph entities to filtered docs\n\n')
    for doc in combined_docs:
        if (
            doc.metadata.get('unique_id')
            and doc.metadata['unique_id'] in graph_entities_map
        ):
            doc.metadata['entities_and_relationships'] = graph_entities_map[
                doc.metadata['unique_id']
            ]
        else:
            # Web Doc or local doc without graph data: set an empty dict.
            doc.metadata['entities_and_relationships'] = {}
    return combined_docs


def rerank_results_ml(
    query: str,
    documents: list[Document],
    top_n: int = 5,
    ascending_relevance_sort: bool = True,
) -> list[Document]:
    print('\n\nReranking Invoked\n\n')

    # Safety check: don't crash if search returned nothing.
    if not documents:
        print('No documents to rerank.')
        return []

    try:
        config = config_manager.read_config(
            [
                'use_embedding_model_for_reranking',
                'selected_embedding_model',
                'selected_reranker_model',
                'reranker_torch_device',
                'embedding_torch_device',
            ]
        )

        use_embedding_model_for_reranking = (
            str(config['use_embedding_model_for_reranking']).lower() == 'true'
        )
        selected_embedding_model = str(config['selected_embedding_model'])
        selected_reranker_model = str(config['selected_reranker_model'])
        reranker_torch_device = str(config['reranker_torch_device'])
        embedding_torch_device = str(config['embedding_torch_device'])
    except Exception as e:
        print(f'Error reading reranker config, using defaults: {e}')
        # Fallbacks keep the code from crashing later.
        use_embedding_model_for_reranking = True
        selected_embedding_model = 'all-MiniLM-L6-v2'
        selected_reranker_model = 'all-MiniLM-L6-v2'
        reranker_torch_device = 'cpu'
        embedding_torch_device = 'cpu'

    if use_embedding_model_for_reranking:
        selected_reranker_model = selected_embedding_model
        reranker_torch_device = embedding_torch_device

    print(f'\n\nSelected model for re-ranking: {selected_reranker_model}\n\n')

    try:
        model = SentenceTransformer(
            selected_reranker_model,
            trust_remote_code=True,
            device=reranker_torch_device,
        )

        # Bi-Encoder logic. Do NOT use cross-encoder re-ranking models here;
        # stick to embedding models only for now!
        query_embedding = model.encode(query, convert_to_tensor=True)
        doc_contents = [doc.page_content for doc in documents]
        doc_embeddings = model.encode(doc_contents, convert_to_tensor=True)

        cosine_scores = util.pytorch_cos_sim(query_embedding, doc_embeddings)[0]

        # Attach score to metadata and sort.
        # Zip documents with their scores; enumerate would pair each score
        # with an index instead, which is not what we want!
        doc_score_pairs = list(zip(documents, cosine_scores))

        # Sort by score descending (sort paired items).
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)

        top_pairs = doc_score_pairs[:top_n]

        # Update metadata with scores.
        for doc, score in top_pairs:
            doc.metadata['relevance_score'] = float(score)

        # Drop the scores, keeping just the docs.
        top_docs = [doc for doc, _ in top_pairs]

        if ascending_relevance_sort:
            # "Lost in the Middle" optimization: highest score last, closest
            # to the LLM generation prompt. top_docs[::-1] reverses the list;
            # .reverse() would return None and mutate in place.
            return top_docs[::-1]
        else:
            return top_docs

    except Exception as e:
        print(f'Reranking failed: {e}')
        return documents[:top_n]


def combine_and_deduplicate_search_results(
    whoosh_results: list[dict], vector_results: list[Document]
) -> tuple[list[Document], dict]:
    """
    Combine whoosh and vector results into one list of Documents while
    building a graph-entities map. Each Document gets a unique ID in its
    metadata, also used as the map key, to map 'entities_and_relationships'
    back to it.

    Graph entities are kept separate to keep the Document lightweight, since
    it may be appended to the user prompt as RAG context. The entities are
    only needed for GraphDB summaries when GraphRAG is enabled; embedding
    them would just bloat the RAG context.
    """
    print('\n\nCombining whoosh and vector results\n\n')

    combined_results = []
    graph_entities_map = {}

    # Convert whoosh results to Document objects
    for result in whoosh_results:
        temp_unique_id = str(uuid.uuid4())
        combined_results.append(
            Document(
                page_content=result['content'].strip().replace('\n', ' '),
                metadata={
                    'source_link': result['source_link'],
                    'source': result['source'],
                    'page_number': result['page_number'],
                    'unique_id': temp_unique_id,
                },
            )
        )
        graph_entities_map[temp_unique_id] = result[
            'entities_and_relationships'
        ]

    # Add the vector results. We can't just extend here: doing so
    # would require re-searching the vectorDB to include or
    # exclude graph entities, which is far worse.
    for doc in vector_results:
        temp_unique_id = str(uuid.uuid4())
        combined_results.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    'source_link': doc.metadata['source_link'],
                    'source': doc.metadata['source'],
                    'page_number': doc.metadata['page_number'],
                    'unique_id': temp_unique_id,
                },
            )
        )
        graph_entities_map[temp_unique_id] = doc.metadata[
            'entities_and_relationships'
        ]

    # Filter out duplicate documents by page_content.
    try:
        seen = {}
        unique_results = []
        for doc in combined_results:
            if doc.page_content not in seen:
                seen[doc.page_content] = True
                unique_results.append(doc)

        combined_results = unique_results
    except Exception as e:
        print(
            f'Error filtering duplicate documents, returning all results: {e}'
        )

    return combined_results, graph_entities_map


def search_whoosh_index(query: str) -> list[dict]:
    print('Searching Whoosh Index')

    try:
        config = config_manager.read_config(
            [
                'fetch_top_k_results_from_whoosh',
                'whoosh_search_weighting',
                'min_lexical_similarity_threshold',
            ]
        )
        fetch_top_k_results_from_whoosh = int(
            config['fetch_top_k_results_from_whoosh']
        )
        whoosh_search_weighting = config['whoosh_search_weighting']
        # As with semantic search, higher scores are better, but Whoosh uses
        # a different range.
        min_lexical_similarity_threshold = float(
            config['min_lexical_similarity_threshold']
        )
    except Exception as e:
        raise RuntimeError(f'Error reading Whoosh config: {e}') from e

    try:
        whoosh_index_folder = rag_support_module.determine_whoosh_index_folder()
    except Exception as e:
        raise RuntimeError(f'Error determining Whoosh index folder: {e}') from e

    try:
        ix = rag_support_module.get_whoosh_index_object_for_folder(
            whoosh_index_folder
        )
    except Exception as e:
        raise RuntimeError(f'Error getting Whoosh index object: {e}') from e

    # Rough BM25F ranges: 0.0 no match; 1-2 weak; 3-5 moderate; 6+ strong.
    whoosh_weighting = scoring.BM25F()
    if whoosh_search_weighting == 'TF-IDF':
        # TF-IDF ranges: 0.0 no match; 1-4 weak; 5-10 moderate; 10+ strong.
        whoosh_weighting = scoring.TF_IDF()

    try:
        with ix.searcher(weighting=whoosh_weighting) as searcher:
            query_parser = QueryParser(
                'content', schema=ix.schema, group=OrGroup
            )
            parsed_query = query_parser.parse(query)

            results = searcher.search(
                parsed_query, limit=fetch_top_k_results_from_whoosh
            )
            print(f'Whoosh Results: Number of results: {len(results)}')

            # Filter by score threshold
            filtered_results = [
                {
                    'content': result['content'],
                    'source_link': result['source_link'],
                    'source': result['source'],
                    'page_number': result['page_number'],
                    'entities_and_relationships': result[
                        'entities_and_relationships'
                    ],
                    'score': result.score,
                }
                for result in results
                if result.score >= min_lexical_similarity_threshold
            ]
            print(
                'Whoosh Results: Number of results after filtering by score '
                f'threshold {min_lexical_similarity_threshold}: '
                f'{len(filtered_results)}'
            )

            # If no results, try a more lenient search:
            if not filtered_results:
                print(
                    'No lexical results found after filtering by score '
                    'threshold, trying a more lenient search...'
                )
                terms = [
                    Term('content', word) for word in query.lower().split()
                ]
                or_query = Or(terms)
                lenient_results = searcher.search(
                    or_query, limit=fetch_top_k_results_from_whoosh
                )
                print(
                    'Number of results after very lenient search: '
                    f'{len(lenient_results)}'
                )

                filtered_results = [
                    {
                        'content': result['content'],
                        'source_link': result['source_link'],
                        'source': result['source'],
                        'page_number': result['page_number'],
                        'entities_and_relationships': result[
                            'entities_and_relationships'
                        ],
                        'score': result.score,
                    }
                    for result in lenient_results
                    if result.score >= min_lexical_similarity_threshold
                ]
                print(
                    'Whoosh Results: Number of results after filtering by '
                    f'score threshold {min_lexical_similarity_threshold} '
                    f'in very lenient search: {len(filtered_results)}'
                )

            return filtered_results

    except Exception as e:
        print(f'Error searching Whoosh index: {e}')
        return []


def search_vector_db(
    user_query: str,
    embedding_function: str,
    fetch_top_k_results_from_vectordb: int,
) -> list[Document]:
    print('Searching vectorDB')

    torch_device = config_manager.read_config(['embedding_torch_device'])[
        'embedding_torch_device'
    ]

    min_semantic_similarity_threshold = float(
        config_manager.read_config(['min_semantic_similarity_threshold'])[
            'min_semantic_similarity_threshold'
        ]
    )

    path_to_knowledge_domain = rag_support_module.get_path_to_knowledge_domain()
    vector_db_path = rag_support_module.create_vector_db_directory(
        path_to_knowledge_domain, embedding_function
    )

    print(
        f'Searching Knowledge Domain: {path_to_knowledge_domain} with '
        f'embedding function: {embedding_function}'
    )

    # Load Embedding Model
    embedding_model = None
    try:
        embedding_model = SentenceTransformer(
            embedding_function, trust_remote_code=True, device=torch_device
        )
    except Exception as e:
        print(f'Error loading embedding model for vector search: {e}')

    try:
        # Initialize Chroma Client and collection
        chroma_client = chromadb.PersistentClient(
            path=str(vector_db_path),
            settings=chromadb.Settings(allow_reset=True),
        )
        # ChromaDB defaults to L2 distance (lower is better); we want cosine
        # distance (higher is better).
        collection = chroma_client.get_or_create_collection(
            name='knowledge_domain', metadata={'hnsw:space': 'cosine'}
        )

        query_embedding = embedding_model.encode(user_query)

        # 'results' is a dict with keys 'documents', 'metadatas',
        # 'distances', each holding a list of length
        # `fetch_top_k_results_from_vectordb`. Embeddings are NumPy arrays,
        # so convert them to lists of lists; top-k means the top of the
        # matched set, regardless of actual similarity score!
        results = collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=fetch_top_k_results_from_vectordb,
            include=['documents', 'metadatas', 'distances'],
        )

        # Format like LangChain's output for consistency. ChromaDB scores
        # range from -1 (perfect dissimilarity) to 1 (perfect similarity),
        # with 0.0 meaning no similarity. zip() pairs the parallel lists.
        docs_list_with_cosine_distance = [
            (Document(page_content=doc, metadata=metadata), distance)
            for doc, metadata, distance in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0],
            )
            if distance >= min_semantic_similarity_threshold
        ]

        print(
            'Result of Semantic Search: Found '
            f'{len(docs_list_with_cosine_distance)} documents of '
            f'{len(results["documents"][0])} with a minimum semantic '
            f'similarity threshold of {min_semantic_similarity_threshold}'
        )
        return docs_list_with_cosine_distance
    except Exception as e:
        print(f'Error performing similarity search: {e}')
        return []


def search_searxng(
    user_query: str, category: str = 'general'
) -> list[Document]:
    """
    Search the web for information using SearXNG.
    """
    try:
        print('\n\nSearching Web via local SearXNG server...\n\n')

        config = config_manager.read_config(
            ['assign_host_port_to_searxng_server']
        )

        url = (
            'http://localhost:'
            f'{config["assign_host_port_to_searxng_server"]}/search'
        )

        params = {
            'q': user_query,
            'format': 'json',
            'categories': category,
            'language': 'auto',
        }
        response = requests.get(url, params=params, timeout=20)
        results = response.json().get('results', [])

        if not results:
            return []

        documents = []
        print(f'Scraping {len(results)} URLs...')
        for res in results:
            try:
                snippet = res.get('content', '')

                if snippet:
                    # This Document has no unique_id or page_number (the
                    # latter for obvious reasons); the missing former is
                    # handled by map-graph_entities_to_filtered_docs() later.
                    doc = Document(
                        page_content=snippet,
                        metadata={
                            'source_link': res['url'],
                            'source': res['engine'],
                            'title': res['title'],  # instead of 'page_number'
                            # Placeholder instead of 'unique_id'.
                            'score': 0.0,
                        },
                    )
                    documents.append(doc)
            except:
                continue

        print(f'Scraped {len(documents)} documents from SearXNG')
        return documents

    except Exception as e:
        print(f'Error searching SearXNG: {e}')
        return []


def _fetch_webpage_fallback(
    url: str, user_agent: str, max_chars: int = 11000, timeout: int = 10
) -> dict:
    """Fallback using requests and BeautifulSoup."""

    try:
        headers = {'User-agent': user_agent}

        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove boilerplate
        for element in soup(
            [
                'script',
                'style',
                'nav',
                'footer',
                'header',
                'aside',
                'advertisement',
                'ad',
                'iframe',
                'noscript',
            ]
        ):
            element.decompose()

        # Find main content
        main_content = None
        for selector in [
            'main',
            'article',
            '[role="main"]',
            '.content',
            '.post',
            '#content',
            '#main',
            '.article',
        ]:
            main_content = soup.select_one(selector)
            if main_content:
                break

        text_source = main_content if main_content else soup.body

        if not text_source:
            raise RuntimeError('Could not parse content with bs4.')

        text = text_source.get_text(separator='\n', strip=True)
        lines = [line.strip() for line in text.splitlines if line.strip()]
        text = '\n'.join(lines)

        if len(text) > max_chars:
            text = (
                text[:max_chars]
                + '\n\n[Content truncated to top '
                + f'{max_chars} from total {len(text)} chars.]'
            )

        print(
            '\n\nSuccessfully extracted main content from URL using backup '
            f'method (BS4): {url}\n\n{text}\n\n'
        )

        return {
            'success': True,
            'message': (
                f'Successfully extracted main content from URL: {url}\n\n{text}'
            ),
            'content': text,
            'url': url,
        }

    except Exception as e:
        return {
            'success': False,
            'message': (
                f'Error processing URL: {url}. Extraction via trafilatura '
                f'and backup bs4 failed: {e}'
            ),
        }


def _get_robots_parser_protego(url: str, timeout: int = 10) -> Protego | None:
    """Check robots.txt for a given URL."""
    parsed = urlparse(url)
    robots_url = f'{parsed.scheme}://{parsed.netloc}/robots.txt'

    try:
        response = requests.get(robots_url, timeout=timeout)
        if response.status_code == 200:
            return Protego.parse(response.text)
        return None  # No robots.txt = allow all
    except Exception:
        return None  # Network error = assume allowed


def fetch_webpage(url: str, **kwargs) -> dict:
    """
    Fetch and extract the main content from a webpage.
    Respects robots.txt before fetching.
    """

    # 0. Read config
    config = config_manager.read_config(
        ['respect_robots', 'max_url_context_chars', 'fetch_url_timeout_seconds']
    )
    timeout = config['fetch_url_timeout_seconds']
    max_chars = int(config['max_url_context_chars'])

    # 1. Check robots.txt first
    user_agent = 'Privion-LE-Research-Bot/1.0'

    if config['respect_robots']:
        parser = _get_robots_parser_protego(url, timeout)

        if parser and not parser.can_fetch(user_agent, url):
            return {
                'success': False,
                'message': f'Access to {url} denied by robots.txt',
            }

    # 2. Rate limiting - be polite!
    time.sleep(0.5)  # 500ms delay between requests

    # 3. Proceed with content extraction (same as before)
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            raise RuntimeError('Could not download page content.')

        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            deduplicate=True,
            output_format='markdown',
        )

        if not text:
            raise RuntimeError('No meaningful content found.')

        # Truncate if too long
        if len(text) > max_chars:
            text = (
                text[:max_chars]
                + '\n\n[Content truncated to top '
                + f'{max_chars} from total {len(text)} chars.]'
            )

        print(
            '\n\nSuccessfully extracted main content from URL using '
            f'Trafilatura: {url}\n\n{text}\n\n'
        )

        return {
            'success': True,
            'message': (
                f'Successfully extracted main content from URL: {url}\n\n{text}'
            ),
            'content': text,
            'url': url,
        }

    except requests.exceptions.Timeout:
        return {
            'success': False,
            'message': f'Request timed out for URL: {url}',
        }
    except requests.exceptions.RequestException as e:
        return {
            'success': False,
            'message': f'Failed to fetch URL: {url}. Error: {e}',
        }
    except Exception:
        return _fetch_webpage_fallback(url, user_agent, max_chars, timeout)


def legacy_execute_search_tools_on_query(
    user_query: str,
    embedding_function: str,
    llm_set_config: dict,
    filter_top_k_results_by_reranking: int,
    fetch_top_k_results_from_vectordb: int,
) -> tuple[list[Document], bool, str | None]:
    print('Searching knowledge base')

    if not llm_set_config.get('do_rag', True) and not llm_set_config.get(
        'perform_graph_rag', False
    ):
        print('No RAG or GraphRAG to perform, returning...')
        return [], False, None

    filtered_docs = []
    try:
        docs_list_with_cosine_distance = search_vector_db(
            user_query,
            embedding_function,
            int(fetch_top_k_results_from_vectordb),
        )
        # `doc, _` selects only the Document, not the (Document, score)
        # tuple.
        filtered_docs = [doc for doc, _ in docs_list_with_cosine_distance]
    except Exception as e:
        print(f'Error performing vector search: {e}')

    whoosh_results = []
    try:
        whoosh_results = search_whoosh_index(user_query)
    except Exception as e:
        print(f'Error performing whoosh search: {e}')

    combined_docs = []
    try:
        # Combine the whoosh and vector results.
        combined_docs, graph_entities_map = (
            combine_and_deduplicate_search_results(
                whoosh_results, filtered_docs
            )
        )
    except Exception as e:
        print(f'Error combining and deduplicating results: {e}')
        combined_docs = filtered_docs

    if not combined_docs:
        print('No documents for citations, returning...')
        return [], False, None

    try:
        docs = rerank_results_ml(
            user_query, combined_docs, top_n=filter_top_k_results_by_reranking
        )
    except Exception as e:
        print(f'Error reranking search results: {e}')
        docs = combined_docs

    perform_graph_rag = llm_set_config.get('perform_graph_rag', False)
    enable_graph_rag = config_manager.read_config(['enable_graph_rag'])[
        'enable_graph_rag'
    ]

    graph_rag_context = None
    # All conditions must be met for GraphRAG to be performed.
    if (
        perform_graph_rag
        and llm_set_config.get('do_rag', True)
        and enable_graph_rag
    ):
        try:
            docs_with_graph_entities = map_graph_entities_to_filtered_docs(
                docs, graph_entities_map
            )
            graph_rag_context, summaries_list = execute_graph_rag(
                user_query, docs_with_graph_entities
            )
            if len(summaries_list) > 0:
                return (
                    summaries_list,
                    llm_set_config.get('do_rag', True),
                    graph_rag_context,
                )
        except Exception as e:
            print(f'Error executing graph RAG: {e}')
    else:
        # If the LLM elected to use GraphRAG but the user has disabled it,
        # set perform_graph_rag to False to avoid downstream issues.
        config_manager.safe_write_config({'perform_graph_rag': False})

    return docs, llm_set_config.get('do_rag', True), graph_rag_context


def execute_full_search(
    query: str, category: str, stream_session_id: str | None = None
) -> dict:
    print('Executing full search')

    try:
        rag_config = config_manager.read_config(
            [
                'selected_embedding_model',
                'filter_top_k_results_by_reranking',
                'fetch_top_k_results_from_vectordb',
                'enable_graph_rag',
                'force_disable_rag',
                'enable_web_search',
            ]
        )
    except Exception as e:
        raise RuntimeError(f'Error reading RAG config: {e}') from e

    if rag_config['force_disable_rag']:
        print('Force disable rag is True, returning...')
        return {
            'success': False,
            'message': 'RAG is Forcefully Disabled',
            'docs': [],
            'do_rag': False,
            'graph_rag_context': None,
        }

    filtered_docs = []
    try:
        docs_list_with_cosine_distance = search_vector_db(
            query,
            rag_config['selected_embedding_model'],
            int(rag_config['fetch_top_k_results_from_vectordb']),
        )
        # `doc, _` selects only the Document, not the (Document, score)
        # tuple.
        filtered_docs = [doc for doc, _ in docs_list_with_cosine_distance]
    except Exception as e:
        print(f'Error performing vector search: {e}')

    whoosh_results = []
    try:
        whoosh_results = search_whoosh_index(query)
    except Exception as e:
        print(f'Error performing whoosh search: {e}')

    combined_docs = []
    graph_entities_map = {}
    try:
        # Combine the whoosh and vector results.
        combined_docs, graph_entities_map = (
            combine_and_deduplicate_search_results(
                whoosh_results, filtered_docs
            )
        )
    except Exception as e:
        print(f'Error combining and deduplicating results: {e}')
        combined_docs = filtered_docs

    web_docs = []
    if rag_config['enable_web_search']:
        try:
            print('Attempting Web Search via SearXNG...')
            web_docs = search_searxng(query, category)
            print(f'Web search returned {len(web_docs)} documents')
        except Exception as e:
            print(f'Error performing web search: {e}')

    # Merge AFTER Document-RAG deduplication so we don't break GraphRAG
    # logic, but BEFORE reranking so the AI can choose the best content.
    if web_docs:
        combined_docs.extend(web_docs)

    # --- Safety Check ---
    if not combined_docs:
        print('No documents for citations, returning...')
        return {
            'success': False,
            'message': 'No citation data found for query',
            'docs': [],
            'do_rag': False,
            'graph_rag_context': None,
        }

    docs = []
    try:
        docs = rerank_results_ml(
            query,
            combined_docs,
            top_n=int(rag_config['filter_top_k_results_by_reranking']),
        )
    except Exception as e:
        print(f'Error reranking search results: {e}')
        docs = combined_docs

    if rag_config['enable_graph_rag']:
        try:
            docs_with_graph_entities = map_graph_entities_to_filtered_docs(
                docs, graph_entities_map
            )
            graph_rag_context, summaries_list = execute_graph_rag(
                query, docs_with_graph_entities
            )

            # GraphRAG results actually exist!
            if len(summaries_list) > 0 and len(graph_rag_context) > 0:
                persist_rag_context(stream_session_id, summaries_list)
                return {
                    'success': True,
                    'message': graph_rag_context,
                    'docs': summaries_list,
                    'do_rag': True,
                    'graph_rag_context': graph_rag_context,
                }

        except Exception as e:
            print(f'Error executing graph RAG: {e}')

    else:
        persist_rag_context(stream_session_id, docs)

    return {
        'success': True,
        'message': docs,
        'docs': str(docs),
        'do_rag': True,
        'graph_rag_context': None,
    }
