"""Real-model rerank HTTP contracts: routes, ordering, batch independence and refusals.

Guards the Qwen3-Reranker runner as the server reaches it: the five rerank
routes answer the same scores, a document's score does not depend on the
other documents or their order, and text-only, over-length and model-name
refusals keep their error codes (#1548, the in-tree Qwen3-Reranker-0.6B).
"""

import math

QUERY = 'how do I enable prefix caching and what does it cost in memory'
DOCUMENTS = [
    'Prefix caching keeps the K/V of a repeated prompt prefix, so a second '
    'request that starts the same way skips its prefill. Each cached token '
    'costs memory for its keys and values in every layer.',
    'Bananas are yellow when they are ripe.',
    'The server listens on 127.0.0.1 by default; pass --host to bind another '
    'address.',
    'A reranker scores how well a document answers a query.',
]
ROUTES = ('/v1/rerank', '/v1/reranking', '/rerank', '/reranking', '/v2/rerank')
# Over 8,192 tokens with the template in any tokenizer.
LONG_DOCUMENT = ' '.join(['caching'] * 12000)


def scores(payload, count):
    results = payload['results']
    assert len(results) == count, payload
    by_index = {row['index']: row['relevance_score'] for row in results}
    assert sorted(by_index) == list(range(count)), payload
    assert all(math.isfinite(value) and 0 <= value <= 1 for value in by_index.values()), payload
    ordered = [row['relevance_score'] for row in results]
    assert ordered == sorted(ordered, reverse=True), 'results are not sorted by score'
    return by_index


def run(evidence, url, model):
    def body(documents, **extra):
        return {'model': model, 'query': QUERY, 'documents': documents, **extra}

    with evidence.case('routes-agree') as case:
        reference = None
        for route in ROUTES:
            payload = evidence.json(url + route, label='route' + route.replace('/', '-'),
                                    json=body(DOCUMENTS))
            assert payload['model'] == model, payload
            assert payload['usage']['prompt_tokens'] > 0, payload
            got = scores(payload, len(DOCUMENTS))
            reference = reference or got
            assert got == reference, (route, got, reference)
        top = max(reference, key=reference.get)
        case.update(scores=reference, top=top)
        assert top == 0, ('the caching passage should rank first', reference)

    with evidence.case('order-and-batch-independence'):
        # The engine packs every document of a request into one forward; a
        # score must be the same bits alone, reordered or beside others.
        reversed_payload = evidence.json(url + '/v1/rerank', label='reversed',
                                         json=body(list(reversed(DOCUMENTS))))
        reversed_scores = scores(reversed_payload, len(DOCUMENTS))
        last = len(DOCUMENTS) - 1
        assert all(reversed_scores[last - i] == reference[i] for i in reference), reversed_scores
        alone = evidence.json(url + '/v1/rerank', label='alone', json=body(DOCUMENTS[:1]))
        assert scores(alone, 1)[0] == reference[0], (alone, reference[0])

    with evidence.case('top-n-and-documents'):
        payload = evidence.json(url + '/v1/rerank', label='top-n',
                                json=body(DOCUMENTS, top_n=2, return_documents=True))
        assert [row['index'] for row in payload['results']] == sorted(
            reference, key=lambda i: (-reference[i], i))[:2], payload
        assert all(row['document']['text'] == DOCUMENTS[row['index']]
                   for row in payload['results']), payload

    with evidence.case('instruction-changes-score'):
        payload = evidence.json(url + '/v1/rerank', label='instruction', json=body(
            DOCUMENTS[:1], instruction='Given a question about Gufo, find the page that answers it'))
        assert scores(payload, 1)[0] != reference[0], 'the instruction must reach the prompt'

    with evidence.case('text-only'):
        image = {'content': [{'type': 'image_url',
                              'image_url': {'url': 'data:image/png;base64,iVBORw0KGgo='}}]}
        evidence.reject(url + '/v1/rerank', 'unsupported_input', label='image',
                        json=body([DOCUMENTS[0], image]))

    with evidence.case('over-length'):
        evidence.reject(url + '/v1/rerank', 'context_length_exceeded', label='too-long',
                        json=body([DOCUMENTS[0], LONG_DOCUMENT]))
        payload = evidence.json(url + '/v1/rerank', label='truncated',
                                json=body([DOCUMENTS[0], LONG_DOCUMENT], truncate=True))
        got = scores(payload, 2)
        assert got[0] == reference[0], (got, reference[0])

    with evidence.case('model-not-found'):
        status, response, _ = evidence.call(url + '/v1/rerank', label='other-model',
                                            json={**body(DOCUMENTS[:1]), 'model': 'not-' + model})
        assert status == 404 and b'model_not_found' in response, (status, response[:300])

    with evidence.case('recovers-after-errors'):
        payload = evidence.json(url + '/v1/rerank', label='after-errors', json=body(DOCUMENTS))
        assert scores(payload, len(DOCUMENTS)) == reference
