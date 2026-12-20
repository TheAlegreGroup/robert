"""Exercise easyROB provider protocols over real HTTP without cloud credentials."""

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest

from gui_easyrob.bot.answer_metadata import EvidenceOrigin, WebSearchMode
from gui_easyrob.bot.bot_context import GuiSnapshot
from gui_easyrob.bot.llm_providers import (
    LLMProviderError, LLMProviderErrorKind, build_provider_registry,
)


@pytest.fixture
def provider_server():
    state = {'payload': {}, 'status': 200, 'requests': []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state['requests'].append((self.path, dict(self.headers),
                json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            body = json.dumps(state['payload']).encode('utf-8')
            self.send_response(state['status'])
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
    thread.start()
    try:
        yield state, f'http://127.0.0.1:{server.server_port}/v1'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def _snapshot():
    return GuiSnapshot(active_tab='ROBERT', workflow='Full Workflow',
        main_csv_path='train.csv', test_csv_path='', target_column='yield',
        prediction_type='Regression', process_running=False, run_enabled=True,
        stop_enabled=False, recent_console='', console_terms=[],
        aqme_workflow_enabled=False, enabled_tabs=['ROBERT'], disabled_tabs=[])


def _adapter(provider, endpoint):
    adapter = build_provider_registry()[provider]
    # Redirect only the service address; preserve the real transport and parser.
    adapter.spec = replace(adapter.spec, endpoint=endpoint,
        input_cost_per_million=2., cached_input_cost_per_million=.5,
        output_cost_per_million=4.)
    return adapter


@pytest.mark.parametrize('provider', ['OpenAI', 'Anthropic', 'Groq', 'Google Gemini', 'OpenRouter', 'Mistral'])
def test_http_request_response_usage_and_authentication(provider_server, provider):
    state, endpoint = provider_server
    adapter = _adapter(provider, endpoint)
    usage = {'input_tokens': 100, 'output_tokens': 25, 'total_tokens': 125,
             'input_tokens_details': {'cached_tokens': 20}}
    if provider == 'OpenAI':
        response = {'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'A measured answer.'}]}], 'usage': usage}
    elif provider == 'Anthropic':
        response = {'content': [{'type': 'text', 'text': 'A measured answer.'}], 'usage': usage}
    elif provider == 'Google Gemini':
        response = {'candidates': [{'content': {'parts': [{'text': 'A measured answer.'}]}}],
                    'usageMetadata': {'promptTokenCount': 100, 'candidatesTokenCount': 25,
                                      'totalTokenCount': 125, 'cachedContentTokenCount': 20}}
    else:
        response = {'choices': [{'message': {'content': 'A measured answer.'}}], 'usage': usage}
    state['payload'] = response
    answer = adapter.generate_answer_with_usage('Explain this result.', _snapshot(), [], 'local-test-key')
    assert answer.text == 'A measured answer.'
    assert answer.usage.prompt_tokens == 100
    assert answer.usage.completion_tokens == 25
    assert answer.usage.total_tokens == 125
    assert answer.usage.cached_prompt_tokens == 20
    assert answer.usage.is_estimated is False
    assert answer.usage.estimated_model_cost_usd == pytest.approx((80*2 + 20*.5 + 25*4)/1e6)
    assert answer.usage.estimated_search_cost_usd == 0
    assert answer.metadata.evidence_origin is EvidenceOrigin.LOCAL_DOCUMENTATION
    assert len(state['requests']) == 1
    path, headers, body = state['requests'][0]
    assert headers['Content-Type'] == 'application/json'
    if provider == 'Anthropic':
        assert headers['x-api-key'] == 'local-test-key'
        assert headers['anthropic-version'] == '2023-06-01'
        assert body['system'] and body['messages'][0]['role'] == 'user'
    elif provider == 'Google Gemini':
        assert headers['x-goog-api-key'] == 'local-test-key'
        assert path.endswith(f'/{adapter.spec.default_model}:generateContent')
        assert body['system_instruction']['parts'][0]['text']
    else:
        assert headers['Authorization'] == 'Bearer local-test-key'
        assert body['model'] == adapter.spec.default_model
    if provider == 'OpenRouter':
        assert headers['HTTP-Referer'] == 'https://easyrob.local'
        assert headers['X-Title'] == 'robBOT'


@pytest.mark.parametrize('status,kind', [(401, LLMProviderErrorKind.AUTHENTICATION),
    (403, LLMProviderErrorKind.AUTHENTICATION), (429, LLMProviderErrorKind.RATE_LIMIT),
    (400, LLMProviderErrorKind.INVALID_REQUEST), (503, LLMProviderErrorKind.UNAVAILABLE_SERVICE)])
def test_http_errors_keep_status_and_redact_credentials(provider_server, status, kind):
    state, endpoint = provider_server
    state.update(status=status, payload={'error': {'message': 'Rejected key local-test-key'}})
    with pytest.raises(LLMProviderError) as caught:
        _adapter('OpenAI', endpoint).generate_answer('Explain this result.', _snapshot(), [], 'local-test-key')
    assert caught.value.kind is kind
    assert caught.value.status_code == status
    assert 'local-test-key' not in str(caught.value)
    assert len(str(caught.value)) <= 200
    assert len(state['requests']) == 1


@pytest.mark.parametrize('provider', ['OpenAI', 'Anthropic', 'Groq'])
def test_search_sources_are_deduplicated_and_search_count_is_enforced(provider_server, provider):
    state, endpoint = provider_server
    source = {'title': 'Official manual', 'url': 'https://example.org/manual'}
    duplicate = {'title': 'Same manual', 'url': 'https://EXAMPLE.org/manual/'}
    unsafe = {'title': 'Invalid source', 'url': 'file:///local/secret'}
    if provider == 'OpenAI':
        search = {'type': 'web_search_call', 'action': {'type': 'search', 'sources': [source, duplicate, unsafe]}}
        state['payload'] = {'output': [search, {'type': 'message', 'content': [{'type': 'output_text', 'text': 'A sourced answer.'}]}]}
    elif provider == 'Anthropic':
        search = {'type': 'web_search_tool_result', 'content': [dict(s, type='web_search_result') for s in (source, duplicate, unsafe)]}
        state['payload'] = {'content': [search, {'type': 'text', 'text': 'A sourced answer.'}],
                            'usage': {'input_tokens': 10, 'output_tokens': 5, 'server_tool_use': {'web_search_requests': 1}}}
    else:
        search = {'type': 'search', 'search_results': {'results': [source, duplicate, unsafe]}}
        state['payload'] = {'choices': [{'message': {'content': 'A sourced answer.', 'executed_tools': [search]}}]}
    adapter = _adapter(provider, endpoint)
    result = adapter.generate_answer_with_usage('Find documentation.', _snapshot(), [], 'local-test-key',
        web_search_mode=WebSearchMode.REQUIRED, evidence_origin=EvidenceOrigin.WEB_AND_DOCUMENTATION)
    assert result.text == 'A sourced answer.'
    assert [(s.title, s.url) for s in result.metadata.sources] == [('Official manual', 'https://example.org/manual')]
    assert result.usage.search_requests == 1
    assert result.metadata.evidence_origin is EvidenceOrigin.WEB_AND_DOCUMENTATION
    body = state['requests'][0][2]
    if provider == 'OpenAI':
        assert body['tool_choice'] == 'required' and body['max_tool_calls'] == 1
        state['payload']['output'].insert(0, search)
    elif provider == 'Anthropic':
        assert body['tools'][0]['max_uses'] == 1
        state['payload']['usage']['server_tool_use']['web_search_requests'] = 2
    else:
        assert body['compound_custom']['tools']['enabled_tools'] == ['web_search']
        state['payload']['choices'][0]['message']['executed_tools'].append(search)
    with pytest.raises(LLMProviderError, match='one-search policy'):
        adapter.generate_answer('Find documentation.', _snapshot(), [], 'local-test-key', web_search_mode=WebSearchMode.REQUIRED)
    assert len(state['requests']) == 2
