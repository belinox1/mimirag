import asyncio
import json
import sys

from helpers import source
import pytest

pytest.importorskip('mcp')
from mcp import Client, StdioServerParameters

from mimirag.candidates import CandidateIndex
from mimirag.code import CodeRepository
from mimirag.errors import MimiRAGError
from mimirag.index import Index
from mimirag.server import CandidateSearch, create_server, main


class Keywords:
    def embed(self, text, *, query=False):
        return [float(text.lower().count(word)) for word in ('oil', 'glass')] + [0.1]


@pytest.fixture
def index(tmp_path):
    texts = {'oil.txt': 'Pour fresh oil into the font.', 'glass.txt': 'Polish the lantern glass weekly.'}
    for name, text in texts.items():
        (tmp_path / name).write_text(text + '\n')
    built = Index(tmp_path / 'index.sqlite', dict(documents=[source(tmp_path, n) for n in texts]), root=tmp_path)
    built.build()
    return built


def call(server, *steps):
    async def run():
        async with Client(server) as client:
            return [await client.call_tool(name, arguments) for name, arguments in steps]

    return asyncio.run(run())


def tools(server):
    async def run():
        async with Client(server) as client:
            return {tool.name: tool for tool in (await client.list_tools()).tools}

    return asyncio.run(run())


def test_search_and_resolve_round_trip(index):
    server = create_server(index)
    listed = tools(server)
    assert set(listed) == {'search', 'resolve'}
    assert all(tool.annotations.read_only_hint for tool in listed.values())
    (found,) = call(server, ('search', dict(query='lantern glass')))
    assert not found.is_error
    hit = found.structured_content['evidence'][0]
    assert hit['locator']['source'] == 'glass'
    (resolved,) = call(server, ('resolve', dict(locator=hit['locator'])))
    assert resolved.structured_content['evidence'][0]['excerpt'] == hit['excerpt']


def test_refusals_are_actionable_tool_errors(index, tmp_path):
    server = create_server(index)
    hybrid, stale = call(
        server, ('search', dict(query='oil', mode='hybrid')), ('resolve', dict(locator=dict(tool='search', format=0)))
    )
    assert hybrid.is_error
    assert 'mode="lexical"' in hybrid.content[0].text
    assert stale.is_error
    assert 'LocatorError' in stale.content[0].text
    (tmp_path / 'oil.txt').write_text('Changed.\n')
    (changed,) = call(server, ('search', dict(query='oil')))
    assert changed.is_error
    assert 'IntegrityError' in changed.content[0].text


def test_hybrid_mode_and_code_tools(index, tmp_path, git_repo):
    repo, commit = git_repo({'src/lamp.py': 'def trim_wick():\n    return 1\n'})
    code = CodeRepository(tmp_path, dict(repo=repo.name, version=commit, scope=['src/']), qualification='Fixture')
    vectors = CandidateIndex(index).embed(Keywords())
    server = create_server(index, code=code, embedder=Keywords(), vectors=vectors)
    assert set(tools(server)) == {'search', 'resolve', 'code_search', 'code_read'}
    hybrid, filtered, found, read = call(
        server,
        ('search', dict(query='oil', mode='hybrid', limit=2)),
        ('search', dict(query='oil', mode='hybrid', source='glass')),
        ('code_search', dict(query='TRIM_WICK')),
        ('code_read', dict(path='src/lamp.py', first=1, last=1)),
    )
    assert [e['locator']['source'] for e in hybrid.structured_content['evidence']] == ['oil', 'glass']
    assert [e['locator']['source'] for e in filtered.structured_content['evidence']] == ['glass']
    assert found.structured_content['evidence'][0]['locator']['path'] == 'src/lamp.py'
    assert 'trim_wick' in read.structured_content['evidence'][0]['excerpt']
    with pytest.raises(MimiRAGError):
        create_server(index, embedder=Keywords())


def test_command_line_serves_over_stdio(index, tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(index.manifest))
    command = StdioServerParameters(
        command=sys.executable,
        args=['-m', 'mimirag.server', '--manifest', str(manifest), '--index', str(index.path), '--root', str(tmp_path)],
    )
    (found,) = call(command, ('search', dict(query='font')))
    assert found.structured_content['evidence'][0]['locator']['source'] == 'oil'


class Admission:
    def prepare(self, manifest, previous):
        return [], dict(round=1)

    def before_publish(self, manifest):
        pass

    def state(self, manifest, metadata, indexed):
        return {}, []


def test_command_line_refuses_index_built_with_admission(tmp_path, capsys):
    (tmp_path / 'guide.txt').write_text('Trim the wick.\n')
    manifest = dict(documents=[source(tmp_path, 'guide.txt')])
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    Index(tmp_path / 'index.sqlite', manifest, root=tmp_path, admission=Admission()).build()
    with pytest.raises(SystemExit):
        main(
            [
                '--manifest',
                str(tmp_path / 'manifest.json'),
                '--index',
                str(tmp_path / 'index.sqlite'),
                '--root',
                str(tmp_path),
            ]
        )
    assert 'create_server' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(['--manifest', str(tmp_path / 'manifest.json'), '--index', str(tmp_path / 'absent.sqlite')])
    assert 'build it first' in capsys.readouterr().err


@pytest.mark.parametrize('mode', ['lexical', 'hybrid'])
def test_compact_search_round_trip(index, mode):
    embedder = Keywords()
    server = create_server(index, embedder=embedder, vectors=CandidateIndex(index).embed(embedder))
    full, compact = call(
        server, ('search', dict(query='oil', mode=mode)), ('search', dict(query='oil', mode=mode, compact=True))
    )
    a, b = full.structured_content, compact.structured_content
    assert b['format'] == 'compact-v1'
    assert [{**e, **b['sources'][e['source']]} for e in b['evidence']] == a['evidence']
    (resolved,) = call(server, ('resolve', dict(locator=b['evidence'][0]['locator'])))
    assert not resolved.is_error


def test_candidate_search_option_exposes_only_budgeted_searches(index, tmp_path, git_repo):
    embedder = Keywords()
    vectors = CandidateIndex(index).embed(embedder)

    def serve(**values):
        option = CandidateSearch(hybrid_description='Fused search.', lexical_description='Keyword search.', **values)
        return create_server(index, embedder=embedder, vectors=vectors, candidate_search=option)

    def sources(result):
        assert not result.is_error
        assert result.structured_content['format'] == 'compact-v1'
        return [e['locator']['source'] for e in result.structured_content['evidence']]

    server = serve()
    listed = tools(server)
    assert set(listed) == {'search', 'search_lexical', 'resolve'}
    assert listed['search'].description == 'Fused search.'
    assert listed['search_lexical'].description == 'Keyword search.'
    for name in ('search', 'search_lexical'):
        assert set(listed[name].input_schema['properties']) == {'query'}
        assert listed[name].annotations.read_only_hint

    # The routes rank differently: BM25 puts glass first for 'oil glass', fusion oil.
    fused, keyword, lantern, moded = call(
        server,
        ('search', dict(query='oil glass')),
        ('search_lexical', dict(query='oil glass')),
        ('search', dict(query='lantern')),
        ('search', dict(query='oil glass', mode='lexical')),
    )
    assert sources(fused) == ['oil', 'glass']
    assert sources(keyword) == ['glass', 'oil']
    assert sources(lantern) == ['glass', 'oil']
    # The schema has only `query`; an undeclared argument cannot switch the route.
    assert moded.structured_content == fused.structured_content
    # The dense weight reaches the fused route only: all weight on dense puts oil first for 'lantern'.
    weighted, weighted_keyword = call(
        serve(dense_weight=1.0), ('search', dict(query='lantern')), ('search_lexical', dict(query='lantern'))
    )
    assert sources(weighted) == ['oil', 'glass']
    assert sources(weighted_keyword) == ['glass']
    (capped,) = call(serve(max_items=1), ('search', dict(query='oil glass')))
    assert sources(capped) == ['oil']
    (resolved,) = call(server, ('resolve', dict(locator=fused.structured_content['evidence'][0]['locator'])))
    assert not resolved.is_error

    option = CandidateSearch(hybrid_description='a', lexical_description='b')
    repo, commit = git_repo({'src/lamp.py': 'x = 1\n'})
    code = CodeRepository(tmp_path, dict(repo=repo.name, version=commit, scope=['src/']), qualification='Fixture')
    for kwargs in (dict(), dict(embedder=embedder, vectors=vectors, code=code)):
        with pytest.raises(MimiRAGError, match='Candidate search'):
            create_server(index, candidate_search=option, **kwargs)
    invalid = [
        dict(hybrid_description=' '),
        dict(dense_weight=1.5),
        dict(dense_weight=float('nan')),
        dict(dense_weight=True),
        dict(body_cap=0),
        dict(overhead_cap=True),
        dict(max_items=2.0),
    ]
    for values in invalid:
        with pytest.raises(MimiRAGError):
            CandidateSearch(**{**dict(hybrid_description='a', lexical_description='b'), **values})
