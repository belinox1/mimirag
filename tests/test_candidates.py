import json

from helpers import source
import pytest

from mimirag.candidates import CandidateIndex
from mimirag.errors import MimiRAGError
from mimirag.index import Index


@pytest.fixture
def many_candidates(tmp_path):
    documents = []
    for number in range(105):
        name = f'guide{number:03}.txt'
        (tmp_path / name).write_text(f'Lantern maintenance entry {number}.\n')
        documents.append(source(tmp_path, name))
    index = Index(tmp_path / 'index.sqlite', dict(documents=documents), root=tmp_path)
    index.build()
    return CandidateIndex(index)


def test_candidate_depth_scores_and_resolvable_full_text(many_candidates):
    candidate = many_candidates
    inventory = candidate.inventory()
    assert len(inventory['items']) == 105
    assert len(candidate.lexical('lantern', limit=25)['ranking']) == 25
    ranking = candidate.lexical('lantern', limit=100)
    assert len(ranking['ranking']) == 100
    assert all(score > 0 for _, score in ranking['ranking'])
    ids = [key for key, _ in ranking['ranking']]
    packet = candidate.render(ids, identity=ranking['identity'])
    assert len(packet['evidence']) == 100
    for item in packet['evidence']:
        resolved = candidate.index.resolve(item['locator'])
        assert resolved['evidence'][0]['excerpt'] == item['excerpt']
    assert candidate.lexical('missingword')['ranking'] == []
    assert candidate.render([], identity=inventory['identity'])['evidence'] == []
    for limit in (0, 101, True, 1.5):
        with pytest.raises(MimiRAGError):
            candidate.lexical('lantern', limit=limit)
    for selection in ([ids[0], ids[0]], ['unknown']):
        with pytest.raises(MimiRAGError):
            candidate.render(selection, identity=inventory['identity'])


def test_dense_invalid_vectors_and_stable_ties(many_candidates):
    candidate = many_candidates
    inventory = candidate.inventory()
    ids = list(inventory['items'])
    vectors = {key: [1.0, 0.0] for key in ids}
    result = candidate.dense([1.0, 0.0], vectors, identity=inventory['identity'])
    assert [key for key, _ in result['ranking']] == sorted(ids)[:100]
    for invalid in ([], [0, 0], [float('nan'), 0], [float('inf'), 0], [1], ['one', 0], [True, 0]):
        with pytest.raises(MimiRAGError):
            candidate.dense(
                [1.0, 0.0], dict(vectors, **{ids[0]: invalid}), identity=inventory['identity'], source='absent'
            )
    assert candidate.dense([1.0, 0.0], vectors, identity=inventory['identity'], source='absent')['ranking'] == []


@pytest.mark.parametrize('method', ['lexical', 'dense'])
@pytest.mark.parametrize('initially_excluded', [False, True])
def test_admission_transition_during_ranking_is_refused(tmp_path, monkeypatch, method, initially_excluded):
    (tmp_path / 'guide.txt').write_text('Lantern maintenance.\n')

    class Admission:
        excluded = False

        def prepare(self, manifest, previous):
            return [], None

        def before_publish(self, manifest):
            pass

        def state(self, manifest, metadata, indexed):
            return ({'guide': None} if self.excluded else {}), []

    admission = Admission()
    admission.excluded = initially_excluded
    index = Index(
        tmp_path / 'index.sqlite', dict(documents=[source(tmp_path, 'guide.txt')]), root=tmp_path, admission=admission
    )
    index.build()
    candidate = CandidateIndex(index)
    original = candidate.inventory
    inventory = original()
    vectors = {key: [1.0, 0.0] for key in inventory['items']}
    calls = 0

    def transition(**filters):
        nonlocal calls
        result = original(**filters)
        calls += 1
        if calls == 1:
            admission.excluded = not initially_excluded
        return result

    monkeypatch.setattr(candidate, 'inventory', transition)

    def rank():
        if method == 'lexical':
            return candidate.lexical('lantern')
        return candidate.dense([1.0, 0.0], vectors, identity=inventory['identity'])

    with pytest.raises(MimiRAGError, match='Inventory changed'):
        rank()
    with pytest.raises(MimiRAGError):
        candidate.render(list(vectors), identity=inventory['identity'])


def test_candidates_default_filters_and_full_packet(tmp_path):
    path = tmp_path / 'guide.txt'
    path.write_text('The lantern needs oil.\n')
    index = Index(tmp_path / 'index.sqlite', dict(documents=[source(tmp_path, 'guide.txt')]), root=tmp_path)
    index.build()
    candidates = CandidateIndex(index)
    inventory = candidates.inventory()
    ranking = candidates.lexical('lantern')
    ids = [key for key, _ in ranking['ranking']]
    assert ids == list(inventory['items'])
    packet = candidates.render(ids, identity=ranking['identity'])
    assert packet['evidence'][0]['excerpt'] == path.read_text().strip()
    assert not packet['evidence'][0]['truncated']
    assert candidates.lexical('lantern', source='absent')['ranking'] == []
    with pytest.raises(MimiRAGError):
        candidates.inventory(unknown='value')
    with pytest.raises(MimiRAGError):
        candidates.render(ids, identity='stale')


def test_dense_filters_before_selection_and_rejects_changed_source(tmp_path):
    for name in ('one.txt', 'two.txt'):
        (tmp_path / name).write_text('Lantern ' + name)
    manifest = dict(documents=[source(tmp_path, name) for name in ('one.txt', 'two.txt')])
    index = Index(tmp_path / 'index.sqlite', manifest, root=tmp_path)
    index.build()
    candidate = CandidateIndex(index)
    inventory = candidate.inventory()
    ids = list(inventory['items'])
    vectors = {ids[0]: [1.0, 0.0], ids[1]: [0.0, 1.0]}
    selected = candidate.dense([1.0, 0.0], vectors, identity=inventory['identity'], source='two', limit=1)
    assert selected['ranking'][0][0] == ids[1]
    with pytest.raises(MimiRAGError):
        candidate.dense([1.0, 0.0], {ids[0]: [1.0, 0.0]}, identity=inventory['identity'])
    (tmp_path / 'one.txt').write_text('Changed source evidence')
    with pytest.raises(MimiRAGError):
        candidate.render(ids, identity=inventory['identity'])


class Axis:
    """Toy embedder: one dimension per keyword, so rankings are predictable."""

    def __init__(self):
        self.queries = []

    def embed(self, text, *, query=False):
        if query:
            self.queries.append(text)
        return [float(text.lower().count(word)) for word in ('oil', 'glass', 'lantern')] + [0.1]


@pytest.fixture
def lamp(tmp_path):
    texts = {
        'oil.txt': 'Pour fresh oil into the font.',
        'glass.txt': 'Polish the glass weekly.',
        'lantern.txt': 'The lantern burns oil behind glass.',
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text + '\n')
    index = Index(tmp_path / 'index.sqlite', dict(documents=[source(tmp_path, n) for n in texts]), root=tmp_path)
    index.build()
    return CandidateIndex(index)


def test_hybrid_fuses_lexical_and_dense_into_resolvable_packet(lamp):
    embedder = Axis()
    vectors = lamp.embed(embedder)
    identity = lamp.inventory()['identity']
    packet = lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity=identity)
    sources = [item['locator']['source'] for item in packet['evidence']]
    # Only dense retrieves the glass passage; fusion keeps it after both lexical matches.
    assert set(sources[:2]) == {'oil', 'lantern'}
    assert sources[2] == 'glass'
    assert embedder.queries == ['oil']
    for item in packet['evidence']:
        assert lamp.index.resolve(item['locator'])['evidence'][0]['excerpt'] == item['excerpt']
    assert len(lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity=identity, limit=1)['evidence']) == 1
    filtered = lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity=identity, source='glass')
    assert [item['locator']['source'] for item in filtered['evidence']] == ['glass']


def test_weighted_hybrid_gives_dense_its_weight(lamp):
    embedder = Axis()
    inventory = lamp.inventory()
    identity = inventory['identity']
    key = {item['locator']['source']: key for key, item in inventory['items'].items()}
    vectors = lamp.embed(embedder)
    # Make the channels disagree: lexical ranks oil before lantern, dense lantern before oil.
    vectors[key['lantern']] = [1.0, 0.0, 0.0, 0.1]
    vectors[key['oil']] = [1.0, 1.0, 1.0, 0.1]
    assert [k for k, _ in lamp.lexical('oil')['ranking']] == [key['oil'], key['lantern']]

    def sources(**weight):
        packet = lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity=identity, **weight)
        return [item['locator']['source'] for item in packet['evidence']]

    assert sources(dense_weight=0.75) == ['lantern', 'oil', 'glass']
    assert sources(dense_weight=0.25) == ['oil', 'lantern', 'glass']
    # Equal weights tie oil and lantern; the tie breaks by node ID, as unweighted RRF does.
    assert sources() == sources(dense_weight=0.5)
    for weight in (-0.1, 1.1, float('nan')):
        with pytest.raises(MimiRAGError, match='Dense weight'):
            lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity=identity, dense_weight=weight)


def test_hybrid_refuses_stale_or_mismatched_vectors(lamp):
    embedder = Axis()
    vectors = lamp.embed(embedder)
    identity = lamp.inventory()['identity']
    with pytest.raises(MimiRAGError):
        lamp.hybrid('oil', embedder=embedder, vectors=dict(list(vectors.items())[1:]), identity=identity)
    with pytest.raises(MimiRAGError):
        lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity='stale')
    for limit in (0, 101, True):
        with pytest.raises(MimiRAGError):
            lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity=identity, limit=limit)
    (lamp.index.root / 'oil.txt').write_text('Changed.\n')
    with pytest.raises(MimiRAGError):
        lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity=identity)


def test_compact_render_keeps_citations_and_default(many_candidates):
    candidate = many_candidates
    inventory = candidate.inventory()
    ids = list(inventory['items'])[:2]
    full = candidate.render(ids, identity=inventory['identity'])
    compact = candidate.render(ids, identity=inventory['identity'], compact=True)
    assert 'format' not in full
    for old, new in zip(full['evidence'], compact['evidence'], strict=True):
        assert {**new, **compact['sources'][new['source']]} == old
        assert candidate.index.resolve(new['locator'])['evidence'][0]['excerpt'] == new['excerpt']


def test_budgeted_packet_is_the_longest_fitting_prefix(many_candidates):
    candidate = many_candidates
    ranking = candidate.lexical('lantern', limit=100)
    identity = ranking['identity']
    ids = [key for key, _ in ranking['ranking']]
    excerpts = candidate.inventory()['items']
    size = {key: len(item['excerpt']) for key, item in excerpts.items()}

    packet = candidate.budgeted(ids, identity=identity)
    assert packet == candidate.render(ids[:10], identity=identity, compact=True)
    assert len(candidate.budgeted(ids, identity=identity, max_items=3)['evidence']) == 3

    three = sum(size[key] for key in ids[:3])
    assert len(candidate.budgeted(ids, identity=identity, body_cap=three)['evidence']) == 3
    assert len(candidate.budgeted(ids, identity=identity, body_cap=three - 1)['evidence']) == 2
    # A prefix, not a packing: an item that does not fit ends the packet even if a later one would fit.
    long, short = max(ids, key=lambda key: size[key]), min(ids, key=lambda key: size[key])
    assert size[long] > size[short]
    assert candidate.budgeted([long, short], identity=identity, body_cap=size[short])['evidence'] == []

    def overhead(selection):
        rendered = candidate.render(selection, identity=identity, compact=True)
        text = json.dumps(rendered, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
        return len(text) - sum(len(item['excerpt']) for item in rendered['evidence'])

    empty, one, two = overhead([]), overhead(ids[:1]), overhead(ids[:2])
    assert empty < one < two
    assert len(candidate.budgeted(ids[:2], identity=identity, overhead_cap=two)['evidence']) == 2
    assert len(candidate.budgeted(ids[:2], identity=identity, overhead_cap=two - 1)['evidence']) == 1
    assert candidate.budgeted(ids[:2], identity=identity, overhead_cap=empty)['evidence'] == []
    with pytest.raises(MimiRAGError, match='even when empty'):
        candidate.budgeted(ids, identity=identity, overhead_cap=empty - 1)
    for item in packet['evidence']:
        assert candidate.index.resolve(item['locator'])['evidence'][0]['excerpt'] == item['excerpt']
    for cap in (0, -1, True, 1.5):
        with pytest.raises(MimiRAGError, match='positive integers'):
            candidate.budgeted(ids, identity=identity, body_cap=cap)
    with pytest.raises(MimiRAGError):
        candidate.budgeted(ids, identity='stale')


def test_fusion_is_the_ranking_hybrid_renders(lamp):
    embedder = Axis()
    identity = lamp.inventory()['identity']
    vectors = lamp.embed(embedder)
    for weight in (None, 0.75):
        fused = lamp.fusion('oil', embedder=embedder, vectors=vectors, identity=identity, dense_weight=weight)
        ids = [key for key, _ in fused['ranking']]
        packet = lamp.hybrid('oil', embedder=embedder, vectors=vectors, identity=identity, dense_weight=weight)
        assert packet == lamp.render(ids[:10], identity=fused['identity'])
