import pytest

from mimirag.errors import MimiRAGError
from mimirag.evaluation import convex, rrf


def test_rrf_shared_disjoint_and_ties():
    assert rrf([['b', 'a'], ['a', 'c']], constant=1) == [('a', 1 / 3 + 1 / 2), ('b', 1 / 2), ('c', 1 / 3)]
    assert rrf([['b'], ['a']], constant=60)[0][0] == 'a'
    assert rrf([[], []], constant=60) == []


def test_weighted_rrf_matches_declared_formula_and_default():
    lexical, dense = ['a', 'b', 'c'], ['c', 'd', 'a']
    fused = dict(rrf([lexical, dense], constant=60, weights=[0.25, 0.75]))
    assert fused == {'a': 0.25 / 61 + 0.75 / 63, 'b': 0.25 / 62, 'c': 0.25 / 63 + 0.75 / 61, 'd': 0.75 / 62}
    assert [n for n, _ in rrf([lexical, dense], constant=60, weights=[0.25, 0.75])] == ['c', 'a', 'd', 'b']
    assert rrf([lexical, dense], constant=60, weights=[1, 1]) == rrf([lexical, dense], constant=60)
    # Equal weights rank as unweighted RRF; ties still break by node ID.
    assert [n for n, _ in rrf([['b'], ['a']], constant=60, weights=[0.5, 0.5])] == ['a', 'b']
    # A zero-weight channel keeps its candidates in the union at zero.
    assert rrf([['a'], ['b']], constant=60, weights=[0, 1]) == [('b', 1 / 61), ('a', 0.0)]


def test_convex_normalizes_each_channel_and_keeps_union():
    left = [('a', 4.0), ('b', 2.0)]
    right = [('b', 0.8), ('c', 0.4)]
    assert convex(left, right, weight=0.5) == [('a', 0.5), ('b', 0.5), ('c', 0.0)]
    assert convex(left, right, weight=0)[0] == ('a', 1.0)
    assert convex(left, right, weight=1)[0] == ('b', 1.0)
    assert convex([('b', 9), ('a', 9)], [], weight=0.5) == [('a', 0.5), ('b', 0.5)]
    assert convex([], [], weight=0.5) == []
    assert convex([('a', 1e308), ('b', -1e308)], [], weight=0) == [('a', 1.0), ('b', 0.0)]


@pytest.mark.parametrize('constant', [0, -1, float('nan'), float('inf')])
def test_invalid_rrf_constant(constant):
    with pytest.raises(MimiRAGError):
        rrf([], constant=constant)


@pytest.mark.parametrize('weights', [[1], [1, 1, 1], [-0.1, 1], [float('nan'), 1], [float('inf'), 1], [0, 0]])
def test_invalid_rrf_weights(weights):
    with pytest.raises(MimiRAGError, match='weight'):
        rrf([['a'], ['b']], constant=60, weights=weights)


@pytest.mark.parametrize('weight', [-0.1, 1.1, float('nan')])
def test_invalid_weight(weight):
    with pytest.raises(MimiRAGError):
        convex([], [], weight=weight)


def test_invalid_candidates():
    with pytest.raises(MimiRAGError, match='Duplicate'):
        rrf([['a', 'a']], constant=60)
    with pytest.raises(MimiRAGError, match='Duplicate'):
        convex([('a', 1), ('a', 2)], [], weight=0.5)
    with pytest.raises(MimiRAGError, match='finite'):
        convex([], [('a', float('inf'))], weight=0.5)
