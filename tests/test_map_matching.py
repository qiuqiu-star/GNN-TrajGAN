import networkx as nx
from pyproj import Transformer
from shapely.geometry import LineString

from gnn_trajgan.data.map_matching import HMMMapMatcher


def test_map_matcher_follows_simple_directed_chain():
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    coordinates = [transformer.transform(lon, 0.0) for lon in [0.0, 0.001, 0.002]]
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:3857"
    for index, (x, y) in enumerate(coordinates):
        graph.add_node(index, x=x, y=y)
    for index in [0, 1]:
        geometry = LineString([coordinates[index], coordinates[index + 1]])
        graph.add_edge(index, index + 1, key=0, length=geometry.length, geometry=geometry)
    matcher = HMMMapMatcher(graph, candidate_k=2, search_radius_m=50, sigma_z=10, beta=30)
    matched = matcher.match([0.0002, 0.0012, 0.0018], [0.0, 0.0, 0.0])
    assert matched[0][:2] == (0, 1)
    assert matched[-1][:2] == (1, 2)
