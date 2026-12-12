"""Validate candidate records with the numerical oracle and optional PyRigi checks."""

from src.oracle import certificate_valid, is_redundant, rigidity_rank


def _checked_edges(values, num_nodes, name):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name}: expected a list of edges")
    edges = []
    for edge in values:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            raise ValueError(f"{name}: expected endpoint pairs")
        u, v = edge
        if type(u) is not int or type(v) is not int or not 0 <= u < v < num_nodes:
            raise ValueError(f"{name}: edges must have integer endpoints 0 <= u < v < n")
        edges.append((u, v))
    if edges != sorted(edges) or len(edges) != len(set(edges)):
        raise ValueError(f"{name}: edges must be sorted and unique")
    return edges


def _exact_rank(graph_type, num_nodes, edges):
    if not edges:
        return 0
    graph = graph_type()
    graph.add_vertices(list(range(num_nodes)))
    graph.add_edges(edges)
    return graph.spanning_kl_sparse_subgraph(2, 3).number_of_edges()


def validate_truss_record(record, use_pyrigi=True, check_minimality=True):
    """Check one record, including dependent bases and nonexhaustive certificates.

    All stored certificates include the candidate. PyRigi uses combinatorial
    2D sparsity; the existing oracle uses numerical matrix ranks.
    """
    n = record["num_nodes"]
    if type(n) is not int or n < 2:
        raise ValueError("num_nodes must be an integer of at least two")
    edges = _checked_edges(record["edges"], n, "edges")
    candidate = _checked_edges([record["candidate_edge"]], n, "candidate_edge")[0]
    if candidate in edges:
        raise ValueError("Candidate must be absent from the base")
    label = record["label"]
    if type(label) is not int or label not in (0, 1):
        raise ValueError("Label must be 0 or 1")

    rank = rigidity_rank(n, edges)
    augmented_rank = rigidity_rank(n, edges + [candidate])
    if label != int(is_redundant(n, edges, candidate)):
        raise ValueError("Label disagrees with the numerical oracle")
    dependent = rank < len(edges)
    if "base_dependent" in record and record["base_dependent"] != dependent:
        raise ValueError("base_dependent disagrees with the base rank")

    primary = record.get("circuit_edges")
    certificates = record.get("certificates") or ([primary] if primary else [])
    if not isinstance(certificates, list):
        raise ValueError("certificates must be a list or null")
    if label == 0 and (primary or certificates):
        raise ValueError("Independent candidates must not carry certificates")
    if label == 1 and not certificates:
        raise ValueError("Redundant candidates require a certificate")
    if label == 1 and not primary:
        raise ValueError("Redundant candidates require circuit_edges for the data loader")

    edge_index = {edge: i for i, edge in enumerate(edges)}
    checked = []
    for values in certificates:
        cert = _checked_edges(values, n, "certificate")
        if candidate not in cert or not set(cert) <= set(edges) | {candidate}:
            raise ValueError("Certificate must contain the candidate and only available edges")
        if cert in checked:
            raise ValueError("Duplicate certificates")
        selected = [edge_index[edge] for edge in cert if edge != candidate]
        if not certificate_valid(n, edges, candidate, selected):
            raise ValueError("Certificate does not prove redundancy")
        if check_minimality:
            support = [edges[i] for i in selected]
            if rigidity_rank(n, support) != len(support):
                raise ValueError("Certificate support is dependent before adding the candidate")
            for drop in selected:
                if certificate_valid(n, edges, candidate, [i for i in selected if i != drop]):
                    raise ValueError("Certificate is not minimal")
        checked.append(cert)
    if primary:
        primary = _checked_edges(primary, n, "circuit_edges")
        if primary not in checked:
            raise ValueError("circuit_edges must be one of the stored certificates")

    if "damaged" in record:
        damaged = _checked_edges(record["damaged"], n, "damaged")
        if set(damaged) & set(edges):
            raise ValueError("A claimed damaged member is present in the base")
        if "source_members" in record:
            source = _checked_edges(record["source_members"], n, "source_members")
            if set(source) != set(edges) | set(damaged):
                raise ValueError("Source members do not equal kept plus damaged members")

    result = {
        "rank_numerical": rank, "augmented_rank_numerical": augmented_rank,
        "base_independent": not dependent, "certificate_count": len(checked),
        "pyrigi_checked": False,
    }
    if use_pyrigi:
        from pyrigi import Graph

        exact_rank = _exact_rank(Graph, n, edges)
        exact_augmented = _exact_rank(Graph, n, edges + [candidate])
        if (rank, augmented_rank) != (exact_rank, exact_augmented):
            raise ValueError("Numerical ranks disagree with PyRigi")
        if label != int(exact_rank == exact_augmented):
            raise ValueError("Label disagrees with PyRigi")
        for cert in checked:
            if check_minimality:
                # Check only incident vertices; outside isolates are not circuit vertices.
                if not Graph(cert).is_Rd_circuit(dim=2):
                    raise ValueError("Certificate is not a PyRigi rigidity circuit")
            else:
                support = [edge for edge in cert if edge != candidate]
                if _exact_rank(Graph, n, support) != _exact_rank(Graph, n, cert):
                    raise ValueError("Certificate does not prove redundancy in PyRigi")
        result.update(pyrigi_checked=True, rank_exact=exact_rank,
                      augmented_rank_exact=exact_augmented)
    return result
