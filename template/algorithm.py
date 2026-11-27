"""
NNS Competition – Algorithm Template (filtered ANN)
====================================================
Implement your filtered nearest neighbor search algorithm by filling in the
three methods below.  Do not rename the class or the methods.

Interface contract
------------------
fit(train, train_labels, **index_params)
    Receives all training vectors as a float32 NumPy array of shape
    (n_train, dim), their labels as a boolean scipy.sparse.csr_matrix of
    shape (n_train, n_labels) -- train_labels[i, l] is True iff point i has
    label l -- plus any keyword arguments declared under index_params in
    your scenarios.yaml.
    Build your index here.  Return value is ignored.
    A fresh Algorithm() instance is created for every scenario, so
    state never leaks between scenarios.

query(query, filter, k, **query_params)
    Receives a SINGLE query vector as a float32 NumPy array of shape
    (dim,), its filter as an int32 NumPy array with one or two label ids
    (sorted, to be interpreted in AND), and the number of neighbors k to
    retrieve.
    Must return a 1-D integer array of length k with the indices (into the
    training set) of the k nearest neighbors AMONG THE POINTS THAT HAVE ALL
    THE LABELS IN `filter`, in any order.  A returned point that does not
    satisfy the filter counts as an error.
    Called once per query; wall-clock time is measured individually.

get_n_distances() -> int
    Returns the CUMULATIVE number of distance computations performed
    since this instance was created.  The harness calls this
    after all queries have finished.
    You are responsible for incrementing an internal counter inside query().

Rules
-----
* No index construction is allowed inside query().
* No I/O, network access, or subprocess calls during either phase.
"""

import numpy as np
import scipy.sparse as sp


class Algorithm:

    def __init__(self):
        self._n_distances = 0   # cumulative distance counter – update in query()

    def fit(self, train: np.ndarray, train_labels: sp.csr_matrix,
            **index_params) -> None:
        """
        Build your index over the training vectors and their labels.

        Parameters
        ----------
        train         : np.ndarray, shape (n_train, dim), dtype float32
        train_labels  : scipy.sparse.csr_matrix, shape (n_train, n_labels),
                        dtype bool
        **index_params: arbitrary kwargs from scenarios.yaml -> index_params
                        e.g. ef_construction=200, M=32
        """
        # ---- YOUR CODE HERE ----
        # Exact pre-filtering baseline: store the data and an inverted index
        # (column j of the CSC matrix lists the points that have label j).
        self._train = train
        self._postings = train_labels.tocsc()
        self._postings.sort_indices()

    def query(self, query: np.ndarray, filter: np.ndarray, k: int,
              **query_params) -> np.ndarray:
        """
        Return the k nearest neighbors of a single query vector among the
        points satisfying the filter.

        Parameters
        ----------
        query         : np.ndarray, shape (dim,), dtype float32
        filter        : np.ndarray, shape (1,) or (2,), dtype int32
                        label ids, to be interpreted in AND
        k             : int -- number of neighbors to retrieve
        **query_params: arbitrary kwargs from scenarios.yaml -> query_params
                        e.g. ef_search=50

        Returns
        -------
        neighbors : np.ndarray, shape (k,), dtype int32
        """
        # ---- YOUR CODE HERE ----
        # Exact pre-filtering baseline: intersect the posting lists of the
        # filter labels, then compute the distance to every candidate.
        cand = self._postings[:, filter[0]].indices
        for label in filter[1:]:
            cand = np.intersect1d(cand, self._postings[:, label].indices,
                                  assume_unique=True)
        diffs = self._train[cand] - query
        dists = np.einsum("ij,ij->i", diffs, diffs)
        self._n_distances += len(cand)   # one distance per candidate
        return cand[np.argpartition(dists, k - 1)[:k]].astype(np.int32)

    def get_n_distances(self) -> int:
        """
        Return the total number of distance computations performed so far.
        The harness calls this after all queries have finished.
        """
        # ---- YOUR CODE HERE ----
        return self._n_distances
