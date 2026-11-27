"""
Reference competitor: FAISS IVF with selectivity-based strategy switching
=========================================================================

Organizer baseline for the filtered-ANN edition of the competition, ported
from the FAISS baseline of the NeurIPS'23 Big-ANN "filter" track
(big-ann-benchmarks, neurips23/filter/faiss).  It uses faiss, so it is a
reference point only and would not be an admissible submission.

Strategy, decided per query from the filter alone:

* Compute |P_F| (the number of points satisfying the filter) exactly, using
  an inverted index (label -> sorted posting list) and, for frequent labels,
  precomputed packed bitmaps.
* If |P_F| < `threshold`: exact pre-filtering.  Materialize P_F and scan it
  with brute force.
* Otherwise: search an IndexIVFFlat restricted to P_F through an
  IDSelectorBitmap.  The number of probed lists grows as the filter gets more
  selective, since matching points become sparser in each list:

      nprobe = min(nprobe_max, nlist, ceil(nprobe_base * (N / |P_F|) ** alpha))

  If the probed lists contain fewer than k matching points, nprobe is
  doubled until k results are found.

Parameters (scenarios.yaml)
---------------------------
index_params:
  nlist         number of IVF lists (default: 4 * sqrt(N), rounded)
  threshold     |P_F| below which brute force is used (default: 20000)
  train_size    number of points used to train k-means (default: 50 * nlist)
query_params:
  nprobe_base   nprobe for an unfiltered query (default: 16)
  alpha         exponent of the selectivity correction (default: 0.5)
  nprobe_max    hard cap on nprobe (default: nlist)
"""

import math

import faiss
import numpy as np
import scipy.sparse as sp

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount(bitmap: np.ndarray) -> int:
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return int(np.bitwise_count(bitmap).sum(dtype=np.int64))
    return int(_POPCOUNT[bitmap].sum(dtype=np.int64))


def _test_bits(bitmap: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Boolean mask telling which `ids` are set in the little-endian `bitmap`."""
    return ((bitmap[ids >> 3] >> (ids & 7).astype(np.uint8)) & 1).astype(bool)


class Algorithm:

    BRUTE_FORCE_CHUNK = 8192  # rows gathered at a time during brute force

    def __init__(self):
        self._n_distances = 0

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------
    def fit(self, train: np.ndarray, train_labels: sp.csr_matrix,
            **index_params) -> None:
        n, d = train.shape
        self._n = n
        self._data = np.ascontiguousarray(train, dtype=np.float32)
        self._threshold = int(index_params.get("threshold", 20000))

        # Inverted index: label -> sorted ids of the points carrying it.
        csc = sp.csc_matrix(train_labels)
        csc.sort_indices()
        self._post_indptr = csc.indptr.astype(np.int64)
        self._post_indices = csc.indices.astype(np.int64)
        freq = np.diff(self._post_indptr)

        # Packed bitmaps (faiss IDSelectorBitmap layout: bit i of the set is
        # bit (i & 7) of byte (i >> 3)) for every label frequent enough to
        # possibly take the IVF path.  The total number of such labels is at
        # most nnz / threshold, so the memory stays bounded.
        self._bitmaps = {}
        mask = np.zeros(n, dtype=bool)
        for label in np.flatnonzero(freq >= self._threshold):
            ids = self._postings(int(label))
            mask[ids] = True
            self._bitmaps[int(label)] = np.packbits(mask, bitorder="little")
            mask[ids] = False

        # IVF index.
        nlist = int(index_params.get("nlist", max(1, round(4 * math.sqrt(n)))))
        train_size = min(n, int(index_params.get("train_size", 50 * nlist)))
        self._nlist = nlist
        quantizer = faiss.IndexFlatL2(d)
        self._index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
        rng = np.random.default_rng(1234)
        sample = self._data[np.sort(rng.choice(n, train_size, replace=False))]
        self._index.train(sample)
        del sample
        self._index.add(self._data)

        # Build may use all cores; queries are timed single-threaded.
        faiss.omp_set_num_threads(1)
        faiss.cvar.indexIVF_stats.reset()

    def _postings(self, label: int) -> np.ndarray:
        return self._post_indices[self._post_indptr[label]:self._post_indptr[label + 1]]

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def query(self, query: np.ndarray, filter: np.ndarray, k: int,
              **query_params) -> np.ndarray:
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        labels = sorted({int(l) for l in filter},
                        key=lambda l: self._post_indptr[l + 1] - self._post_indptr[l])

        # Resolve the filter into either an explicit candidate list (small
        # P_F) or a packed bitmap (large P_F).
        cand, bitmap, count = None, None, 0
        rare = labels[0]
        if rare not in self._bitmaps:
            # The rarest label is below the threshold: so is P_F.
            cand = self._postings(rare)
            for other in labels[1:]:
                if other in self._bitmaps:
                    cand = cand[_test_bits(self._bitmaps[other], cand)]
                else:
                    cand = np.intersect1d(cand, self._postings(other),
                                          assume_unique=True)
        else:
            # All labels are frequent: combine their bitmaps.
            bitmap = self._bitmaps[labels[0]]
            for other in labels[1:]:
                bitmap = np.bitwise_and(bitmap, self._bitmaps[other])
            count = _popcount(bitmap)
            if count < self._threshold:
                cand = np.flatnonzero(
                    np.unpackbits(bitmap, count=self._n, bitorder="little"))
                bitmap = None

        if cand is not None:
            return self._brute_force(q, cand, k)
        return self._ivf_search(q, bitmap, count, k, query_params)

    def _brute_force(self, q: np.ndarray, cand: np.ndarray, k: int) -> np.ndarray:
        self._n_distances += len(cand)
        best_d = np.empty(0, dtype=np.float32)
        best_i = np.empty(0, dtype=np.int64)
        for start in range(0, len(cand), self.BRUTE_FORCE_CHUNK):
            ids = cand[start:start + self.BRUTE_FORCE_CHUNK]
            dist, pos = faiss.knn(q, self._data[ids], min(k, len(ids)))
            best_d = np.concatenate([best_d, dist[0]])
            best_i = np.concatenate([best_i, ids[pos[0]]])
            if len(best_d) > k:
                keep = np.argpartition(best_d, k - 1)[:k]
                best_d, best_i = best_d[keep], best_i[keep]
        return best_i

    def _ivf_search(self, q: np.ndarray, bitmap: np.ndarray, count: int, k: int,
                    query_params: dict) -> np.ndarray:
        nprobe_base = float(query_params.get("nprobe_base", 16))
        alpha = float(query_params.get("alpha", 0.5))
        nprobe_max = min(self._nlist, int(query_params.get("nprobe_max", self._nlist)))

        selectivity = count / self._n
        nprobe = math.ceil(nprobe_base * selectivity ** (-alpha))
        nprobe = max(1, min(nprobe, nprobe_max))

        selector = faiss.IDSelectorBitmap(self._n, faiss.swig_ptr(bitmap))
        while True:
            params = faiss.SearchParametersIVF(sel=selector, nprobe=nprobe)
            _, ids = self._index.search(q, k, params=params)
            self._n_distances += self._nlist  # coarse quantizer
            ids = ids[0]
            if ids[-1] != -1 or nprobe >= self._nlist:
                break
            nprobe = min(2 * nprobe, self._nlist)
        if ids[-1] == -1:
            # Cannot happen when |P_F| >= k, since all lists were probed.
            raise RuntimeError("fewer than k points satisfy the filter")
        return ids

    def get_n_distances(self) -> int:
        return self._n_distances + int(faiss.cvar.indexIVF_stats.ndis)
