#import "@preview/catppuccin:1.0.1": catppuccin, flavors
#import "@preview/polylux:0.4.0": *

#let flavor = flavors.latte
// or: #let flavor = flavors.mocha
#let palette = flavor.colors
#show: catppuccin.with(flavor)
#let accent1 = it => text(fill: palette.flamingo.rgb, it)
#let accent2 = it => text(fill: palette.mauve.rgb, it)

#let progress-bar = {
  toolbox.progress-ratio(ratio => {
    let r = 3pt
    rect(fill: palette.red.rgb, width: ratio * page.width, height: 2pt)
    place(horizon + left, dx: ratio*page.width -r, circle(fill: palette.red.rgb, radius: r))
  })
}

#set page(
  paper: "presentation-16-9",
  margin: 2cm,
  header: align(top, toolbox.full-width-block(progress-bar)),
  footer: align(bottom, toolbox.full-width-block(inset: 10pt, context {
    text(size: 15pt, align(right, counter(page).display("1", both: false)))
  }))
)
#set text(size: 22pt, font: "Lato")

#show image: it => align(center + horizon, it)

#slide[
  #set align(horizon)
  = Filtered Nearest Neighbors and where to find them

  Matteo Ceccarello

  28 November 2026

]

#show heading.where(level: 1): it => {
  align(center, it)
  h(1em)
}

// ---------------------------------------------------------------------------
// Recap of last year
// ---------------------------------------------------------------------------

#slide[
  = Recap: nearest neighbor search

  Set $S subset bb(R)^D$, parameter #accent1($k$), query #accent1($q in bb(R)^D$)

  Let $x_((1)), x_((2)), dots, x_((n))$ points of $S$ by increasing distance from $q$

  Find $op("knn")(q, S)$ s.t.
  $
  op("knn")(q, S) = { x in S : d(q, x) lt.eq d(q, x_((k)))}
  $

  #uncover(2)[
    Exact search is hopeless in high dimensions #sym.arrow.double we accept #accent1[approximate] answers, measured by #accent1[recall]
  ]
]

#slide[
  #image("imgs/phases.png")
]

#slide[
  = Hierarchical Navigable Small World Graphs @MalkovY20

  #only(1, image(width: 69%, "imgs/nsw.png"))
  #only(2, image(width: 69%, "imgs/hnsw.png"))
]

#slide[
  = IVF: Inverted File Index @JegouDS11

  #toolbox.side-by-side[
    == Index building

    #accent1[Cluster] the points into #accent1[`nlist`] clusters (usually with $k$-means)

    == Query

    Select the #accent1[`nprobe`] closest cluster centroids and compute the distance to all their points.
  ][
    #image(width: 100%, "imgs/ivf.png")
  ]
]

// #slide[
//   #set page(background: image(width: 100%, "imgs/cat.png"), footer: [], header: [])
//   =
// ]

// ---------------------------------------------------------------------------
// This year's problem
// ---------------------------------------------------------------------------

#slide[
  #show: it => align(horizon + center, it)

  = This year: #accent1[filtered] nearest neighbors

  #v(1em)

  _"Find the 100 products most similar to this picture..._

  #uncover(2)[_...that are #accent1[shoes] *and* #accent1[on sale]"_]
]

#slide[
  = Problem definition

  Points $P = {x_0, dots, x_(N-1)} subset bb(R)^D$, labels $cal(L) = {0, dots, L-1}$

  Each point has a (possibly empty) set of labels $ell(x_i) subset.eq cal(L)$

  #uncover("2-")[
    A query is a pair #accent1[$(q, F)$], with $q in bb(R)^D$ and $F subset.eq cal(L)$ made of #accent1[one or two] labels, in #accent1[AND]
    $
    P_F = {x in P : F subset.eq ell(x)}
    $
  ]

  #uncover("3-")[
    Goal: the #accent1[$k = 100$] nearest neighbors of $q$ #accent1[in $P_F$] (Euclidean distance)
  ]
]

#slide[
  #show: it => align(horizon, it)

  = Selectivity

  $
  op("sel")(F) = abs(P_F) / N
  $

  #v(1em)

  In the competition queries it ranges from #accent1[0.01%] to #accent1[50%] of the dataset

  #v(.5em)

  It is guaranteed that $abs(P_F) gt.eq k$
]

#slide[
  = Two simple strategies

  #set list(spacing: 1em)
  #toolbox.side-by-side(gutter: 2em)[
    == Post-filtering
    - Search the index #accent1[ignoring] the filter
    - Throw away points not satisfying $F$
    #uncover("2-")[
      #text(fill: palette.red.rgb)[#sym.crossmark] *Selective filters*: almost all candidates are discarded, recall collapses
    ]
  ][
    == Pre-filtering
    - Select $P_F$ via an inverted index
    - Linear scan over $P_F$
    #uncover("3-")[
      #text(fill: palette.red.rgb)[#sym.crossmark] *Broad filters*: almost a scan of the whole dataset
    ]
  ]
]

#slide[
  #show: it => align(horizon, it)

  = Why not just filter the graph?

  Removing from an HNSW graph the nodes that do not satisfy the filter can #accent1[disconnect] it: the greedy search gets stuck.

  #v(1em)

  Filter-aware indices exist: Filtered-DiskANN @GollapudiKSKBRLZ23, ACORN @PatelKGZ24, and the filtered track of the NeurIPS'23 BigANN competition @SimhadriA24
]

#slide[
  #show: content => align(horizon + center, content)

  Being #accent1[adaptive] to the #accent2[filter] of each query is \
  both a
  #accent1[challenge] and an #accent1[opportunity]

  #v(1em)
  #uncover(2)[
    #text(size: 18pt)[
      The choice of the strategy must be made #accent1[by the algorithm], #accent1[at query time]
    ]
  ]
]

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

#slide[
  = The data

  #set list(spacing: .9em)
  - #accent1[6] static datasets, between #accent1[500k] and #accent1[1.5M] points
  - Dimensionality from #accent1[200] to #accent1[3000]
  - Vocabulary of $L$ labels: from a few #accent1[hundreds] to tens of #accent1[thousands]
  - Few labels per point, #accent1[heavily skewed] frequencies: few very common labels, many rare ones
  - Filters: #accent1[one or two] labels in AND
  - Development queries are provided; competition queries are #accent1[different] (1000 per dataset), but come from the #accent1[same distribution]
]

#slide[
  = Format: HDF5

  #set text(size: 17pt)
  ```
  /train                  (float32, shape = [N, D])       # the points
  /train_labels/indptr    (int64,   shape = [N + 1])      # point labels (CSR)
  /train_labels/indices   (int32,   shape = [nnz_train])
  /test                   (float32, shape = [1000, D])    # query vectors
  /test_filters/indptr    (int64,   shape = [1001])       # query filters (CSR)
  /test_filters/indices   (int32,   shape = [nnz_test])
  /neighbors              (int64,   shape = [1000, K])    # filtered NN ids
  /distances              (float32, shape = [1000, K])    # filtered NN distances
  ```

  #set text(size: 20pt)
  Labels of point `i` are `indices[indptr[i]:indptr[i+1]]`, sorted and without repetitions
]

// ---------------------------------------------------------------------------
// Metrics and prizes
// ---------------------------------------------------------------------------

#slide[
  = Recall, with filters

  Returned points $tilde(x)_1, dots, tilde(x)_k$, true neighbors $x_((1)), dots, x_((k))$ #accent1[in $P_F$]

  $
  op("recall") = (lr(| {i in [1, k] : tilde(x)_i in P_F and d(q, tilde(x)_i) lt.eq d(q, x_((k)))}|)) / k
  $

  #v(1em)
  #align(center)[
    A returned point that #accent1[does not satisfy the filter] is an #accent1[error], even if it is very close to the query
  ]
]

#slide[
  = Are all queries equally difficult? @AumullerC21

  #toolbox.side-by-side[
    #image(width: 80%, "imgs/bimodal-recall.png")
  ][
    #show: it => align(horizon, it)
    #text(size: 18pt)[
      Distribution of recall values of 5000 queries for a single configuration of HNSW on the Glove dataset (100 dimensions).

      The average recall is 0.55

      #v(1em)
      With filters, difficulty also depends on #accent1[selectivity]: a good #accent1[average] recall can hide many #accent1[bad queries]
    ]
  ]
]

#slide[
  = Challenge prizes

  #set list(spacing: 1.5em)
  #item-by-item[
    - *Lucky Luke*: fastest getting average recall $gt.eq 0.95$
    - *Mary Poppins*: fastest at building the index used for average recall $gt.eq 0.95$
    - *Salvate il Soldato Ryan*: fastest guaranteeing that #accent1[at least 950 queries out of 1000] have recall $gt.eq 0.9$
  ]
]

// #slide[
//   = No query left behind

//   #show: it => align(horizon, it)

//   The number of queries below $0.9$ #accent1[fluctuates] across query sets drawn from the same distribution

//   #v(1em)

//   With 35--40 failing queries in development, expect roughly #accent1[$plus.minus 6$] in the competition (binomial standard deviation)

//   #v(1em)

//   #accent2[Hint]: aim for at most #accent1[$approx 35$] failing queries on the development set, not 49
// ]

#slide[
  = Scoring

  #toolbox.side-by-side(columns: (1fr, 2fr))[
    #set text(size: 18pt)
    #show table.cell: set align(right)
    #table(
      columns: (auto, auto),
      stroke: (x, y) => if y == 0 { (bottom: 0.7pt + palette.text.rgb) },
      column-gutter: 0em,
      table.header([*Position*], [*Points*]),
      [1], [10],
      [2], [8],
      [3], [6],
      [4], [4],
      [5], [3],
      [6], [2],
      [7], [1],
    )
  ][
    #show: it => align(horizon, it)
    #set text(size: 20pt)
    - Each dataset is a #accent1[race]; points add up over the 6 datasets
    - Ties: number of wins, then top-3 placements, then sum of normalized times
    - Recall criterion not met on a dataset #sym.arrow.double #accent1[disqualified] from that race only
  ]
]

// ---------------------------------------------------------------------------
// Rules and submission
// ---------------------------------------------------------------------------

#slide[
  = Rules

  #set list(spacing: 1.2em)
  - The index is built #accent1[at competition time]: building time is measured
  - #accent1[One shot] per dataset: parameters are fixed in advance, or set on the fly by the index itself
  - #accent1[No] complete NN libraries (`faiss`, `hnswlib`, `usearch`, `DiskANN`, ...)
  - #accent1[Allowed]: linear algebra (`eigen`, `ndarray`, ...) and general data structures, e.g. compressed bitmaps (#link("https://roaringbitmap.org/")[Roaring Bitmaps])
]

#slide[
  = Submission: a Docker image

  #toolbox.side-by-side(columns: (3fr, 2fr))[
    #set text(size: 16pt)
    ```dockerfile
    FROM ann-orthogonal/base:latest

    RUN pip install --no-cache-dir your-dependencies

    COPY algorithm.py  /app/algorithm.py
    COPY scenarios.yaml /app/scenarios.yaml
    ```
  ][
    #show: it => align(horizon, it)
    #set text(size: 19pt)
    - Any language, exposed through a #accent1[Python module]
    - The base image provides `harness.py`: loads data, builds the index, runs and times queries
  ]
]

#slide[
  = The `Algorithm` interface

  #set text(size: 16pt)
  ```python
  class Algorithm:
      def fit(self, train: np.ndarray, train_labels: sp.csr_matrix,
              **index_params) -> None:
          # train: float32 [N, D]; train_labels: boolean [N, L]
          ...

      def query(self, query: np.ndarray, filter: np.ndarray, k: int,
                **query_params) -> np.ndarray:
          # query: float32 [D]; filter: int32 with one or two labels (AND)
          # returns exactly k ids of points satisfying the filter
          ...
  ```

  #set text(size: 20pt)
  `fit` is called once, `query` once per query: the #accent1[sum] of the `query` times is the response time
]

#slide[
  = Scenarios

  #toolbox.side-by-side(columns: (1fr, 1fr))[
    #set text(size: 20pt)
    Each submission runs in two scenarios, in #accent1[separate containers]:
    - `high_recall`: average recall $gt.eq 0.95$ \ (Lucky Luke, Mary Poppins)
    - `tail`: $gt.eq 950$ queries with recall $gt.eq 0.9$ \ (Saving Private Ryan)

    A `default` block per scenario is mandatory; per-dataset overrides are optional
  ][
    #set text(size: 16pt)
    ```yaml
    scenarios:
      high_recall:
        default:
          index_params: {M: 32}
          query_params: {ef: 160}
        dataset-name:
          index_params: {M: 32}
          query_params: {ef: 120}
      tail:
        default:
          index_params: {M: 32}
          query_params: {ef: 240}
    ```
  ]
]

#slide[
  = First steps

  - Form groups of three people
  - Write me an email with the names and emails of each group's member \
    #align(center)[matteo.ceccarello\@unipd.it]
  - Create a `discord` account
]

#slide[
  #set text(size: 13pt)
  #bibliography("bibliography.bib")
]
