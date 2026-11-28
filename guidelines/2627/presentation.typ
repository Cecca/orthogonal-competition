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
  = Filtered Nearest Neighbors:\ categorically close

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

// Query marker: a five-pointed star centered at c (data coordinates),
// mapped to the page by `at`.
#let draw-star(at, c, r: 0.42) = {
  let vs = range(10).map(i => {
    let a = 90deg + i * 36deg
    let rr = if calc.even(i) { r } else { r * 0.45 }
    (c.at(0) + rr * calc.cos(a), c.at(1) - rr * calc.sin(a))
  })
  place(polygon(fill: palette.peach.rgb, stroke: 1pt + palette.maroon.rgb, ..vs.map(at)))
}

// Illustration of k-NN search: a point cloud, a query (star), and its k
// nearest neighbors joined to it. The neighbors are computed, not hardcoded.
#let knn-figure(k: 3, scale: 1cm) = {
  let q = (7.0, 3.6)
  let pts = (
    (1.0, 1.2), (1.8, 5.6), (2.4, 3.1), (3.1, 0.7), (3.4, 6.4),
    (4.2, 2.2), (4.6, 4.8), (5.3, 6.9), (5.6, 1.0), (6.1, 2.6),
    (6.4, 5.1), (7.9, 4.4), (8.1, 1.4), (8.6, 6.3), (9.4, 3.0),
    (10.2, 5.4), (10.7, 1.9), (11.5, 4.1), (12.3, 6.6), (12.8, 0.9),
    (13.3, 3.4),
  )
  let d2 = p => calc.pow(p.at(0) - q.at(0), 2) + calc.pow(p.at(1) - q.at(1), 2)
  let nn = pts.sorted(key: d2).slice(0, k)
  // y axis points up
  let at = p => (p.at(0) * scale, (7.5 - p.at(1)) * scale)

  box(width: 14.2 * scale, height: 7.5 * scale, {
    // query radius through the k-th neighbor
    let rk = calc.sqrt(d2(nn.last())) * scale
    let c = at(q)
    place(dx: c.at(0) - rk, dy: c.at(1) - rk,
      circle(radius: rk, stroke: (paint: palette.overlay0.rgb, thickness: 1pt, dash: "dashed")))
    for p in nn {
      place(line(start: at(q), end: at(p), stroke: 2pt + palette.flamingo.rgb))
    }
    for p in pts {
      let (x, y) = at(p)
      let is-nn = p in nn
      let r = if is-nn { 0.2 } else { 0.14 }
      place(dx: x - r * scale, dy: y - r * scale, circle(
        radius: r * scale,
        fill: if is-nn { palette.flamingo.rgb } else { palette.overlay1.rgb },
        stroke: if is-nn { 1.2pt + palette.red.rgb } else { none },
      ))
    }
    draw-star(at, q)
    let (qx, qy) = at(q)
    place(dx: qx + 0.35 * scale, dy: qy + 0.25 * scale, accent2($q$))
  })
}

// Illustration of filtered k-NN search. `step` follows the overlays of the
// "Problem definition" slide: 1 = labeled points, 2 = query and filter,
// 3 = the k nearest neighbors within P_F.
#let filtered-knn-figure(step: 3, k: 3, filter: (0, 1), scale: 0.62cm) = {
  let q = (7.0, 3.6)
  let pts = (
    ((1.0, 1.2), (2,)), ((1.8, 5.6), (0, 1)), ((2.4, 3.1), (0,)), ((3.1, 0.7), ()),
    ((3.4, 6.4), (1, 2)), ((4.2, 2.2), (1,)), ((4.6, 4.8), (0, 1)), ((5.3, 6.9), (2,)),
    ((5.6, 1.0), (0, 1)), ((6.1, 2.6), (1,)), ((6.4, 5.1), ()), ((7.9, 4.4), (0,)),
    ((8.1, 1.4), (2,)), ((8.6, 6.3), (0, 1)), ((9.4, 3.0), (0, 1)), ((10.2, 5.4), (0,)),
    ((10.7, 1.9), (1,)), ((11.5, 4.1), (0, 1)), ((12.3, 6.6), ()), ((12.8, 0.9), (0, 2)),
    ((13.3, 3.4), (1,)),
  )
  let label-colors = (palette.blue.rgb, palette.green.rgb, palette.mauve.rgb)
  let matches = labels => filter.all(f => f in labels)
  let d2 = p => calc.pow(p.at(0) - q.at(0), 2) + calc.pow(p.at(1) - q.at(1), 2)
  let nn = pts.filter(((p, ls)) => matches(ls)).map(((p, ls)) => p).sorted(key: d2).slice(0, k)
  let at = p => (p.at(0) * scale, (7.5 - p.at(1)) * scale)

  let caption = if step >= 2 {
    accent2[query $q$, filter $F = {#filter.map(str).join(", ")}$#if step >= 3 [, $k = #k$]]
  } else { [labels $cal(L) = {$#range(3).map(l => text(fill: label-colors.at(l), weight: "bold", str(l))).join(", ")$}$] }
  let canvas = box(width: 14.2 * scale, height: 7.5 * scale, {
    if step >= 3 {
      let rk = calc.sqrt(d2(nn.last())) * scale
      let c = at(q)
      place(dx: c.at(0) - rk, dy: c.at(1) - rk,
        circle(radius: rk, stroke: (paint: palette.overlay0.rgb, thickness: 1pt, dash: "dashed")))
      for p in nn {
        place(line(start: at(q), end: at(p), stroke: 2pt + palette.flamingo.rgb))
      }
    }
    for (p, ls) in pts {
      let (x, y) = at(p)
      let faded = step >= 2 and not matches(ls)
      let is-nn = step >= 3 and p in nn
      let fade = c => if faded { c.transparentize(75%) } else { c }
      let r = if is-nn { 0.2 } else { 0.14 }
      place(dx: x - r * scale, dy: y - r * scale, circle(
        radius: r * scale,
        fill: fade(if is-nn { palette.flamingo.rgb } else { palette.overlay1.rgb }),
        stroke: if is-nn { 1.2pt + palette.red.rgb } else { none },
      ))
      // label tags, to the upper right of the point
      for (j, l) in ls.enumerate() {
        place(dx: x + 0.12 * scale + j * 0.36cm, dy: y - 0.5cm, box(
          width: 0.33cm, height: 0.36cm, radius: 2pt, fill: fade(label-colors.at(l)),
          align(center + horizon, text(size: 10pt, weight: "bold", fill: fade(white), str(l))),
        ))
      }
    }
    if step >= 2 {
      draw-star(at, q)
      let (qx, qy) = at(q)
      place(dx: qx + 0.3 * scale, dy: qy + 0.1 * scale, accent2($q$))
    }
  })
  stack(dir: ttb, spacing: 0.6em, canvas, align(center, text(size: 18pt, caption)))
}

#slide[
  = Nearest neighbor search

  #align(center, knn-figure(k: 3))

  #align(center)[Given a #accent2[query $q$], find its #accent1[$k = 3$ closest points]]
]

// Histogram of distances from a random query to random points in [0,1]^D,
// normalized by the largest distance. Uses a small LCG so it is deterministic.
#let dist-histogram(dim, n: 300, bins: 20, width: 9cm, height: 3.2cm, color: palette.blue.rgb) = {
  let seed = 12345
  let rs = ()
  for _ in range((n + 1) * dim) {
    seed = calc.rem(seed * 1103515245 + 12345, 2147483648)
    rs.push(seed / 2147483648)
  }
  let q = rs.slice(0, dim)
  let ds = range(1, n + 1).map(i => {
    let s = 0.0
    for j in range(dim) {
      let diff = rs.at(i * dim + j) - q.at(j)
      s += diff * diff
    }
    calc.sqrt(s)
  })
  let dmax = calc.max(..ds)
  let counts = range(bins).map(_ => 0)
  for d in ds {
    let b = calc.min(bins - 1, calc.floor(d / dmax * bins))
    counts.at(b) += 1
  }
  let cmax = calc.max(..counts)
  let bw = width / bins
  stack(dir: ttb, spacing: 4pt,
    box(width: width, height: height, {
      for (i, c) in counts.enumerate() {
        let h = height * c / cmax
        place(dx: i * bw, dy: height - h, rect(width: bw - 1pt, height: h, fill: color))
      }
      place(dy: height, line(length: width, stroke: 1pt + palette.overlay1.rgb))
    }),
    box(width: width, text(size: 14pt, fill: palette.subtext0.rgb)[0 #h(1fr) $d(q, x) \/ max_x d(q, x)$ #h(1fr) 1]),
  )
}

#slide[
  = The curse of dimensionality

  #toolbox.side-by-side(columns: (1fr, 1fr), gutter: 1.5em)[
    #align(center)[
      *Low dimension* ($D = 2$)
      #dist-histogram(2, height: 2.6cm, color: palette.teal.rgb)
    ]
    Distances are #accent1[spread out]: exact indices (e.g. $k$-d trees) prune most of the data
  ][
    #align(center)[
      *High dimension* ($D = 512$)
      #dist-histogram(512, height: 2.6cm, color: palette.red.rgb)
    ]
    Distances #accent1[concentrate] @BeyerGRS99: exact indices degrade to a #accent1[linear scan]
  ]

  #uncover(2)[
    #align(center)[We accept #accent1[approximate] answers, measured by #accent1[recall]]
  ]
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

  #toolbox.side-by-side(columns: (55%, auto), gutter: 1em)[
    #set text(size: 20pt)
    $P = {x_0, dots, x_(N-1)} subset bb(R)^D$\
    $cal(L) = {0, dots, L-1}$

    Each point has a (possibly empty) set of labels $ell(x_i) subset.eq cal(L)$

    #uncover("2-")[
      Query: #accent1[$(q, F)$], $q in bb(R)^D$ and $F subset.eq cal(L)$
       of #accent1[one or two] labels, in #accent1[AND]:
      $ P_F = {x in P : F subset.eq ell(x)} $
    ]

    #uncover("3-")[
      Goal: #accent1[$k = 100$] nearest neighbors of $q$ #accent1[in $P_F$]
    ]
  ][
    #set align(horizon)
    #only(1, filtered-knn-figure(step: 1, scale: 1.1em))
    #only(2, filtered-knn-figure(step: 2, scale: 1.1em))
    #only("3-", filtered-knn-figure(step: 3, scale: 1.1em))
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

// #slide[
//   = Format: HDF5

//   #set text(size: 17pt)
//   ```
//   /train                  (float32, shape = [N, D])       # the points
//   /train_labels/indptr    (int64,   shape = [N + 1])      # point labels (CSR)
//   /train_labels/indices   (int32,   shape = [nnz_train])
//   /test                   (float32, shape = [1000, D])    # query vectors
//   /test_filters/indptr    (int64,   shape = [1001])       # query filters (CSR)
//   /test_filters/indices   (int32,   shape = [nnz_test])
//   /neighbors              (int64,   shape = [1000, K])    # filtered NN ids
//   /distances              (float32, shape = [1000, K])    # filtered NN distances
//   ```

//   #set text(size: 20pt)
//   Labels of point `i` are `indices[indptr[i]:indptr[i+1]]`, sorted and without repetitions
// ]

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

  #let prize(img, name, body) = align(center, stack(dir: ttb, spacing: 0.6em,
    box(height: 6cm, clip: true, radius: .3em, image(height: 100%, img)),
    text(size: 24pt, accent2[*#name*]),
    block(width: 100%, text(size: 17pt, body)),
  ))

  #grid(columns: (1fr, 1fr, 1fr), column-gutter: 1.5em,
    uncover("2-", prize("imgs/lucky-luke.jpg", "Lucky Luke")[
      Fastest getting average \ recall $gt.eq 0.95$
    ]),
    uncover("3-", prize("imgs/mary-poppins.jpg", "Mary Poppins")[
      Fastest at #accent1[building the index] used for average recall $gt.eq 0.95$
    ]),
    uncover("4-", prize("imgs/bitzer.jpg", "Bitzer")[
      Fastest guaranteeing that #accent1[at least 950 queries out of 1000] have recall $gt.eq 0.9$
    ]),
  )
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
    - `tail`: $gt.eq 950$ queries with recall $gt.eq 0.9$ \ (Bitzer)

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
  = AI use

  - You are #accent1[welcome] to use coding agents
  - Their use must be #accent1[disclosed]
  - Use them to your advantage to explore ideas and iterate faster
]

#slide[
  = First steps

  - Write me an email, so that I collect all you addresses
  - Create a `discord` account
  - Form groups of three people
  - Write me an email with the names and emails of each group's members \
    #align(center)[matteo.ceccarello\@unipd.it]
]

#slide[
  #set text(size: 13pt)
  #bibliography("bibliography.bib")
]
