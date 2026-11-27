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
  = Nearest Neighbors and where to find them

  Matteo Ceccarello

  November 22, 2025

]

#show heading.where(level: 1): it => {
  align(center, it)
  h(1em)
}

#slide[
  = Problem definition

    Metric space $(cal(X), d)$

    Set $S subset cal(X)$, parameter #accent1($k$), query #accent1($q in cal(X)$)

    Let $x_((1)), x_((2)), dots, x_((n))$ points of $S$ by increasing distance from $q$

    Find $op("knn")(q, S)$ s.t.
    $
    op("knn")(q, S) = { x in S : d(q, x) lt.eq  d(q, x_((k)))}
    $
  
]

#slide[
  = Classic approach example: kd-tree

  #toolbox.side-by-side[
    #align(center, image(width: 70%, "imgs/kd-tree.png"))
  ][
    #show: it => align(horizon, it)
    Recursively split the dataset in half along the axes
  ]

  // #image(width: 30%, "imgs/kd-tree.png")
]

#slide[

  #align(horizon)[
      = #emoji.cloud.thunder The curse of dimensionality #emoji.cloud.thunder
      
    Classic approaches $arrow.double$ exponential dependency on the dimensionality of the space in either the space requirement or the query time.

    The #accent1[performance] degrades to that of a #accent1[linear scan].
  ]
]


#slide[
  #show: it => align(horizon + center, it)
  
  = Relaxing constraints: approximate NN search

  Allow #accent1[some] of the reported nearest neighbors to be #accent1[wrong].

  #v(2em)
  #align(horizon, uncover(2)[$
  op("recall") eq.def
  lr(bar.v {x in op("knn")(q, S) : d(q, x) lt.eq d(q, x_((k)))} bar.v) / k
  $])
]

// #slide[
  
//   #align(horizon)[
//     #toolbox.side-by-side[
//       #align(horizon+right)[
//         = Three steps
//       ]
//     ][
//       #set text(size: 28pt)
//       #align(horizon)[
//         - Filtering
//         - Scoring
//         - Re-ranking
//       ]    
//     ]
//   ]

// ]

#slide[
  #image("imgs/phases.png")
]

#slide[
  #align(horizon)[
    = Filtering with an index
  
    #h(5em)
    
    #set list(spacing: 2em)
    #toolbox.side-by-side[
      - #accent1[Graph] (HNSW, #math.dots)
      - #accent1[Clustering] (IVF, #math.dots)
    ][
      - #accent1[Tree] (Random Projection Trees, #math.dots)
      - #accent1[Hashing] (LSH, #math.dots)
    ]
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
      #image(width: 100%,"imgs/ivf.png")
  ]
]

#slide[
  = Random projection trees @dasgupta2015randomized

  #toolbox.side-by-side[
    - Project points on random directions
    
    - Split in two according to the projected values

    - Recur!
  ][
    #image(width: 80%, "imgs/rp-tree.png")
  ]
  
]

#slide[
  = Locality Sensitive Hashing @har2012approximate

  #toolbox.side-by-side[
    - Hash points to symbols so that the probability of a collision is proportional to the distance

    - Results in a random partition of the space

    - Gives theoretical guarantees on the recall
  ][
    #image(width: 80%, "imgs/lsh.png")  
  ]
]

#slide[
  #align(horizon)[
    = Refinement
  
    #accent1[Goal]: quickly find the most promising candidates out of filtered points
  
    #accent1[How]: avoid computing the distance in the original space
  ]
]

#slide[
  = Product Quantization @JegouDS11

  #place(horizon + center, dy: 10%, image(width: 80%, "imgs/pq.png"))
]

#slide[
  #show: it => align(horizon, it)
  
  = Reranking

  After filtering candidates further with cheap scoring, one usually computes the actual distance to pick the nearest neighbors among the candidates.
]

#slide[
  = ADSampling: partial distance computation @GaoL23

  #set text(size:18pt)
  - Randomly rotate the data and the query
  - Run statistical tests to determine if a distance is below a threshold $r$
  
  #image(width: 85%, "imgs/adsampling.png")
  
]

#slide[
  #set page(background: image(width: 100%, "imgs/cat.png"), footer: [], header: [])
  =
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
    ]
  ]
]

#slide[
  = Measuring the difficulty @ceccarello2025evaluating

  For a query $q$ and a dataset $S$


  #show: it => align(center, it)
  #grid(columns: 2, gutter: 3em, [
      $
      "RC"(q, S) = d(q, x_("avg")) / d(q, x_((k)))
      $
    ],[
      $
      Phi(q, S) = 1/(n-k) sum_(i=k+1)^(n) d(q, x_((k))) / d(q, x_((i)))
      $
    ],[
      $
      "LID"(q, S) = 1/k
      sum_(i=1)^(k) log(d(q, x_((i))) / d(q, x_((k))))
      $
    ],[
      $
      "Expansion"(q, S) = d(q, x_((2k))) / d(q, x_((k)))
      $
  ])
]

#slide[
  = Beware: the difficulty changes with $k$
  #let w=80%

  #show: it => align(center, it)
  #place(horizon + center, dy: 10%)[
    Relative contrast landscape for a dataset of 30 points
    #box[
      #toolbox.side-by-side[
        #image(width: w, "imgs/example-k1-nopath.png")
    
        $k=1$
      ][
        #image(width: w, "imgs/example-k10-nopath.png")
    
        $k=10$
      ]
    ]
  ]
]

#slide[
  #show: content => align(horizon + center, content)

  Being #accent1[adaptive] to each query is both a
  #accent1[challenge] and an #accent1[opportunity]
]

#slide[
  = Challenge prizes

  #set list(spacing: 1.5em)
  #item-by-item[
    - *Sherlock Holmes*: fastest getting average recall $gt.eq 0.95$
    - *Bianconiglio*: fastest getting average recall $gt.eq 0.8$
    - *Dory*: approach using the least amount of memory with recall $gt.eq 0.95$
    - *Marie Kondo*: fastest at building the index
    - *Paperone*: the one using the fewest distance computations
  ]

]

#slide[
  #set text(size: 16pt)
  #bibliography("bibliography.bib")
]
