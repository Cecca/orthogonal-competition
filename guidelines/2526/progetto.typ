#set document(title: [Progetto ortogonale del secondo anno])
#set par(justify: true)
#set text(lang: "it")
#set heading(numbering: "1.")
#show heading: it => {
  it
  v(.5em)
}
#show link: it => {
  set text(fill: blue)
  underline[#it]
}
#show raw.where(block: true): it => {
  rect(width:100%, radius: 2pt, inset: 2em, stroke: 0.5pt, it)
}

#title()

= Obiettivo

Progettare e implementare un sistema ANN che, per ciascuno dei 6 dataset statici forniti, risponda a *1000 query* (mai viste in gara) restituendo i *k = 100* nearest neighbors *misurati con distanza euclidea*. La competizione prevede diverse classifiche che si concentrano su diversi aspetti di efficienza e parsimonia nell'uso della memoria.

I dataset saranno gli stessi per sviluppo e gara; le query di gara saranno diverse ma seguono la stessa distribuzione di quelle di sviluppo.

= Metriche

Per ogni query i team devono restituire i *100 id* dei nearest neighbors.

La recall viene definita come segue.
Siano $tilde(x)_1, tilde(x)_2, dots, tilde(x)_k$ i punti restituiti dall'algoritmo per una query $q$ e $x_((1)), x_((2)), dots, x_((k))$ i very $k$-nearest neighbors:
$
op("recall") = (lr(| {i in [1, k] : d(q, x_i) lt.eq d(q, x_((k)))}|)) / k
$

Le metriche considerate ai fini della competizione sono:

- Recall media su tutte le query
- Tempo totale di risposta delle query
- Memoria massima impiegata dall'algoritmo
- Tempo di costruzione dell'indice
- Numero di distanze calcolate in totale


= Caratteristiche dei dati

- *Numero dataset*: 6
- *Punti per dataset*: tra *500k* e *1.5M* punti.
- *Dimensionalità*: da *200* fino a *3000*.
- *Formato*: *HDF5* (specifica sotto).
- *Dati statici*: *nessuna* inserzione/rimozione/aggiornamento durante la gara.
- *Split*: ciascun dataset include un *test set* (query) fornito per lo sviluppo; nella gara verranno fornite 1000 query diverse per dataset (stessa distribuzione).

I file contenenti dati e query saranno in formato #link("https://en.wikipedia.org/wiki/Hierarchical_Data_Format")[`hdf5`], organizzati nel seguente modo:

```
/train      (dataset float32, shape = [N, D])      # i punti
/test       (dataset float32, shape = [1000, D])   # queries 
/neighbors  (dataset int64, shape = [1000, K])     # gli ID dei nearest neighbors
/distances  (dataset float32, shape = [1000, K])   # le distanze dai NN
```

Gli `id` dei punti sono consecutivi, da 0 a `N-1`, nell'ordine di comparsa nel dataset `/train`.

N.B. Le *query di gara* (1000 per dataset) *non* verranno incluse nel file pubblico per sviluppo.

I file HDF5 sono facilmente gestibili in Python usando la libreria `hdf5` come segue:

```python
import h5py

path = "path/to/file.hdf5"
with h5py.File(path) as hfp:
    data = hfp["/train"][:]
    queries = hfp["/test"][:]
    ground_neighbors = hfp["/neighbors"][:]
    ground_distances = hfp["/distances"][:]
```

Tutti i `[:]` servono per forzare il caricamento in memoria dei dati come array `numpy`.

= Torneo e classifiche

Il torneo si articola in varie classifiche, ciascuna corrispondente a un premio finale

- *Premio Sherlock Holmes*: Il più veloce a garantire recall media $gt.eq 0.95$
- *Premio Bianconiglio*: Il più veloce a garantire recall media $gt.eq 0.8$
- *Premio Dory*: L'approccio che usa meno memoria, garantendo recall $gt.eq 0.95$ e che non impiega più del doppio del tempo del più veloce
- *Premio Marie Kondō*: Il più veloce a costruire l'indice usato per la recall media $gt.eq 0.95$ // premio Mari Kondo -> più veloce a mettere in ordine il dataset
- *Premio Paperone* L'approccio che fa meno calcoli di distanza garantendo una recall media $gt.eq 0.95$

Ogni dataset corrisponde a una gara del torneo, al termine della quale le diverse classifiche verranno aggiornate in base all'ordine di arrivo secondo la seguente tabella 

#align(center,
  table(
    columns: (auto, auto),
    stroke: (x, y) => if y == 0 {
      (bottom: 0.7pt + black)
    },
    table.header([Posizione], [Punti]),
    [1], [10],
    [2], [8],
    [3], [6],
    [4], [4],
    [5], [3],
    [6], [2],
    [7], [1]
  )
)

I punti si sommano su tutti i 6 dataset; chi ha più punti vince il campionato.

In caso di parità di punti, si confronta il numero di vittorie (dataset in cui il team è 1°), poi il numero di piazzamenti top-3; se ancora pareggio, si guarda alla miglior somma dei tempi normalizzati per la dimensione di ciascun dataset.

= Regole di gara

1. *Recall minima richiesta*:
  Ogni campionato richiede che la recall media su ciascun dataset sia maggiore di una certa soglia. Un team viene squalificato per i dataset dove la recall media sende sotto detta soglia. In caso di squalifica non si raccolgono punti per quel dataset, ma non si viene penalizzati sugli altri dataset;
2. *Preprocessing / index building*
  L'indice va costruito al momento della gara, non è possibile includerlo nella submission. Viene misurato il tempo necessario a costruire l'indice;
3. *Un solo tentativo per dataset*: ogni team ha *un solo shot* per ciascun dataset in gara. I parametri dell'indice per rispondere alle query vanno quindi predeterminati o impostati _al volo_ dall'indice stesso;
4. *Librerie di terze parti*: non si possono usare librerie che implementino approcci completi (ad esempio non si può utilizzare la libreria `faiss`). È consentito usare librerie di algebra lineare per rappresentare i dati (ad esempio `eigen` in C++ o `ndarray` in Rust).

// = Misurazione del tempo e risorse hardware


// // TODO: riporta misura del tempo di index building
// - *Misurazione tempo*:

//   - Si misura con alta risoluzione (millisecondi).
//   - Tempo di interesse = *tempo totale di risposta alle 1000 query*, misurato *dopo* l’eventuale caricamento dell’indice dal file (cioè misura solo il tempo di query, non il tempo di scaricare file dall’organizzazione).
//   - Se preferite misurare *index build time* potete avere una classifica separata; ma la gara principale è la latenza delle query.
  
// // - *Hardware di riferimento* TODO


// - *Limiti*:

//   - Memoria massima per processo: es. *128 GB* (o la quantità della macchina). Se superata → errore o squalifica per quel dataset.
//   - Limite dimensione file indice: es. *200 GB* (modificabile dall’organizzazione).
//   - I/O: non è consentito scaricare i dataset da internet durante la gara; tutto deve essere eseguito localmente sul server di gara.

// - *Container*: TODO, without internet access


= Requisiti software e submissions

Il software può essere implementato in qualunque linguaggio, ma deve essere fornito di un wrapper Python (istruzioni più specifiche seguiranno a breve).

La submission consiste in un'immagine Docker che contiene il software con il wrapper Python installato come un pacchetto. Ovvero, deve essere possibile eseguire `python -c "import yourpackage"` con successo in una shell all'interno del container in esecuzione.

Il repository `git` deve contenere un `README.md` con istruzioni chiare su come costruire l'immagine del container.


#pagebreak()
= Specifica del wrapper Python (API obbligatoria)

I team *devono* fornire un wrapper Python con interfaccia determinata. L’interfaccia deve estendere questa classe:

```python
import numpy as np
import numpy.typing as npt


class BaseAnn(object):
    def __init__(self):
        pass

    def fit(self, data: npt.ArrayLike, dataset_name: str, target_recall: float) -> None:
        """
        Fits the index to the provided data, of which we are given the name as well.
        This method is timed in for the index-building phase.
        The method accept the recall that will be required as the average recall across
        all the queries.
        """
        pass

    def query(self, q: npt.ArrayLike, k: int) -> npt.ArrayLike:
        """
        Runs the given query with the given k. Returns an
        array containing the ids of the nearest neighbors retrieved by the
        index, not necessarily in increasing order of distance
        """
        return np.array([])

    def total_distances_count(self) -> int:
        """
        Return the number of distances computed by the index for
        answering the queries seen so far
        """
        return 0
```

Un semplice esempio di implementazione in Python (quindi non competitiva) è il seguente

```python
import numpy as np
import numpy.typing as npt


class NumpyANN(BaseAnn):
    def __init__(self):
        self._data = None
        self._dist_cnt = 0

    def fit(self, data, dataset_name, target_recall):
        self._data = data

    def query(self, q: npt.ArrayLike, k: int) -> npt.ArrayLike:
        dists = np.linalg.norm(self._data - q, axis=1)
        idxs = np.argpartition(dists, k)
        self._dist_cnt += self._data.shape[0]
        return idxs[:k]

    def total_distances_count(self) -> int:
        return self._dist_cnt
```

