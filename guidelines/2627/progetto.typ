#set document(title: [Progetto ortogonale: ricerca di prossimità filtrata])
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
  rect(width:100%, radius: 2pt, inset: 1em, stroke: 0.2pt, it)
}

#title()

= Obiettivo

Progettare e implementare un sistema di *ricerca approssimata dei nearest neighbors con filtri* (_filtered ANN_).
Ogni punto del dataset è associato a un insieme di *etichette* (_label_); ogni query è composta da un vettore e da un *filtro* sulle etichette.
Per ciascuno dei 6 dataset statici forniti, il sistema deve rispondere a *1000 query* (mai viste in gara) restituendo i *k = 100* nearest neighbors, *misurati con distanza euclidea*, *tra i soli punti che soddisfano il filtro* della query.

La competizione prevede diverse classifiche che si concentrano su diversi aspetti di efficienza e parsimonia nell'uso della memoria.

I dataset saranno gli stessi per sviluppo e gara; le query di gara saranno diverse ma seguono la stessa distribuzione di quelle di sviluppo, sia per i vettori che per i filtri.

== La sfida

Gli indici per la ricerca non filtrata (ad esempio HNSW o IVF) non si adattano bene a questo problema.
Le due strategie più semplici hanno entrambe dei punti deboli:

- *post-filtering*: si cercano i nearest neighbors ignorando il filtro, poi si scartano i punti che non lo soddisfano. Se il filtro è molto selettivo (pochi punti lo soddisfano), quasi tutti i candidati vengono scartati e la recall crolla;
- *pre-filtering*: si selezionano i punti che soddisfano il filtro e poi si calcolano le distanze solo su quelli. È esatto ed efficiente quando i punti selezionati sono pochi, ma diventa una scansione quasi completa del dataset quando il filtro è poco selettivo.

Le query di gara avranno selettività molto diverse tra loro: alcuni filtri saranno soddisfatti da una frazione minima del dataset, altri da una frazione consistente.
Un buon sistema dovrà quindi adattare la propria strategia alla singola query.

= Definizione del problema

Sia $P = {x_0, dots, x_(N-1)} subset bb(R)^D$ l'insieme dei punti e sia $cal(L) = {0, dots, L-1}$ l'insieme delle etichette possibili.
Ogni punto $x_i$ ha un insieme di etichette $ell(x_i) subset.eq cal(L)$ (eventualmente vuoto).

Una query è una coppia $(q, F)$, dove $q in bb(R)^D$ e $F subset.eq cal(L)$ è un insieme di una o due etichette.
Il filtro ha semantica *congiuntiva* (AND): un punto $x$ soddisfa il filtro se e solo se $F subset.eq ell(x)$.
Sia
$
P_F = {x in P : F subset.eq ell(x)}
$
l'insieme dei punti che soddisfano il filtro.
La risposta corretta alla query è l'insieme dei $k$ punti di $P_F$ più vicini a $q$ in distanza euclidea.

La *selettività* di un filtro è la frazione $|P_F| \/ N$ dei punti che lo soddisfano.
Per ogni query di sviluppo e di gara è garantito che $|P_F| gt.eq k$.

// TODO: decidere se includere anche filtri disgiuntivi (OR) o di intervallo su un attributo numerico.
// Per la prima edizione della variante, AND di al più due etichette è sufficiente a rendere il problema interessante.

= Metriche

Per ogni query i team devono restituire i *100 id* dei nearest neighbors.

La recall viene definita come segue.
Siano $tilde(x)_1, tilde(x)_2, dots, tilde(x)_k$ i punti restituiti dall'algoritmo per una query $(q, F)$ e $x_((1)), x_((2)), dots, x_((k))$ i veri $k$-nearest neighbors di $q$ *in $P_F$*:
$
op("recall") = (lr(| {i in [1, k] : tilde(x)_i in P_F and d(q, tilde(x)_i) lt.eq d(q, x_((k)))}|)) / k
$
// TODO: clarify what happens in case of ties on the distance

In particolare, *un punto restituito che non soddisfa il filtro conta come errore*, anche se è molto vicino alla query.

Le metriche considerate ai fini della competizione sono:

- Recall media su tutte le query
- Numero di query con recall $gt.eq 0.9$
- Tempo totale di risposta delle query
- Tempo di costruzione dell'indice

Ai soli fini dell'analisi dei risultati (e non delle classifiche), verranno riportati anche il $95^"o"$ percentile dei tempi di risposta e recall e tempo medi suddivisi per fasce di selettività dei filtri.

= Caratteristiche dei dati

- *Numero dataset*: 6
- *Punti per dataset*: tra *500k* e *1.5M* punti.
- *Dimensionalità*: da *200* fino a *3000*.
- *Etichette*: ogni dataset ha un vocabolario di $L$ etichette, con $L$ compreso tra qualche centinaio e qualche decina di migliaia. Ogni punto ha in genere poche etichette. La frequenza delle etichette è fortemente sbilanciata: poche etichette molto comuni e molte etichette rare.
- *Filtri*: ogni query ha un filtro composto da *una o due* etichette in AND. La selettività dei filtri varia indicativamente tra lo *0.01%* e il *50%* del dataset.
- *Formato*: *HDF5* (specifica sotto).
- *Dati statici*: *nessuna* inserzione/rimozione/aggiornamento durante la gara.
- *Split*: ciascun dataset include un *test set* (query) fornito per lo sviluppo; nella gara verranno fornite 1000 query diverse per dataset (stessa distribuzione di vettori e filtri).

// TODO: specificare l'origine delle etichette per ciascun dataset (metadati reali, es. categorie o tag,
// oppure etichette sintetiche). È utile avere almeno un dataset in cui le etichette sono correlate
// con la posizione dei vettori e uno in cui non lo sono (o sono anti-correlate rispetto alle query).

I file contenenti dati e query saranno in formato #link("https://en.wikipedia.org/wiki/Hierarchical_Data_Format")[`hdf5`], organizzati nel seguente modo:

#[
#show raw: set text(size: .8em)
```
/train                  (float32, shape = [N, D])       # i punti
/train_labels/indptr    (int64,   shape = [N + 1])      # etichette dei punti (CSR)
/train_labels/indices   (int32,   shape = [nnz_train])
/test                   (float32, shape = [1000, D])    # i vettori delle query
/test_filters/indptr    (int64,   shape = [1001])       # filtri delle query (CSR)
/test_filters/indices   (int32,   shape = [nnz_test])
/neighbors              (int64,   shape = [1000, K])    # gli ID dei nearest neighbors filtrati
/distances              (float32, shape = [1000, K])    # le distanze dai NN filtrati
```
]

Gli `id` dei punti sono consecutivi, da 0 a `N-1`, nell'ordine di comparsa nel dataset `/train`.
Gli `id` delle etichette sono consecutivi, da 0 a `L-1`.

Etichette e filtri sono memorizzati in formato #link("https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)")[CSR]: le etichette del punto `i` sono `indices[indptr[i]:indptr[i+1]]`, e analogamente per le etichette che compongono il filtro della query `j`.
Le etichette di ciascun punto e di ciascun filtro sono ordinate in modo crescente e senza ripetizioni.

N.B. Le *query di gara* (1000 per dataset) *non* verranno incluse nel file pubblico per sviluppo.

I file HDF5 sono facilmente gestibili in Python usando la libreria `h5py` come segue:

```python
import h5py
import numpy as np
import scipy.sparse as sp

path = "path/to/file.hdf5"
with h5py.File(path) as hfp:
    data = hfp["/train"][:]
    queries = hfp["/test"][:]
    n, _ = data.shape
    labels_indptr = hfp["/train_labels/indptr"][:]
    labels_indices = hfp["/train_labels/indices"][:]
    filters_indptr = hfp["/test_filters/indptr"][:]
    filters_indices = hfp["/test_filters/indices"][:]
    ground_neighbors = hfp["/neighbors"][:]
    ground_distances = hfp["/distances"][:]

# Matrice booleana N x L: labels[i, l] è True se il punto i ha l'etichetta l
labels = sp.csr_matrix(
    (np.ones(len(labels_indices), dtype=bool), labels_indices, labels_indptr)
)
# Filtro della query j
filter_j = filters_indices[filters_indptr[j]:filters_indptr[j + 1]]
```

Tutti i `[:]` servono per forzare il caricamento in memoria dei dati come array `numpy`.

= Torneo e classifiche

Il torneo si articola in diverse classifiche, ciascuna corrispondente a un premio finale

- *Premio Lucky Luke*: Il più veloce a garantire recall media $gt.eq 0.95$
- *Premio Mary Poppins*: Il più veloce a costruire l'indice usato per la recall media $gt.eq 0.95$
- *Premio Soldato Ryan*: Il più veloce a garantire che *almeno 950 query su 1000* (il 95%) abbiano recall $gt.eq 0.9$#footnote[Il numero di query con recall inferiore a 0.9 varia da un insieme di query all'altro, anche se provengono dalla stessa distribuzione. Con 1000 query, per un sistema che sul set di sviluppo ha 35--40 query sotto soglia, questo numero oscilla in gara di circa $plus.minus 6$ query (deviazione standard binomiale). Poiché si ha un solo tentativo per dataset, conviene puntare a non più di circa 35 query sotto soglia sul set di sviluppo, invece di 49.]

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

+ *Recall minima richiesta*:
  Ogni classifica ha un proprio criterio di qualità sulla recall, calcolato su ciascun dataset: per i premi Lucky Luke e Mary Poppins la recall media deve essere $gt.eq 0.95$; per il premio Soldato Ryan almeno 950 query su 1000 devono avere recall $gt.eq 0.9$. Un team viene squalificato da una classifica per i dataset dove il criterio corrispondente non è soddisfatto. In caso di squalifica non si raccolgono punti per quel dataset, ma non si viene penalizzati sugli altri dataset;
+ *Preprocessing / index building*:
  L'indice va costruito al momento della gara, non è possibile includerlo nella submission. Viene misurato il tempo necessario a costruire l'indice;
+ *Un solo tentativo per dataset*: ogni team ha *un solo shot* per ciascun dataset in gara. I parametri dell'indice per rispondere alle query vanno quindi predeterminati o impostati _al volo_ dall'indice stesso. In particolare, la scelta della strategia di ricerca in base al filtro della query deve essere fatta dall'algoritmo al momento della query;
+ *Librerie di terze parti*: non si possono usare librerie che implementino approcci completi di ricerca dei nearest neighbors, filtrata o meno (ad esempio non si possono utilizzare `faiss`, `hnswlib`, `usearch`, `DiskANN`). È consentito usare librerie di algebra lineare per rappresentare i dati (ad esempio `eigen` in C++ o `ndarray` in Rust) e librerie di strutture dati generiche, come bitmap compresse (ad esempio #link("https://roaringbitmap.org/")[Roaring Bitmaps]).

= Macchina di gara

La gara si svolge sulla stessa macchina dell'edizione precedente, un'istanza AWS EC2 #link("https://aws.amazon.com/ec2/instance-types/g7/")[`g7.2xlarge`]:

- *CPU*: 8 vCPU Intel Xeon Scalable (Granite Rapids);
- *RAM*: 32 GiB;
- *GPU*: 1 NVIDIA RTX PRO 4500 Blackwell Server Edition, con 32 GB di memoria;
- *Sistema operativo*: Ubuntu, con Docker.

Ogni scenario di ogni dataset viene eseguito in un container separato, con le seguenti condizioni:

- il container ha accesso a tutte le vCPU e alla GPU della macchina;
- non c'è un limite esplicito sulla memoria del container, che è quindi limitata solo dalla RAM della macchina, condivisa con i dati caricati dall'harness;
- il container *non ha accesso alla rete*;
- l'intera esecuzione di un container (caricamento dei dati, costruzione dell'indice ed esecuzione delle 1000 query) ha un *timeout di 30 minuti*: se viene superato, lo scenario per quel dataset è considerato fallito.

= Requisiti software e submissions

Il software può essere implementato in qualunque linguaggio, ma deve essere reso disponibile tramite un modulo Python con l'interfaccia descritta nella sezione seguente.

La submission consiste in un'immagine Docker che estende l'#link("https://github.com/Cecca/orthogonal-competition/blob/main/Dockerfile")[immagine base] della competizione, fornita dagli organizzatori.
L'immagine base contiene lo script `harness.py`, che carica i dati, costruisce l'indice, esegue le query e misura i tempi: *non va modificato*.
L'immagine della submission deve contenere due file:

- `/app/algorithm.py`: un modulo Python che definisce una classe `Algorithm` (si veda la sezione seguente);
- `/app/scenarios.yaml`: un file di configurazione con i parametri dell'algoritmo per ciascuno scenario di gara ed, eventualmente, per ciascun dataset.

Un esempio di `Dockerfile` è il seguente:

```dockerfile
FROM ann-orthogonal/base:latest

# ---- Dipendenze del vostro algoritmo ----
RUN pip install --no-cache-dir your-dependencies

# ---- Codice dell'algoritmo e definizione degli scenari ----
COPY algorithm.py  /app/algorithm.py
COPY scenarios.yaml /app/scenarios.yaml

# Nessun ENTRYPOINT: lo gestisce l'harness dell'immagine base.
```

Il repository `git` deve contenere un `README.md` con istruzioni chiare su come costruire l'immagine del container.

#pagebreak()
= Specifica dell'interfaccia (API obbligatoria)

Il file `/app/algorithm.py` deve definire una classe `Algorithm` con la seguente interfaccia:

```python
import numpy as np
import scipy.sparse as sp


class Algorithm:

    def __init__(self):
        self._n_distances = 0

    def fit(self, train: np.ndarray, train_labels: sp.csr_matrix,
            **index_params) -> None:
        """
        Costruisce l'indice sui punti `train` (float32, shape [N, D]).
        `train_labels` è una matrice sparsa booleana di shape [N, L]:
        train_labels[i, l] è True se il punto i ha l'etichetta l.
        `index_params` sono i parametri letti da scenarios.yaml.
        Il tempo di esecuzione di questo metodo è il tempo di costruzione
        dell'indice.
        """
        ...

    def query(self, query: np.ndarray, filter: np.ndarray, k: int,
              **query_params) -> np.ndarray:
        """
        Risponde a una singola query. `query` è un vettore float32 di shape [D];
        `filter` è un array int32 con le (una o due) etichette del filtro,
        da interpretare in AND. Deve restituire un array 1-D di esattamente
        k id di punti che soddisfano il filtro, non necessariamente
        ordinati per distanza crescente.
        `query_params` sono i parametri letti da scenarios.yaml.
        """
        ...
```

L'harness chiama `fit` una sola volta, poi `query` una volta per ciascuna delle 1000 query, misurando il tempo di ogni chiamata.
Il tempo di risposta di un dataset è la somma dei tempi delle singole chiamate a `query`.

== Scenari

Ogni submission viene eseguita in due *scenari*, ciascuno in un container separato (così che la memoria di picco venga misurata indipendentemente per ciascuno):

- `high_recall`: obiettivo recall media $gt.eq 0.95$. Determina i premi Lucky Luke e Mary Poppins;
- `tail`: obiettivo almeno 950 query su 1000 con recall $gt.eq 0.9$. Determina il premio Soldato Ryan.

I due scenari sono separati perché i due obiettivi possono richiedere configurazioni diverse: una configurazione che raggiunge di poco la recall media di 0.95 può avere molte query con recall bassa, e viceversa.

Il file `scenarios.yaml` specifica, per ogni scenario, i parametri passati a `fit` (`index_params`) e a `query` (`query_params`).
Per ogni scenario è obbligatorio un blocco `default`; si possono aggiungere blocchi specifici per singoli dataset, identificati dal nome del file HDF5 senza estensione:

```yaml
scenarios:
  high_recall:
    default:
      index_params: {M: 32, efConstruction: 200}
      query_params: {ef: 160}
    nome-dataset:           # opzionale, sovrascrive il default
      index_params: {M: 32, efConstruction: 200}
      query_params: {ef: 120}
  tail:
    default:
      index_params: {M: 32, efConstruction: 200}
      query_params: {ef: 240}
```

I nomi e i valori dei parametri sono liberi e dipendono dal vostro algoritmo; quelli mostrati sono solo un esempio.

== Esempio

Un semplice esempio di implementazione in Python (quindi non competitiva) che applica il pre-filtering esatto è il seguente:

```python
import numpy as np
import scipy.sparse as sp


class Algorithm:

    def __init__(self):
        self._n_distances = 0

    def fit(self, train, train_labels, **index_params):
        self._data = train
        # Indice invertito: per ogni etichetta, gli id dei punti che la hanno
        self._postings = train_labels.tocsc()

    def query(self, query, filter, k, **query_params):
        cand = self._postings[:, filter[0]].indices
        for label in filter[1:]:
            cand = np.intersect1d(cand, self._postings[:, label].indices,
                                  assume_unique=True)
        dists = np.linalg.norm(self._data[cand] - query, axis=1)
        self._n_distances += len(cand)
        return cand[np.argpartition(dists, k - 1)[:k]]

```
