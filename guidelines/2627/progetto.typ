#set document(title: [Progetto ortogonale del secondo anno: ricerca filtrata])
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

Progettare e implementare un sistema di *ricerca approssimata dei nearest neighbors con filtri* (_filtered ANN_).
Ogni punto del dataset è associato a un insieme di *etichette* (_label_); ogni query è composta da un vettore e da un *filtro* sulle etichette.
Per ciascuno dei 6 dataset statici forniti, il sistema deve rispondere a *1000 query* (mai viste in gara) restituendo i *k = 100* nearest neighbors, *misurati con distanza euclidea*, *tra i soli punti che soddisfano il filtro* della query.

La competizione prevede diverse classifiche che si concentrano su diversi aspetti di efficienza e parsimonia nell'uso della memoria.

I dataset saranno gli stessi per sviluppo e gara; le query di gara saranno diverse ma seguono la stessa distribuzione di quelle di sviluppo, sia per i vettori che per i filtri.

== Perché è difficile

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

In particolare, *un punto restituito che non soddisfa il filtro conta come errore*, anche se è molto vicino alla query.

Le metriche considerate ai fini della competizione sono:

- Recall media su tutte le query
- Tempo totale di risposta delle query
- Memoria massima impiegata dall'algoritmo
- Tempo di costruzione dell'indice
- Numero di distanze calcolate in totale

Ai soli fini dell'analisi dei risultati (e non delle classifiche), verranno riportati anche recall e tempo medi suddivisi per fasce di selettività dei filtri.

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

Il torneo si articola in varie classifiche, ciascuna corrispondente a un premio finale

- *Premio Sherlock Holmes*: Il più veloce a garantire recall media $gt.eq 0.95$
- *Premio Bianconiglio*: Il più veloce a garantire recall media $gt.eq 0.8$
- *Premio Dory*: L'approccio che usa meno memoria, garantendo recall $gt.eq 0.95$ e che non impiega più del doppio del tempo della baseline fornita dagli organizzatori
- *Premio Marie Kondō*: Il più veloce a costruire l'indice usato per la recall media $gt.eq 0.95$
- *Premio Paperone* L'approccio che fa meno calcoli di distanza garantendo una recall media $gt.eq 0.95$

// TODO: definire la baseline per il premio Dory (es. pre-filtering esatto + HNSW con post-filtering,
// scegliendo la strategia in base alla selettività stimata del filtro).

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
  Ogni campionato richiede che la recall media su ciascun dataset sia maggiore di una certa soglia. Un team viene squalificato per i dataset dove la recall media scende sotto detta soglia. In caso di squalifica non si raccolgono punti per quel dataset, ma non si viene penalizzati sugli altri dataset;
2. *Preprocessing / index building*:
  L'indice va costruito al momento della gara, non è possibile includerlo nella submission. Viene misurato il tempo necessario a costruire l'indice;
3. *Un solo tentativo per dataset*: ogni team ha *un solo shot* per ciascun dataset in gara. I parametri dell'indice per rispondere alle query vanno quindi predeterminati o impostati _al volo_ dall'indice stesso. In particolare, la scelta della strategia di ricerca in base al filtro della query deve essere fatta dall'algoritmo al momento della query;
4. *Solo CPU*: le submission verranno eseguite su una macchina *senza GPU*, con un numero di core fissato e comunicato in anticipo. Tutte le classifiche si riferiscono a questa configurazione;
5. *Conteggio delle distanze*: ai fini del premio Paperone contano solo i calcoli di distanza euclidea *completa* tra la query e un punto del dataset; sketch, quantizzazione (es. product quantization) e tecniche simili non contano. Il conteggio restituito da `get_n_distances` deve essere calcolato davvero durante l'esecuzione delle query: valori nulli, costanti o comunque non giustificati dal codice comportano l'esclusione dalla classifica Paperone per quel dataset. Gli organizzatori si riservano di verificare il codice;
6. *Librerie di terze parti*: non si possono usare librerie che implementino approcci completi di ricerca dei nearest neighbors, filtrata o meno (ad esempio non si possono utilizzare `faiss`, `hnswlib`, `usearch`, `DiskANN`). È consentito usare librerie di algebra lineare per rappresentare i dati (ad esempio `eigen` in C++ o `ndarray` in Rust) e librerie di strutture dati generiche, come bitmap compresse (ad esempio #link("https://roaringbitmap.org/")[Roaring Bitmaps]).

// TODO: specificare la macchina di gara (tipo di istanza, numero di core, RAM) e il timeout per run.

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

    def get_n_distances(self) -> int:
        """
        Restituisce il numero di distanze euclidee complete calcolate
        rispondendo alle query, dalla creazione dell'oggetto.
        """
        return self._n_distances
```

L'harness chiama `fit` una sola volta, poi `query` una volta per ciascuna delle 1000 query, misurando il tempo di ogni chiamata, e infine `get_n_distances`.
Il tempo di risposta di un dataset è la somma dei tempi delle singole chiamate a `query`.

== Scenari

Ogni submission viene eseguita in tre *scenari*, ciascuno in un container separato (così che la memoria di picco venga misurata indipendentemente per ciascuno):

- `high_recall`: recall media obiettivo $gt.eq 0.95$. Determina i premi Sherlock Holmes, Marie Kondō e Paperone;
- `fast`: recall media obiettivo $gt.eq 0.8$. Determina il premio Bianconiglio;
- `memory`: recall media obiettivo $gt.eq 0.95$. Determina il premio Dory.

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
  fast:
    default:
      index_params: {M: 16, efConstruction: 100}
      query_params: {ef: 50}
  memory:
    default:
      index_params: {M: 16, efConstruction: 100}
      query_params: {ef: 260}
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

    def get_n_distances(self):
        return self._n_distances
```
