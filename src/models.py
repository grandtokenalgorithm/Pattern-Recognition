"""From-scratch KNN and K-Means, their scikit-learn validation, and the
classical classifier zoo.

The two from-scratch implementations are the academic core of the project, so
they are written with explicit NumPy (no ``sklearn.neighbors`` / ``sklearn.cluster``
shortcuts) and then validated against scikit-learn on the same data.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C


# ===========================================================================
# 1. K-Nearest Neighbours from scratch
# ===========================================================================
class KNNScratch:
    """k-nearest-neighbour classifier written with plain NumPy.

    Steps implemented explicitly:
      1. distance computation (squared Euclidean or Manhattan) in row batches,
         so the full n_test x n_train matrix never has to fit in memory;
      2. selection of the k smallest distances per query (``np.argpartition``);
      3. majority vote over the k labels, optionally weighted by 1/distance;
      4. deterministic tie-breaking: when two classes get the same vote the one
         whose neighbours are closer wins.

    Parameters
    ----------
    n_neighbors : int
        Number of neighbours ``k``.
    weights : {"uniform", "distance"}
        ``uniform`` = one vote per neighbour, ``distance`` = 1/d votes.
    batch_size : int
        Queries processed per block (memory control).
    """

    def __init__(self, n_neighbors: int = 5, weights: str = "uniform",
                 batch_size: int = 512):
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.batch_size = int(batch_size)

    # -- fitting ------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNScratch":
        """Store the training set; KNN has no parameters to learn."""
        self.X_ = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        self.y_ = np.asarray(y)
        self.classes_, self.y_encoded_ = np.unique(self.y_, return_inverse=True)
        return self

    # -- distances ----------------------------------------------------------
    def _distances(self, queries: np.ndarray) -> np.ndarray:
        """Euclidean distance from every query row to every training row.

        Uses the expansion ``|a-b|^2 = |a|^2 - 2 a.b + |b|^2`` so that the work
        goes through BLAS instead of allocating an n_query x n_train x d tensor.
        """
        query_norm = np.einsum("ij,ij->i", queries, queries)[:, None]
        train_norm = np.einsum("ij,ij->i", self.X_, self.X_)[None, :]
        distances = query_norm + train_norm - 2.0 * (queries @ self.X_.T)
        np.maximum(distances, 0.0, out=distances)   # guard against round-off
        return np.sqrt(distances, out=distances)

    def kneighbors(self, X: np.ndarray, n_neighbors: Optional[int] = None,
                   return_distance: bool = True):
        """Return the distances and indices of the k nearest training points."""
        k = int(n_neighbors or self.n_neighbors)
        if k > self.X_.shape[0]:
            raise ValueError(f"k={k} is larger than the training set ({self.X_.shape[0]})")
        X = np.asarray(X, dtype=np.float32)
        all_distances, all_indices = [], []
        for start in range(0, X.shape[0], self.batch_size):
            block = X[start:start + self.batch_size]
            distances = self._distances(block)
            # k smallest per row, then sorted by distance
            partition = np.argpartition(distances, k - 1, axis=1)[:, :k]
            rows = np.arange(block.shape[0])[:, None]
            ordered = np.argsort(distances[rows, partition], axis=1)
            indices = partition[rows, ordered]
            all_indices.append(indices)
            if return_distance:
                all_distances.append(distances[rows, indices])
        indices = np.vstack(all_indices)
        if not return_distance:
            return indices
        return np.vstack(all_distances), indices

    # -- prediction ---------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Fraction of the k votes that went to each class."""
        distances, indices = self.kneighbors(X, return_distance=True)
        weights = self._vote_weights(distances)
        n_classes = len(self.classes_)
        proba = np.zeros((indices.shape[0], n_classes), dtype=np.float64)
        labels = self.y_encoded_[indices]
        for class_index in range(n_classes):
            proba[:, class_index] = (weights * (labels == class_index)).sum(axis=1)
        proba /= np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
        return proba

    def _vote_weights(self, distances: np.ndarray) -> np.ndarray:
        if self.weights == "distance":
            return 1.0 / (distances + 1e-8)
        return np.ones_like(distances, dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Majority vote with distance-based tie-breaking."""
        distances, indices = self.kneighbors(X, return_distance=True)
        weights = self._vote_weights(distances)
        labels = self.y_encoded_[indices]
        n_classes = len(self.classes_)

        votes = np.zeros((indices.shape[0], n_classes), dtype=np.float64)
        distance_sum = np.zeros((indices.shape[0], n_classes), dtype=np.float64)
        for class_index in range(n_classes):
            mask = labels == class_index
            votes[:, class_index] = (weights * mask).sum(axis=1)
            distance_sum[:, class_index] = (distances * mask).sum(axis=1)

        predicted = np.argmax(votes, axis=1)
        # Tie-break: among classes with the maximum vote, pick the closest one.
        for row in np.flatnonzero((votes == votes.max(axis=1, keepdims=True)).sum(axis=1) > 1):
            tied = np.flatnonzero(votes[row] == votes[row].max())
            predicted[row] = tied[np.argmin(distance_sum[row, tied])]
        return self.classes_[predicted]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy on ``(X, y)``."""
        return float((self.predict(X) == np.asarray(y)).mean())


def compare_knn_with_sklearn(X_train: np.ndarray, y_train: np.ndarray,
                             X_test: np.ndarray, y_test: np.ndarray,
                             k_values: Sequence[int] = C.KNN_K_VALUES,
                             weights: str = C.KNN_WEIGHTS,
                             cache_path: Optional[Path] = None) -> pd.DataFrame:
    """Fit both implementations for each k and report accuracy and agreement.

    The two models must agree on almost every test patch; a large disagreement
    would mean the from-scratch implementation has a bug.

    ``cache_path`` makes the sweep resumable: k values that were already scored
    are read back from the CSV instead of recomputed.
    """
    from pathlib import Path as _Path

    rows = []
    done = set()
    if cache_path is not None and _Path(cache_path).exists():
        cached = pd.read_csv(cache_path)
        rows = cached.to_dict("records")
        done = set(cached["k"].astype(int).tolist())
    for k in k_values:
        if int(k) in done:
            continue
        start = time.perf_counter()
        scratch = KNNScratch(n_neighbors=k, weights=weights).fit(X_train, y_train)
        scratch_pred = scratch.predict(X_test)
        scratch_time = time.perf_counter() - start

        start = time.perf_counter()
        reference = KNeighborsClassifier(n_neighbors=k, weights=weights, metric="euclidean",
                                        algorithm="brute").fit(X_train, y_train)
        reference_pred = reference.predict(X_test)
        reference_time = time.perf_counter() - start

        rows.append({
            "k": k,
            "accuracy_scratch": float((scratch_pred == y_test).mean()),
            "accuracy_sklearn": float((reference_pred == y_test).mean()),
            "accuracy_difference": float((scratch_pred == y_test).mean() - (reference_pred == y_test).mean()),
            "prediction_agreement": float((scratch_pred == reference_pred).mean()),
            "time_scratch_s": round(scratch_time, 2),
            "time_sklearn_s": round(reference_time, 2),
        })
        if cache_path is not None:
            pd.DataFrame(rows).to_csv(cache_path, index=False)
    return pd.DataFrame(rows)


# ===========================================================================
# 2. K-Means from scratch
# ===========================================================================
class KMeansScratch:
    """K-Means written with plain NumPy.

    Implements k-means++ seeding (and plain random seeding for comparison), the
    assignment/update loop, a tolerance-based convergence criterion on the
    centroid shift, inertia tracking, and several restarts (``n_init``) keeping
    the run with the lowest inertia.
    """

    def __init__(self, n_clusters: int = 4, init: str = "k-means++", n_init: int = 5,
                 max_iter: int = 300, tol: float = 1e-4, random_state: int = C.RANDOM_STATE,
                 init_centers: Optional[np.ndarray] = None):
        if init not in ("k-means++", "random"):
            raise ValueError("init must be 'k-means++' or 'random'")
        self.n_clusters = int(n_clusters)
        self.init = init
        self.n_init = int(n_init)
        #: Optional fixed starting centroids, used to prove that our Lloyd loop
        #: reaches the same inertia as scikit-learn from the same starting point.
        self.init_centers = init_centers
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = int(random_state)

    # -- seeding ------------------------------------------------------------
    def _init_centers(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.init_centers is not None:
            return np.asarray(self.init_centers, dtype=np.float64).copy()
        if self.init == "random":
            indices = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
            return X[indices].copy()
        # k-means++ : first centre uniform, then probability proportional to D^2
        centers = [X[rng.integers(X.shape[0])]]
        closest = ((X - centers[0]) ** 2).sum(axis=1)
        for _ in range(1, self.n_clusters):
            probabilities = closest / max(closest.sum(), 1e-12)
            index = int(rng.choice(X.shape[0], p=probabilities))
            centers.append(X[index])
            closest = np.minimum(closest, ((X - X[index]) ** 2).sum(axis=1))
        return np.asarray(centers, dtype=np.float64)

    # -- assignment ---------------------------------------------------------
    @staticmethod
    def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """Squared Euclidean distance between rows of ``X`` and every centroid."""
        x_norm = np.einsum("ij,ij->i", X, X)[:, None]
        c_norm = np.einsum("ij,ij->i", centers, centers)[None, :]
        distances = x_norm + c_norm - 2.0 * (X @ centers.T)
        np.maximum(distances, 0.0, out=distances)
        return distances

    # -- single run ---------------------------------------------------------
    def _run_once(self, X: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, float, List[float]]:
        centers = self._init_centers(X, rng)
        history: List[float] = []
        labels = np.zeros(X.shape[0], dtype=np.int64)
        for _ in range(self.max_iter):
            distances = self._squared_distances(X, centers)
            labels = np.argmin(distances, axis=1)
            inertia = float(distances[np.arange(X.shape[0]), labels].sum())
            history.append(inertia)
            new_centers = centers.copy()
            for cluster in range(self.n_clusters):
                members = X[labels == cluster]
                if len(members):
                    new_centers[cluster] = members.mean(axis=0)
                else:  # empty cluster: re-seed at the farthest point
                    farthest = int(np.argmax(distances[np.arange(X.shape[0]), labels]))
                    new_centers[cluster] = X[farthest]
            shift = float(np.linalg.norm(new_centers - centers))
            centers = new_centers
            if shift <= self.tol:
                break
        distances = self._squared_distances(X, centers)
        labels = np.argmin(distances, axis=1)
        inertia = float(distances[np.arange(X.shape[0]), labels].sum())
        return centers, labels, inertia, history

    # -- public API ---------------------------------------------------------
    def fit(self, X: np.ndarray) -> "KMeansScratch":
        """Run ``n_init`` restarts and keep the lowest-inertia solution."""
        X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
        rng = np.random.default_rng(self.random_state)
        best = None
        self.histories_ = []
        n_init = 1 if self.init_centers is not None else self.n_init
        for _ in range(n_init):
            centers, labels, inertia, history = self._run_once(X, rng)
            self.histories_.append(history)
            if best is None or inertia < best[2]:
                best = (centers, labels, inertia, history)
        self.cluster_centers_ = best[0]
        self.labels_ = best[1]
        self.inertia_ = best[2]
        self.history_ = best[3]
        self.n_iter_ = len(self.history_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign each row to its nearest centroid."""
        X = np.asarray(X, dtype=np.float64)
        return np.argmin(self._squared_distances(X, self.cluster_centers_), axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return the training labels."""
        return self.fit(X).labels_


def validate_kmeans_against_sklearn(X: np.ndarray, n_clusters: int = 4,
                                    random_state: int = C.RANDOM_STATE) -> Dict[str, float]:
    """Prove the from-scratch Lloyd loop matches scikit-learn.

    Free-running K-Means has many local optima, so two correct implementations
    can end in different partitions.  The meaningful test is therefore: start our
    implementation from scikit-learn's final centroids and check that one pass of
    the assignment/update loop reproduces scikit-learn's inertia.  If the loop or
    the inertia formula were wrong, the two numbers would not agree.
    """
    reference = KMeans(n_clusters=n_clusters, n_init=C.KMEANS_N_INIT, max_iter=C.KMEANS_MAX_ITER,
                       tol=C.KMEANS_TOL, random_state=random_state).fit(X)
    ours = KMeansScratch(n_clusters=n_clusters, init_centers=reference.cluster_centers_,
                         max_iter=C.KMEANS_MAX_ITER, tol=C.KMEANS_TOL,
                         random_state=random_state).fit(X)
    free = KMeansScratch(n_clusters=n_clusters, n_init=C.KMEANS_N_INIT,
                         max_iter=C.KMEANS_MAX_ITER, tol=C.KMEANS_TOL,
                         random_state=random_state).fit(X)
    return {
        "inertia_sklearn": float(reference.inertia_),
        "inertia_scratch_from_sklearn_init": float(ours.inertia_),
        "relative_difference": float(abs(ours.inertia_ - reference.inertia_) / reference.inertia_),
        "inertia_scratch_free_run": float(free.inertia_),
        "relative_difference_free_run": float(abs(free.inertia_ - reference.inertia_) / reference.inertia_),
        "ari_scratch_vs_sklearn": float(adjusted_rand_score(reference.labels_, free.labels_)),
    }


def purity_score(true_labels: np.ndarray, cluster_labels: np.ndarray) -> float:
    """Cluster purity: fraction of points in the majority class of their cluster."""
    frame = pd.DataFrame({"truth": true_labels, "cluster": cluster_labels})
    return float(frame.groupby("cluster")["truth"].agg(lambda s: s.value_counts().max()).sum() / len(frame))


def kmeans_study(X: np.ndarray, true_labels: np.ndarray,
                 k_values: Sequence[int] = C.KMEANS_K_RANGE,
                 sample_size: int = 2000,
                 random_state: int = C.RANDOM_STATE,
                 cache_path: Optional[Path] = None) -> pd.DataFrame:
    """Elbow, silhouette and label-agreement metrics for each candidate k.

    Silhouette is computed on a random subsample (it is O(n^2)) and reported with
    that sample size so the number is reproducible.
    """
    rng = np.random.default_rng(random_state)
    if X.shape[0] > sample_size:
        index = rng.choice(X.shape[0], size=sample_size, replace=False)
        X_sil, y_sil = X[index], true_labels[index]
    else:
        X_sil, y_sil = X, true_labels

    rows = []
    done = set()
    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_csv(cache_path)
        rows = cached.to_dict("records")
        done = set(cached["k"].astype(int).tolist())
        print(f"resuming: {sorted(done)} already computed")
    for k in k_values:
        if int(k) in done:
            continue
        model = KMeansScratch(n_clusters=k, n_init=C.KMEANS_N_INIT,
                              max_iter=C.KMEANS_MAX_ITER, tol=C.KMEANS_TOL,
                              random_state=random_state).fit(X)
        reference = KMeans(n_clusters=k, n_init=C.KMEANS_N_INIT, max_iter=C.KMEANS_MAX_ITER,
                           tol=C.KMEANS_TOL, random_state=random_state).fit(X)
        labels_sil = model.predict(X_sil)
        rows.append({
            "k": k,
            "inertia_scratch": model.inertia_,
            "inertia_sklearn": float(reference.inertia_),
            "silhouette": float(silhouette_score(X_sil, labels_sil)) if len(set(labels_sil)) > 1 else np.nan,
            "ari_vs_true": float(adjusted_rand_score(true_labels, model.labels_)),
            "nmi_vs_true": float(normalized_mutual_info_score(true_labels, model.labels_)),
            "purity": purity_score(true_labels, model.labels_),
            "ari_scratch_vs_sklearn": float(adjusted_rand_score(reference.labels_, model.labels_)),
            "n_iter": model.n_iter_,
        })
        if cache_path is not None:
            pd.DataFrame(rows).to_csv(cache_path, index=False)
            print(f"  k={k} done (silhouette {rows[-1]['silhouette']:.4f})")
    return pd.DataFrame(rows)


# ===========================================================================
# 3. Classical classifiers
# ===========================================================================
def build_model_zoo(random_state: int = C.RANDOM_STATE,
                    n_classes: int = len(C.TARGET_CLASSES)) -> Dict[str, Pipeline]:
    """Scaler + estimator pipelines for every classical model.

    Scaling lives *inside* the pipeline, so it is fitted on the training fold
    only: no information leaks from validation or test.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**C.LOGREG_PARAMS)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(**C.RF_PARAMS)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(**C.DT_PARAMS)),
        ]),
        "Gaussian Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GaussianNB(**C.GNB_PARAMS)),
        ]),
    }


def svm_search(X_train: np.ndarray, y_train: np.ndarray, groups: np.ndarray,
               param_grid: Optional[List[Dict]] = None,
               n_splits: int = C.CV_FOLDS,
               random_state: int = C.RANDOM_STATE,
               verbose: int = 2) -> GridSearchCV:
    """Grid-search an RBF/linear SVM with grouped, stratified CV.

    The CV splitter is grouped by ``source_image_id`` so that tuning can never
    pick hyper-parameters that only look good because of duplicate scenes.
    """
    pipeline = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf"))])
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = GridSearchCV(pipeline, param_grid or C.SVM_PARAM_GRID, cv=cv,
                          scoring="f1_macro", n_jobs=-1, verbose=verbose, refit=True)
    search.fit(X_train, y_train, groups=groups)
    return search
