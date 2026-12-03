"""Perceptron multicouche (MLP) — À COMPLÉTER.

Couches cachées ReLU, sortie softmax, perte d'entropie croisée, descente de
gradient stochastique par mini-lots.

Conventions :

  * params : liste de couples (W, b), un par couche.
    W a la forme (n_entrees, n_sorties), b la forme (n_sorties,).
  * Une couche calcule  Z = A @ W + b,  où A est la sortie de la couche
    précédente (X pour la première). Chaque ligne est un exemple.

Seul NumPy est permis. Ne changez ni les noms ni les paramètres des fonctions.
"""

import numpy as np


def init_params(layer_sizes, rng):
    """FOURNIE — poids initiaux aléatoires, biais nuls.

    layer_sizes : p. ex. [6, 64, 64, 3] = 6 attributs, deux couches cachées
                  de 64 neurones, 3 classes.
    """
    params = []
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        b = np.zeros(n_out)
        params.append((W, b))

    return params


# Z is the pre-activation vector (the weighed sum)

def relu(Z):
    """Activation des couches cachées : max(0, z) pour chaque élément de Z."""
    # Z is of shape (n, h) where n: number of examples in a batch, h: number of neurons in this layer

    return np.maximum(0, Z)

def softmax(Z):
    """Activation de la sortie : chaque ligne de Z (n, K) devient des probabilités.

      softmax(z)_k = exp(z_k) / somme_m exp(z_m)

    ATTENTION : le résultat doit rester juste pour des valeurs de l'ordre de
    1000, où np.exp déborde.
    """

    # Z: (n, h)

    Z = Z - Z.max(axis=1, keepdims=True)  # collapse h, output: max activation per example, shape (n, 1)
    exp_Z = np.exp(Z)
    return exp_Z / exp_Z.sum(axis=1, keepdims=True)


def forward(params, X):
    """Propagation avant. Renvoie (probs, cache).

      probs : sortie du réseau, forme (n, n_classes).
      cache : {"A": [...], "Z": [...]}, réutilisé par backward.
          cache["A"][0] = X ;  cache["A"][i + 1] = sortie de la couche i
          cache["Z"][i] = Z de la couche i, avant activation

    * params : liste de couples (W, b), un par couche.
    W a la forme (n_entrees, n_sorties), b la forme (n_sorties,).

    * Une couche calcule  Z = A @ W + b,  où A est la sortie de la couche
    précédente (X pour la première). Chaque ligne est un exemple.
    """

    #X: has shape (n, n_features); n is the number of examples in a batch
    #Z[i]: shape of (n, n_out of layer i)

    A = [X]
    Z_list = []
    L = len(params)

    for i, (W, b) in enumerate(params):
        Z = A[i] @ W + b
        Z_list.append(Z)
        if i == L - 1:
            A.append(softmax(Z))
        else:
            A.append(relu(Z))

    # A is alist of (n, number_of_neuron_per_layer) arrays
    return A[-1], {"A": A, "Z": Z_list}


def cross_entropy(probs, y):
    """Entropie croisée moyenne sur le lot. Renvoie un float.

      perte = - moyenne_i  log( probs[i, y[i]] )

    y : vraie classe de chaque exemple, tableau (n,) d'entiers.
    Une probabilité inférieure à 1e-12 compte comme 1e-12 (jamais de log(0)).
    """

    n = len(y)
    # p_true = probs[np.arange(n), y]  
    # probs of the true class, shape (n,)
    p_true = []
    for i in range(len(probs)):
        p_true.append(probs[i][y[i]])
    p_true = np.clip(p_true, 1e-12, None)
    perte = -np.mean(np.log(p_true))
    return float(perte)


def backward(params, cache, y):
    """Rétropropagation : gradient de la perte moyenne par rapport à chaque
    paramètre. Renvoie une liste de couples (dW, db), de mêmes formes que params.

    Point de départ, à la couche de sortie :  delta = (probs - Y) / n
    (n : taille du lot, Y : encodage « one-hot » de y).

    Ne modifie ni cache ni params.
    """

    probs = cache["A"][-1] # shape (n, K) - K is number of output neurons (number of classes)
    n, K = probs.shape
    Y = np.eye(K)[y] # one-hot encoding of y, shape (n, K)
    delta = (probs - Y) / n # shape (n, K)

    A, Z = cache["A"], cache["Z"]
    grads = [None] * len(params)

    # backward from last layer
    for i in range(len(params) - 1, -1, -1):
        W, b = params[i]
        dW = A[i].T @ delta 
        db = delta.sum(axis=0)
        grads[i] = (dW, db)

        if i > 0:
            dA = delta @ W.T         # (n, n_in) = dL/dA[i]
            delta = dA * (Z[i - 1] > 0)   # relu': 1 if Z>0 else 0

    return grads

def train(params, X, y, lr, epochs, batch_size, rng, X_val=None, y_val=None):
    """Entraînement par descente de gradient stochastique : à chaque époque,
    une mise à jour des paramètres par lot. Ne modifie pas la liste params reçue.

    Lots imposés, pour des résultats comparables à ceux des tests :
      * ordre = rng.permutation(n), une fois par époque (seul usage de rng) ;
      * les lots sont les tranches successives de batch_size indices de ordre.

    Renvoie (params, history) :
      history["train_loss"] : perte sur tout (X, y) à la fin de chaque époque
      history["val_loss"]   : idem sur (X_val, y_val) ; vide si X_val est None
    """

    params = [(W.copy(), b.copy()) for W, b in params]
    history = {"train_loss": [], "val_loss": []}
    n = X.shape[0]

    for _ in range(epochs):
        ordre = rng.permutation(n)

        # train & update param per batch
        for start in range(0, n, batch_size):
            idx = ordre[start:start + batch_size]
            _, cache = forward(params, X[idx])
            grads = backward(params, cache, y[idx])
            params = [
                (W - lr * dW, b - lr * db)
                for (W, b), (dW, db) in zip(params, grads)
            ]

        # final forward pass with entire dataset
        probs, _ = forward(params, X)
        history["train_loss"].append(cross_entropy(probs, y))

        # evaluate on validation dataset
        if X_val is not None:
            probs_val, _ = forward(params, X_val)
            history["val_loss"].append(cross_entropy(probs_val, y_val))

    return params, history


def predict(params, X):
    """Classe la plus probable pour chaque ligne de X. Tableau (n,) d'entiers."""
    probs, _ = forward(params, X)
    return np.argmax(probs, axis=1)
