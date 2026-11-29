"""Arbre de décision — À COMPLÉTER.

Arbre binaire : chaque nœud interne pose la question  x[feature] <= threshold ?
(oui -> "left", non -> "right"), choisie pour maximiser le gain d'information IG.

Un arbre est un dictionnaire imbriqué :

    feuille :       {"leaf": True,  "label": classe prédite, "counts": effectifs}
    nœud interne :  {"leaf": False, "feature": j, "threshold": t,
                     "counts": effectifs, "left": sous-arbre, "right": sous-arbre}

"counts" : tableau (n_classes,), nombre d'exemples de chaque classe au nœud.

Seul NumPy est permis. Ne changez ni les noms ni les paramètres des fonctions.
"""

import numpy as np


def candidate_thresholds(colonne, max_seuils=32):
    """FOURNIE — seuils à essayer pour une colonne, en ordre croissant
    (tableau vide si la colonne ne contient qu'une seule valeur)."""
    valeurs = np.unique(colonne)
    if valeurs.size < 2:
        return np.array([])
    milieux = (valeurs[:-1] + valeurs[1:]) / 2.0
    if milieux.size > max_seuils:
        positions = np.linspace(0, milieux.size - 1, max_seuils).round().astype(int)
        milieux = milieux[positions]
    return milieux


def entropy(y, n_classes):
    """Entropie en bits des étiquettes y. Renvoie un float.

      I(y) = - somme_c  p_c * log2(p_c)        p_c = proportion de la classe c

    Une classe absente ne contribue pas ; l'entropie d'un tableau vide vaut 0.0.
    """

    if y.size == 0: return 0.0

    class_values = np.unique(y)
    e = 0
    for c in class_values:
        p_c = np.count_nonzero(y == c) / y.shape[0]
        e -= p_c * np.log2(p_c)
    return float(e)

def information_gain(y, mask, n_classes):
    """Gain d'information d'une coupure. Renvoie un float.

    mask : booléens, True = l'exemple va à gauche, False = à droite.

      Remainder = n_gauche / n * I(y_gauche) + n_droite / n * I(y_droite)
      IG        = I(y) - Remainder

    Si un des deux côtés est vide, le gain vaut 0.0.
    """
    y_gauche = y[mask]
    y_droite = y[~mask]
    n_gauche = y_gauche.size
    n_droite = y_droite.size
    n = y.size
    if (n == 0): return 0.0

    remainder = n_gauche / n * entropy(y_gauche, n_classes) + n_droite / n * entropy(y_droite, n_classes)
    ig = entropy(y, n_classes) - remainder

    return float(ig)

def best_split(X, y, n_classes):
    """Coupure  X[:, j] <= t  de plus grand IG, parmi toutes les colonnes j et
    les seuils candidate_thresholds(X[:, j]).

    Renvoie (feature, threshold, gain) : un int et deux float.
    À gain égal (à 1e-12 près), la première dans l'ordre des colonnes puis des
    seuils. Si aucun gain ne dépasse 1e-12 : (None, None, 0.0).
    """

    num_examples, num_col = X.shape
    feature = 0
    threshold = 0.0
    gain = 0.0
    for j in range(num_col):
        colonne = X[:, j]
        thresholds = candidate_thresholds(colonne)

        for t in thresholds:
            mask = colonne <= t
            ig = information_gain(y, mask, n_classes)
            if ig > gain + 1e-12:
                gain = float(ig)
                threshold = float(t)
                feature = j
                
    if gain <= 1e-12:
        return (None, None, 0.0)

    return (feature, threshold, gain)


def build_tree(X, y, n_classes, max_depth, min_samples_split=2, depth=0):
    """Arbre appris sur les exemples (X, y). Renvoie son nœud racine.

    depth : profondeur du nœud courant (0 pour la racine).

    Le nœud est une feuille si :
      * depth >= max_depth ;
      * il reste moins de min_samples_split exemples ;
      * tous les exemples sont de la même classe ;
      * aucune coupure n'apporte de gain.

    Un arbre est un dictionnaire imbriqué :

        feuille :       {"leaf": True,  "label": classe prédite, "counts": effectifs}
        nœud interne :  {"leaf": False, "feature": j, "threshold": t,
                        "counts": effectifs, "left": sous-arbre, "right": sous-arbre}

    "counts" : tableau (n_classes,), nombre d'exemples de chaque classe au nœud.

    "label" d'une feuille : la classe majoritaire (à égalité, le plus petit
    numéro). Sinon, "left" reçoit les exemples où X[:, feature] <= threshold.
    """
 
    counts = np.bincount(y, minlength=n_classes)   # shape (n_classes,)
    n = y.size
    label = int(np.argmax(counts))

    if(depth >= max_depth or n < min_samples_split):
        return {"leaf": True, "label": label, "counts": counts}
    
    feature, threshold, gain = best_split(X, y, n_classes)
    if(feature is None):
        return {"leaf": True, "label": label, "counts": counts}

    mask = X[:, feature] <= threshold
    left_tree = build_tree(X[mask], y[mask], n_classes, max_depth, min_samples_split, depth + 1)
    right_tree = build_tree(X[~mask], y[~mask], n_classes, max_depth, min_samples_split, depth + 1)
    tree = {
        "leaf": False,
        "feature": feature,
        "threshold": threshold,
        "counts": counts,
        "left": left_tree,
        "right": right_tree
    }
    return tree


def predict(tree, X):
    """Classe prédite pour chaque ligne de X : le "label" de la feuille
    atteinte. Renvoie un tableau (n,) d'entiers."""
    res = []
    for e in X:
        current_tree = tree
        while not current_tree["leaf"]:
            threshold = current_tree["threshold"]
            feature = current_tree["feature"]
            if(e[feature] <= threshold):
                current_tree = current_tree["left"]
            else:
                current_tree = current_tree["right"]
        res.append(current_tree["label"])

    return np.asarray(res, dtype=int)
