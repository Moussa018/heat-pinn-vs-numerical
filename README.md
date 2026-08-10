# heat-pinn-vs-numerical

Résolution de l'équation de la chaleur 1D avec un réseau de neurones informé par la physique (PINN), comparée à un solveur numérique classique et à la solution analytique exacte.

## Contexte

Ce projet explore une alternative aux méthodes numériques classiques (différences finies) pour résoudre une équation aux dérivées partielles (EDP) : au lieu de discrétiser l'espace et le temps, un réseau de neurones apprend une fonction continue `u(x, t)` contrainte à satisfaire l'équation physique, via une loss construite à partir des dérivées automatiques (autograd) du réseau.

L'objectif n'est pas de remplacer les solveurs classiques sur ce cas simple (ils sont largement supérieurs ici), mais de comprendre la méthode, ses forces, ses limites, et de produire une comparaison rigoureuse.

## Équation résolue

Équation de la chaleur 1D :

```
∂u/∂t = α · ∂²u/∂x²,   x ∈ [0, L], t ∈ [0, T]
```

- Condition initiale : `u(x, 0) = sin(πx)`
- Conditions aux limites : `u(0, t) = u(L, t) = 0`
- Solution analytique exacte : `u(x, t) = exp(-α·π²·t) · sin(πx)`

Cette forme fermée permet de valider objectivement la précision du PINN et du solveur numérique.

## Méthode

- **PINN** : réseau `MLP` (PyTorch, activations `Tanh`), entraîné en deux phases (`Adam` puis raffinement `L-BFGS`). La loss combine le résidu de l'EDP (calculé par différentiation automatique) et le respect des conditions initiales/limites. Les conditions aux limites sont imposées *en dur* dans l'architecture de sortie plutôt que par simple pénalité.
- **Référence numérique** : méthode des lignes (différences finies en espace + `scipy.integrate.solve_ivp` en temps).
- **Comparaison** : erreur L2 relative à la solution exacte, temps d'entraînement, temps d'inférence.

## Résultats

| Méthode | Erreur L2 relative | Temps |
|---|---|---|
| PINN | ~4.5e-4 | ~196 s (entraînement) |
| Différences finies (SciPy) | ~2.6e-4 | ~0.02 s |

Sur ce cas simple, le solveur classique est plus précis et largement plus rapide — résultat attendu et discuté dans le rapport. L'intérêt du PINN apparaît surtout pour des géométries complexes, des EDP sans solveur classique simple, ou des scénarios de requêtes répétées après un entraînement unique (le temps d'inférence du PINN, une fois entraîné, reste très faible).

## Installation

```bash
git clone https://github.com/<ton-user>/heat-pinn-vs-numerical.git
cd heat-pinn-vs-numerical
pip install -r requirements.txt
```

## Utilisation

Ouvrir et exécuter `heat_pinn.ipynb` de haut en bas (Jupyter ou Google Colab). Le notebook :

1. Entraîne le PINN sur l'équation de la chaleur.
2. Calcule la solution de référence par différences finies.
3. Compare les deux approches à la solution analytique exacte.
4. Affiche les cartes de chaleur (solution exacte, prédiction PINN, erreur absolue) et la courbe de convergence de l'entraînement.

## Structure du dépôt

```
heat-pinn-vs-numerical/
├── heat_pinn.ipynb       # Notebook principal
├── requirements.txt      # Dépendances Python
└── README.md
```

## Dépendances principales

- `torch`
- `numpy`
- `scipy`
- `matplotlib`

## Limites et pistes d'amélioration

- Cas limité à une géométrie 1D simple avec solution analytique connue.
- Pas d'échantillonnage adaptatif des points de collocation (amélioration classique : concentrer les points là où le résidu de l'EDP est le plus grand).
- Extension possible à un cas 2D ou à une géométrie sans solution analytique, pour un test plus proche d'un cas d'usage réel.

