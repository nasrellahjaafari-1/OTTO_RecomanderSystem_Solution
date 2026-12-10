# OTTO Recommender System – LSTM + LightGBM

A hybrid recommendation system combining **LSTM** and **LightGBM** to predict the next articles a user may click, add to cart, or order.

---

# 🇬🇧 English Version

## 1. Project Overview

This project aims to build an intelligent article recommendation system based on users' interaction histories.

It combines two complementary Machine Learning techniques:

- **LSTM (Long Short-Term Memory)**: learns sequential interaction patterns to predict potentially interesting articles.
- **LightGBM**: analyzes candidate features and ranks articles according to their relevance.

The system generates three types of recommendations:

- **Clicks**: articles the user is likely to click.
- **Carts**: articles the user is likely to add to the cart.
- **Orders**: articles the user is likely to purchase.

## 2. System Architecture

The system is organized into several complementary stages.

### General Architecture Diagram

The following diagram illustrates the complete data flow, from the input dataset to the final recommendations.

```mermaid
flowchart TD
    A["OTTO Dataset<br/>Sessions and Events"] --> B["Data Preparation<br/>Session ID, Article ID, Event Type, Timestamp"]

    B --> C["Statistical Analysis"]
    C --> C1["Article Popularity"]
    C --> C2["Co-visitation Statistics"]
    C --> C3["Vocabulary Construction"]

    C1 --> D["LSTM Training Data"]
    C2 --> E["Candidate Generation"]
    C3 --> D

    D --> F["Embedding Layer<br/>64-dimensional vectors"]
    F --> G["LSTM Network"]
    G --> H["Next Article Prediction"]
    H --> I["Top 20 LSTM Candidates"]

    C1 --> E
    C2 --> E
    B --> E
    I --> E

    E --> J["Candidate Merging<br/>Remove Duplicates"]
    J --> K["Feature Engineering<br/>10 Features per Candidate"]

    K --> L["LightGBM Training"]
    L --> L1["Clicks Model"]
    L --> L2["Carts Model"]
    L --> L3["Orders Model"]

    K --> M["Prediction Probabilities"]
    L1 --> M
    L2 --> M
    L3 --> M

    M --> N["Ranking and Top 20 Selection"]
    N --> O["Clicks Recommendations"]
    N --> P["Carts Recommendations"]
    N --> Q["Orders Recommendations"]

    O --> R["Evaluation: Recall@20"]
    P --> R
    Q --> R

    R --> S["Final Submission"]
```

### Step 1 – Data Preparation

The OTTO dataset contains user sessions. Each event includes:

- `session`: session identifier.
- `aid`: article identifier.
- `type`: interaction type (clicks, carts, or orders).
- `ts`: interaction timestamp.

Events are grouped by session to reconstruct user interaction histories.

### Step 2 – Statistical Analysis

Three main operations are performed:

- **Article Popularity**: counts article occurrences to identify the most popular articles.
- **Co-visitation**: identifies articles that appear consecutively in the same session to discover relationships between articles.
- **Vocabulary Construction**: maps original article IDs to numerical indices that can be processed by the neural network. Index 0 is reserved for padding and unknown articles.

### Step 3 – LSTM Training

The LSTM learns from sequences of articles in user sessions.

The process includes:

1. Extracting interaction sequences.
2. Using up to the last 10 interactions as input.
3. Applying left padding with zeros to obtain fixed-length sequences.
4. Converting article indices into 64-dimensional vectors using an Embedding layer.
5. Learning sequential patterns through the LSTM network.
6. Predicting a probability distribution over the article vocabulary.

The 20 articles with the highest probabilities are selected as candidates.

### Step 4 – Candidate Generation

To improve recommendation coverage, the system combines four candidate sources:

- The last 20 articles from the session history.
- Co-visitation neighbors of the last 5 articles.
- The top 20 LSTM predictions.
- The top 20 globally popular articles.

All candidates are merged and duplicates are removed.

### Step 5 – Feature Engineering

For each candidate article, the system calculates 10 features:

| Feature | Description |
|---|---|
| LSTM Probability | Probability predicted by the LSTM |
| Co-visitation Score | Relationship score with recent articles |
| Global Popularity | Global article popularity |
| Session Occurrences | Number of occurrences in the session |
| Click Count | Number of clicks |
| Cart Count | Number of cart additions |
| Order Count | Number of orders |
| Recency | Distance from the last occurrence |
| Last Interaction Type | Type of the last interaction |
| Session Length | Number of interactions in the session |

These features form the matrix `X`, with one row per candidate and 10 columns.

### Step 6 – LightGBM Training

The system trains three independent LightGBM models:

- **LightGBM Clicks**: predicts candidate relevance for clicks.
- **LightGBM Carts**: predicts candidate relevance for cart additions.
- **LightGBM Orders**: predicts candidate relevance for orders.

During training:

- `X` represents the 10 features of each candidate.
- `Y` represents the ground-truth label (0 or 1).
- `Y = 1` if the candidate appears in the future interactions of the corresponding type.
- `Y = 0` otherwise.

Each model learns to distinguish relevant candidates from irrelevant ones.

### Step 7 – Prediction and Ranking

During prediction, the models receive only `X`.

Each model calculates a relevance probability for every candidate using `predict_proba()`.

Candidates are sorted in descending probability order, and the top 20 are selected independently for:

- Clicks
- Carts
- Orders

Popular articles are used as fallback candidates when necessary.

### Step 8 – Evaluation

Recommendations are compared with the actual future user interactions.

The evaluation metric is **Recall@20**:

\[
Recall@20 = \frac{|Predicted \cap Actual|}{|Actual|}
\]

The final score is calculated using the following weights:

\[
Score = 0.10R_{clicks} + 0.30R_{carts} + 0.60R_{orders}
\]

Orders have the highest contribution to the final evaluation score.

The final results are saved in `submission.csv.gz`.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- TensorFlow / Keras
- LightGBM
- Scikit-learn
- Jupyter Notebook

## 4. Project Structure

```text
OTTO-Recommender-System/
│
├── otto-lstm-lightgbm.ipynb
├── README.md
├── requirements.txt
│
└── data/
    └── OTTO dataset files
```

*Note: The `data/` directory represents the expected location for the dataset. Dataset files may not be included in this repository.*

## 5. Installation and Execution

1. Clone the GitHub repository.
2. Install the required Python libraries.
3. Download the OTTO dataset.
4. Place the dataset files in the directory expected by the notebook.
5. Open `otto-lstm-lightgbm.ipynb` using Jupyter Notebook or Google Colab.
6. Run the notebook cells in order.


# 🇫🇷 Version française

## 1. Présentation du projet

Ce projet consiste à développer un système intelligent de recommandation d'articles à partir de l'historique des interactions des utilisateurs.

Il s'appuie sur une approche hybride qui combine deux techniques de Machine Learning :

- **LSTM (Long Short-Term Memory)** : apprend les séquences d'interactions des utilisateurs afin de prédire les articles susceptibles de les intéresser.
- **LightGBM** : analyse les caractéristiques des articles candidats et les classe selon leur pertinence.

Le système produit trois types de recommandations :

- **Clicks** : articles susceptibles d'être consultés.
- **Carts** : articles susceptibles d'être ajoutés au panier.
- **Orders** : articles susceptibles d'être commandés.

## 2. Architecture du système

Le système est organisé en plusieurs étapes complémentaires.

### Diagramme général de l'architecture

Le diagramme suivant représente le flux complet des données, depuis le dataset jusqu'à la génération des recommandations.

```mermaid
flowchart TD
    A["OTTO Dataset<br/>Sessions and Events"] --> B["Data Preparation<br/>Session ID, Article ID, Event Type, Timestamp"]

    B --> C["Statistical Analysis"]
    C --> C1["Article Popularity"]
    C --> C2["Co-visitation Statistics"]
    C --> C3["Vocabulary Construction"]

    C1 --> D["LSTM Training Data"]
    C2 --> E["Candidate Generation"]
    C3 --> D

    D --> F["Embedding Layer<br/>64-dimensional vectors"]
    F --> G["LSTM Network"]
    G --> H["Next Article Prediction"]
    H --> I["Top 20 LSTM Candidates"]

    C1 --> E
    C2 --> E
    B --> E
    I --> E

    E --> J["Candidate Merging<br/>Remove Duplicates"]
    J --> K["Feature Engineering<br/>10 Features per Candidate"]

    K --> L["LightGBM Training"]
    L --> L1["Clicks Model"]
    L --> L2["Carts Model"]
    L --> L3["Orders Model"]

    K --> M["Prediction Probabilities"]
    L1 --> M
    L2 --> M
    L3 --> M

    M --> N["Ranking and Top 20 Selection"]
    N --> O["Clicks Recommendations"]
    N --> P["Carts Recommendations"]
    N --> Q["Orders Recommendations"]

    O --> R["Evaluation: Recall@20"]
    P --> R
    Q --> R

    R --> S["Final Submission"]
```

### Étape 1 – Préparation des données

Le dataset OTTO contient des sessions d'utilisateurs. Chaque événement comprend :

- `session` : identifiant de la session.
- `aid` : identifiant de l'article.
- `type` : type d'interaction (clicks, carts ou orders).
- `ts` : timestamp de l'interaction.

Les événements sont regroupés par session pour reconstruire l'historique des interactions.

### Étape 2 – Analyse statistique

Trois opérations principales sont réalisées :

- **Article Popularity** : compter le nombre d'apparitions de chaque article pour identifier les articles les plus populaires.
- **Co-visitation** : identifier les articles qui apparaissent successivement dans une même session afin de découvrir des relations entre articles.
- **Vocabulary Construction** : transformer les identifiants originaux des articles en indices numériques utilisables par le réseau de neurones. L'indice 0 est réservé au padding et aux articles inconnus.

### Étape 3 – Entraînement du LSTM

Le LSTM apprend à partir des séquences d'articles consultés dans les sessions.

Le processus comprend :

1. Extraction des séquences d'interactions.
2. Utilisation des 10 dernières interactions comme entrée.
3. Application du padding à gauche avec des zéros pour obtenir des séquences de longueur fixe.
4. Transformation des indices en vecteurs de 64 dimensions grâce à la couche Embedding.
5. Apprentissage des relations séquentielles par le LSTM.
6. Prédiction d'une distribution de probabilités sur le vocabulaire des articles.

Les 20 articles ayant les probabilités les plus élevées sont sélectionnés comme candidats.

### Étape 4 – Génération des candidats

Pour améliorer la couverture des recommandations, le système combine quatre sources :

- Les 20 derniers articles de l'historique de la session.
- Les voisins issus de la co-visitation des 5 derniers articles.
- Les 20 meilleurs articles prédits par le LSTM.
- Les 20 articles les plus populaires globalement.

Les candidats sont ensuite fusionnés et les doublons sont supprimés.

### Étape 5 – Feature Engineering

Pour chaque article candidat, le système calcule 10 caractéristiques (features) :

| Feature | Description |
|---|---|
| LSTM Probability | Probabilité prédite par le LSTM |
| Co-visitation Score | Score de relation avec les derniers articles |
| Global Popularity | Popularité globale de l'article |
| Session Occurrences | Nombre d'apparitions dans la session |
| Click Count | Nombre de clics |
| Cart Count | Nombre d'ajouts au panier |
| Order Count | Nombre de commandes |
| Recency | Distance depuis la dernière apparition |
| Last Interaction Type | Type de la dernière interaction |
| Session Length | Nombre d'interactions dans la session |

Ces caractéristiques forment la matrice `X`, contenant une ligne par candidat et 10 colonnes.

### Étape 6 – Entraînement de LightGBM

Le système entraîne trois modèles LightGBM indépendants :

- **LightGBM Clicks** : prédit la pertinence des candidats pour les clics.
- **LightGBM Carts** : prédit la pertinence des candidats pour les ajouts au panier.
- **LightGBM Orders** : prédit la pertinence des candidats pour les commandes.

Pendant l'entraînement :

- `X` représente les 10 caractéristiques de chaque candidat.
- `Y` représente le label réel (0 ou 1).
- `Y = 1` si l'article apparaît dans les interactions futures du type concerné.
- `Y = 0` sinon.

Chaque modèle apprend à distinguer les articles pertinents des articles non pertinents.

### Étape 7 – Prédiction et classement

Pendant la prédiction, les modèles reçoivent uniquement `X`.

Chaque modèle calcule une probabilité de pertinence pour chaque candidat avec `predict_proba()`.

Les candidats sont ensuite triés par probabilité décroissante et les 20 meilleurs sont sélectionnés séparément pour :

- Clicks
- Carts
- Orders

Si nécessaire, des articles populaires sont utilisés pour compléter les listes.

### Étape 8 – Évaluation

Les recommandations sont comparées aux véritables interactions futures des utilisateurs.

La métrique utilisée est **Recall@20** :

\[
Recall@20 = \frac{|Predicted \cap Actual|}{|Actual|}
\]

Le score final est calculé avec les pondérations suivantes :

\[
Score = 0.10R_{clicks} + 0.30R_{carts} + 0.60R_{orders}
\]

Les commandes ont donc le poids le plus important dans l'évaluation.

Le résultat final est enregistré dans un fichier `submission.csv.gz`.

## 3. Technologies utilisées

- Python
- Pandas
- NumPy
- TensorFlow / Keras
- LightGBM
- Scikit-learn
- Jupyter Notebook

## 4. Structure du projet

```text
OTTO-Recommender-System/
│
├── otto-lstm-lightgbm.ipynb
├── README.md
├── requirements.txt
│
└── data/
    └── OTTO dataset files
```

*Remarque : le dossier `data/` représente l'emplacement prévu pour les données. Les fichiers du dataset ne sont pas nécessairement inclus dans le dépôt.*

## 5. Installation et exécution

1. Cloner le dépôt GitHub.
2. Installer les bibliothèques nécessaires.
3. Télécharger le dataset OTTO.
4. Placer les données dans le répertoire attendu par le notebook.
5. Ouvrir `otto-lstm-lightgbm.ipynb` avec Jupyter Notebook ou Google Colab.
6. Exécuter les cellules dans l'ordre.

---


---

## Author

Academic project – Sequential Recommendation and Machine Learning.

**Main approach:** LSTM for candidate generation + LightGBM for candidate ranking.