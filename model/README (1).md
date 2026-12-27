# cyberia_behavior_model — Behavior Agent (fusion des 5 modules par événement)

```python
from inference import BehaviorScorer
scorer = BehaviorScorer("cyberia_behavior_model")          # CPU par défaut ; device="cuda" possible
scores = scorer.score(events_df)                             # une ligne par événement
```

* **Entrée** (`events_df`) : une ligne par événement avec `module` (authentication, email, device, file, http, volume), `user`, `timestamp`, `event_id` et les colonnes de features du module,
  **telles que les produisent les preprocessings** (voir `config.json > input_contract`).
  HTTP : une ligne par requête.
  Donner pour chaque utilisateur les événements à noter **précédés de ses 127 derniers événements** (tous modules) : le modèle lit un flux continu, sans coupure de jour.
* **Volume du jour** : une ligne `module = volume` par (utilisateur, jour) — utiliser `volume_tokens(daily_counts, scorer.cfg)`.
* **Sortie** : `surprise`, `event_risk` (percentile dans son module, 1.0 = le plus rare), `alert`, `top_feature`. `score(events, adaptive=True)` utilise la marge récente
  de chaque utilisateur et les seuils des 3 derniers mois (v2) ; `adaptive=False` redonne le premier passage (marge du fit, seuils d'octobre).
* **À recalculer régulièrement** (ex. chaque mois) : la marge récente (`scale_dim_recent`) vient des 60 jours avant 2011-06-02.
* **Data Agent** : doit produire les mêmes features que les preprocessings (Authentication, Email, Device, File, HTTP).
* **Risk & Decision Agent** : peut lire `fusion_user_ranking.csv`, `fusion_event_scores.parquet` et les `top_feature` pour expliquer une alerte.

Entraînement : 40 epochs (meilleur : 39), seuils fixés sur octobre 2010.
