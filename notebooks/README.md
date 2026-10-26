# Notebooks

Réservés à l'exploration et à la visualisation. Règles :

- Aucune logique métier ici : toute transformation réutilisée vit dans `src/scoring/` et y est testée.
- Les notebooks importent le package (`from scoring...`) et chargent la configuration via `load_config()`.
- Nommage : `NN_sujet.ipynb` (ex. `02_eda_application.ipynb`), où `NN` est le numéro de phase.
- Sorties effacées avant commit, pour éviter les diffs illisibles et toute fuite de données individuelles.
