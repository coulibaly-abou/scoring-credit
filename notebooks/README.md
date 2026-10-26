# Notebooks

Réservés à l'exploration et à la visualisation. Règles :

- Aucune logique métier ici : toute transformation réutilisée vit dans `src/scoring/` et y est testée.
- Les notebooks importent le package (`from scoring...`) et chargent la configuration via `load_config()`.
- Nommage : `NN_sujet.ipynb` (ex. `02_eda_application.ipynb`), où `NN` est le numéro de phase.
- Sorties effacées avant commit, pour éviter les diffs illisibles et toute fuite de données individuelles.

**Exception** : `00_presentation_resultats.ipynb` est **généré et exécuté** par `make notebook`
(`scripts/build_presentation_notebook.py`). Il garde ses sorties pour être lisible directement
sur GitHub ; il ne calcule rien et relit uniquement les rapports versionnés de `reports/`.
