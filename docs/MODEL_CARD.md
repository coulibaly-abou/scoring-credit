# Fiche modèle — `pd-octroi-champion` v1

| Champ | Valeur |
|---|---|
| Version | `pd-octroi-champion-20261026-04f5b312` (Model Registry MLflow, version 1) |
| Type | Scorecard logistique sur WOE, 18 variables, grille de points entiers |
| Propriétaire | Risques de crédit, octroi |
| Statut | Proposé pour validation interne ; seuil de 80 % d'acceptation confirmé le 2026-10-26 |
| Date | 2026-10-26 |

## Usage prévu

- **Décision d'octroi de crédit à la consommation** (prêts classiques et revolving), au moment de la demande.
- **Sortie** : PD à 12 mois (défaut-proxy), score (600 = cote 50:1, PDO 20), classe de risque 1 à 10, décision (accepté / étude manuelle / refusé) et 3 motifs.
- **Hors périmètre** : calcul des fonds propres (IRB), tarification, recouvrement, clientèle professionnelle.

## Données

- Home Credit Default Risk : 307 507 demandes **accordées** par l'ancien processus, 8,07 % de défauts-proxy.
- Découpage par personne : train 184 503, validation 61 502, test 61 502.
- Aucune date calendaire ; `application_test` (48 744 demandes, sans cible) sert de population de dérive.

## Méthodologie

| Étape | Méthode |
|---|---|
| Variables | Binning optimal monotone (classes ≥ 5 %, manquant = classe), IV ≥ 0,02, stabilité entre plis et sur la nouvelle population, redondance < 0,70, pas à pas en CV par personne |
| Modèle | Logistique non pénalisée sur WOE ; 18 coefficients sur 18 négatifs, p < 1e-6, VIF ≤ 1,34 |
| Points | round(−factor · (β · WOE + α/k) + offset/k), factor = 28,85, offset = 487,1 |
| Calibration | Platt sur le score, ajusté sur la validation (préféré à l'isotone en CV) |
| Décision | Accepté si PD ≤ 11,90 % (80 % d'acceptation, D9) ; étude manuelle jusqu'à 14,88 % ; refusé au-delà |

## Performance (bloc test)

| Mesure | Valeur |
|---|---|
| Gini [IC 95 %] | 0,505 [0,491 ; 0,519] |
| KS | 0,377 |
| Brier / Brier Skill Score | 0,0686 / 0,075 |
| PD moyenne / taux observé | 1,001 |
| Hosmer-Lemeshow | χ² = 14,3, p = 0,07 |
| Classes de risque | 10, monotones, 1 rejet binomial à 1 % (sens prudent) |
| PSI du score vers la nouvelle population | 0,004 |
| Gain vs legacy simulé | +28,2 pts de Gini ; profit × 2,8 à 80 % d'acceptation |

## Équité (au cut-off)

| Attribut | Disparate impact | Calibration (PD / observé) |
|---|---|---|
| Sexe | 0,91 (hommes) | femmes 1,07, hommes 0,91 |
| Âge | **0,70** (< 30 ans) | < 30 ans 1,07, 30-49 ans 0,96, ≥ 50 ans 1,04 |

Le sexe est exclu du modèle. L'âge n'a pas été retenu par la sélection, mais il reste reconstituable à partir des variables du modèle (AUC 0,82 pour « moins de 30 ans »).

## Limites et risques

1. **Défaut-proxy** et non défaut au sens de l'art. 178 du CRR ; horizon exact inconnu.
2. **Biais de sélection** : appris sur des acceptés. Un échantillon de contrôle est recommandé pour mesurer le risque de la zone refusée.
3. **Scores externes** (`EXT_SOURCE`) : provenance inconnue, environ la moitié de l'amplitude du score, premier motif de tous les refus. Un modèle de repli est disponible (Gini 0,425).
4. **Segment sans historique bureau** : risque sous-estimé de 15 %, à surveiller en priorité.
5. **Moins de 30 ans** : disparate impact 0,70 et PD surestimée de 7 %. Arbitrage soumis au comité (P9-2).
6. **Out-of-time** simulé uniquement : un backtesting réel est requis dès la première cohorte à 12 mois.

## Conformité

| Texte | Réponse |
|---|---|
| EBA/GL/2020/06 | Modèle compris (grille publique), explicable (motifs), suivi (plan de monitoring) |
| RGPD art. 22 | 3 motifs par refus, étude manuelle des cas limites, recours humain |
| CCD2 art. 18 | Pas de catégorie particulière de données ; sexe et entourage social exclus |
| AI Act (haut risque, au 02/12/2027) | Documentation technique (ce dossier), journal d'inférence, contrôle humain, versionnement, robustesse testée |

## Maintenance

- **Dérive** : mensuelle (PSI du score et des variables, manquants, acceptation).
- **Backtesting** : trimestriel dès 12 mois de recul.
- **Recalibrage** si la calibration est en rouge et le Gini préservé ; **refonte** si le Gini est en rouge ou si au moins 3 variables ont un PSI en rouge ([11_monitoring](11_monitoring.md)).
