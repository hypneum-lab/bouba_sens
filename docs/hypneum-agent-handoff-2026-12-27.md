# Note de reprise pour les agents Bouba

Cette note oriente le travail méthodologique. `AGENTS.md`, les ADR et le manuscrit gardent autorité pour le statut du projet.

## État à préserver

La soumission TMLR reste bloquée selon ADR-0019 et ADR-0024. B-1 est un non-test dans le régime où le réseau n'apprend pas. B-2 est un non-test sur le monde gaussien et le pont CC-film dans ce régime, et n'est pas mesurable sur le pont Studyforrest (sonde à classe unique ; la sonde stratifiée par classe échoue au critère d'apprentissage sur 10/10 graines). Pour B-3, l'essai distinct avec réseau apprenant n'a détecté aucune interaction lésion × requête ($p=0.49$) ni asymétrie attribuable à la lésion ; le mock reste non concluant. Ne pas présenter B-3 comme un invariant architectural ni comme un résultat positif. Les affirmations retirées de §5.5 ne doivent pas revenir sous forme d'une tendance ou d'une autre lecture des mêmes cellules.

## Reprise méthodologique

1. Commencer par `AGENTS.md`, l'index `docs/adr/README.md` et les dernières décisions citées dans `STATUS.md` ou le manuscrit.
2. Pour toute nouvelle expérience, fixer avant le calcul l'unité indépendante, le témoin apparié, les exclusions, la règle de décision et la couverture de tests. La règle du dépôt exige plusieurs graines pour toute affirmation empirique.
3. Régénérer les rapports numériques et figures depuis leurs données sources avec les scripts du dépôt. Ne pas éditer à la main `reports/*.json` ni les figures.
4. Rapporter séparément apprentissage, réussite de la tâche, stabilité à la lésion et récupération après restauration. Une seule de ces mesures ne démontre pas les autres.

Les analyses P1bis de mémoire associative ne valident aucun invariant de Bouba et ne lèvent pas le verrou de soumission. Une contribution éventuelle à la note de méthode Hypneum doit rester une observation de méthode explicitement datée, reliée aux pièces locales et examinée selon les règles de ce dépôt.

## Retrouver la portée des essais · 28 décembre 2026

Lire [l’ADR sur le régime par défaut](adr/0024-erratum-default-regime-does-not-learn.md)
avant de reprendre les tableaux historiques. Pour [l’essai B-3](milestones/2026-10-27-b3-lesion-interaction-results.md),
indiquer le monde testé, le contrôle d’apprentissage et l’interaction
mesurée. Une interaction non détectée ne constitue pas un test
d’équivalence. Garder le résultat gaussien séparé du monde simulé mock.

## Schéma de lecture · 2026-12-28

```mermaid
flowchart TD
    A["Vérifier l’apprentissage"] --> B["Critère manqué"]
    A --> C["Critère atteint"]
    B --> D["Limiter le constat au régime testé"]
    C --> E["Tester l’interaction entre lésion et requête"]
```

[Retour au projet](../README.md) · [Logo (SVG)](assets/hypneum-logo.svg)
