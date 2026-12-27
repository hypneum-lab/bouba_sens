# Note de reprise pour les agents Bouba

Cette note oriente le travail méthodologique. `AGENTS.md`, les ADR et le manuscrit gardent autorité pour le statut du projet.

## État à préserver

La soumission TMLR reste bloquée selon ADR-0019 et ADR-0024. B-1 est un non-test dans le régime où le réseau n'apprend pas. B-2 est non testable dans les régimes documentés. B-3 ne doit pas être présenté comme un invariant architectural ou comme un résultat positif sans décision PI. Les affirmations retirées de §5.5 ne doivent pas revenir sous forme d'une tendance ou d'une autre lecture des mêmes cellules.

## Reprise méthodologique

1. Commencer par `AGENTS.md`, l'index `docs/adr/README.md` et les dernières décisions citées dans `STATUS.md` ou le manuscrit.
2. Pour toute nouvelle expérience, fixer avant le calcul l'unité indépendante, le témoin apparié, les exclusions, la règle de décision et la couverture de tests. La règle du dépôt exige plusieurs graines pour toute affirmation empirique.
3. Régénérer les rapports numériques et figures depuis leurs données sources avec les scripts du dépôt. Ne pas éditer à la main `reports/*.json` ni les figures.
4. Rapporter séparément apprentissage, réussite de la tâche, stabilité à la lésion et récupération après restauration. Une seule de ces mesures ne démontre pas les autres.

Les analyses P1bis de mémoire associative ne valident aucun invariant de Bouba et ne lèvent pas le verrou de soumission. Une contribution éventuelle à la note de méthode Hypneum doit rester une observation de méthode explicitement datée, reliée aux pièces locales et examinée selon les règles de ce dépôt.
