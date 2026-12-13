# Assistant IA — plan en deux parties

## Principe

- **Partie 1** optimise l'assistant **par image**, dans la chambre noire et la table
  lumineuse. C'est un produit complet et livrable en soi.
- **Partie 2** ajoute l'intelligence **par collection** : groupes de prise de vue,
  job long, reprise, rapport. Elle est strictement additive.

Règle d'or : la Partie 2 dépend de la Partie 1, jamais l'inverse. Tout ajout de
Partie 2 entre par `main` derrière un interrupteur éteint par défaut, documenté
et testé, de sorte qu'une Partie 2 inachevée ne dégrade jamais le produit livré.

## Décision de processus (2026-12-13)

**Un seul tronc : `main`.** La branche `assistant-batch` a servi au démarrage du
projet puis a été fusionnée dans `main` avant la 1.1.9 ; son HEAD
(`ccccd5d899`) n'a plus rien d'unique et elle n'est plus utilisée. On ne revertera
pas non plus le code de Partie 2 déjà présent : la chirurgie de branche est
exclue par `plan/stabilisation-avant-p2.0.md`.

- `main` est poussée sur GitHub : c'est le canal de distribution suivi par des
  utilisateurs. Elle doit rester utilisable et ne promettre que ce qui existe.
- La **1.2.0** est repoussée à **début 2027** et contiendra l'ensemble du projet
  terminé, pas seulement la Partie 1.
- Les lots de Partie 2 déjà livrés (P2.2, P2.3, P2.5) restent dans `main` et
  sont traités comme livrés, avec leurs réserves documentées.

Conséquence sur chaque poussée : build Release et `ctest` verts, fonctions
expérimentales éteintes par défaut, notes de version limitées au réel.

---

# Partie 1 — Optimiser l'assistant conversationnel

## Objectif

Rendre l'assistant actuel plus rapide, plus prévisible et moins dépendant d'un
gros modèle, sans changer son rôle : une image, une demande, une proposition
revue, un apply/revert. Il fonctionne déjà en chambre noire et en table
lumineuse ; on fiabilise les deux.

## Lots

| Lot | Contenu | Livrable |
|---|---|---|
| **P1.0** | Banc de mesure : 3 images x 5 requêtes, latence, taille de prompt, validité, revert | tableau de référence |
| **P1.1** | Libellé « expérimental » dans les Préférences | note visible, traduction, release notes |
| **P1.2** | Régime du prompt : menu compact, un exemple, historique 1 tour, budget de sortie réduit, `auto_refine` désactivé par défaut | prompt < 2,5 Ko, p95 -30 à -50 % |
| **P1.3** | Chemin rapide déterministe : stats + EXIF + intention -> plan borné, avant le LLM | 70-80 % des demandes courantes sans modèle |
| **P1.4** | Lot existant durci : 100 images, progression, ETA, erreurs isolées, rapport, stop/revert | lot de 100 images fiable |
| **P1.5** | Journal local optionnel des décisions (appliqué/ignoré/annulé), sans apprentissage | observabilité, pas de changement de comportement |
| **P1.6** | Tests, doc, traductions, release notes, build Release | version 1.2.0 |

État au 2026-12-13 : les six lots sont livrés. P1.0 a produit les timers `-d ai`
et un banc headless (`bench_assistant`), avec une campagne de 500 images à
1,16 s/image en moyenne. P1.5 est le journal local (`e694adc05e`).

## Détail

### P1.0 — Mesure (1 j)

- Instrumenter `_worker_thread` et `dt_assistant_chat` : octets du prompt, durée
  stats, durée HTTP, durée parsing, résultat.
- Rejouer les mêmes requêtes sur les mêmes images.
- Critère : on connaît le coût réel avant de toucher au prompt.

### P1.1 — « Expérimental » (0,5 j)

- En haut de l'onglet Assistant, avant la case d'activation, une note courte :
  `experimental: the conversational assistant is a preview; its suggestions and the module list may change.`
- Traduction dans `po/fr.po`, entrée `RELEASE_NOTES.md`.
- Aucun texte des Préférences ne parle de lot, de nuit ou de groupes.
- Critère : l'utilisateur voit le statut, rien d'autre ne change.

### P1.2 — Prompt et budget (3-5 j)

- Découper `dt_assistant_system_prompt` en **core** + **menu** limité aux 3-5
  modules pertinents, 2 paramètres chacun.
- Un seul exemple travaillé.
- Historique : 1 tour au lieu de 3.
- `num_predict` 512-768 au lieu de 2048 ; `num_ctx` calculé.
- `auto_refine` désactivé par défaut (option conservée).
- Recommandation d'un petit modèle 3-8B dans la doc ; qwen4 reste utilisable.
- Critère : prompt < 2,5 Ko, validité des plans égale ou meilleure, latence en
  forte baisse.

### P1.3 — Chemin rapide déterministe (1,5 sem.)

Nouveau `src/common/assistant/assistant_candidates.c/.h`.

- Entrées : statistiques, EXIF, intention, préférences.
- Sortie : `dt_assistant_plan_t`, avec les mêmes bornes et la même validation que
  le LLM.
- Utilisé d'abord par le bouton d'analyse, puis par le lot de la table lumineuse.
- Si le plan est vide ou peu sûr, on appelle le LLM comme aujourd'hui.
- Tests unitaires avec des statistiques synthétiques.
- Critère : 70-80 % des demandes classiques traitées en < 100 ms, sans serveur ;
  le LLM reste le recours pour le reste.

C'est l'optimisation principale de la Partie 1. Elle est utile seule, et elle
servira de base à la Partie 2.

### P1.4 — Lot existant durci (1 sem.)

On garde le lot actuel : un plan par image, LLM si nécessaire.

- Limite portée à 100 images (configurable).
- Progression + ETA.
- Erreur par image isolée, consignée, sans arrêt global.
- Rapport final dans le panneau : traitées, ignorées, échouées, raisons.
- Stop et revert déjà en place, à vérifier sur 100 images.
- Critère : 100 images, aucun plantage, toutes les erreurs visibles, revert complet.

### P1.5 — Journal local (0,5-1 sem., optionnel)

- `~/.cache/libre-dt-lab/assistant/feedback.jsonl` : horodatage, hash d'image,
  plan, issue.
- Interrupteur dans les Préférences, bouton d'effacement.
- Aucun apprentissage en Partie 1 : c'est de l'observation.
- Critère : journal lisible, aucune donnée sensible, comportement inchangé.

### P1.6 — Finition (1 sem.)

- Tests unitaires et test GUI de fumée.
- Mise à jour de `dev-doc/AI_ASSISTANT.md`.
- `RELEASE_NOTES.md`, `po/fr.po`.
- Build Release, vérification de la chambre noire et de la table lumineuse.

## Définition de fin de la Partie 1

1. L'onglet Assistant est marqué expérimental.
2. Une demande courante peut être traitée sans modèle, en < 100 ms.
3. Le prompt est < 2,5 Ko et la latence a baissé de façon mesurable.
4. Un lot de 100 images va au bout, avec rapport et revert.
5. Chaque élément de Partie 2 présent dans `main` est complet, documenté,
   éteint par défaut, et sans promesse non tenue.
6. Build Release et `ctest` verts sur le dernier commit poussé.

La Partie 1 est livrée (2026-12-13). La **1.2.0** n'est plus son jalon d'arrêt :
elle est repoussée à début 2027 et couvre l'ensemble du projet. Le jalon de
sûreté reste : à chaque poussée, `main` doit pouvoir être publiée en l'état.

## Ce que la Partie 1 ne fait pas

- Pas de reprise de job après arrêt (P2.1, à brancher).
- Pas de garantie 500 images (P2.1).
- Pas d'apprentissage des préférences (P2.6).
- Le tri après correction (tag, label, collection, rapport d'exceptions) est
  livré en Partie 2, cf. P2.5.

Le regroupement par prise de vue, le plan par groupe et le tag de tri ne sont
plus dans cette liste : ils sont livrés dans `main`, derrière un interrupteur.

Ces éléments appartiennent à la Partie 2. La Partie 1 ne doit pas en dépendre.

---

# Partie 2 — Automatisation industrielle

## Objectif

Traiter une sélection de plusieurs centaines d'images avec une base neutre,
cohérente et réversible, sans intervention, puis faciliter le tri. Le modèle
lourd n'est plus nécessaire : le code décide, le petit modèle éclaire au niveau
des groupes.

## Lots

| Lot | Contenu | État au 2026-12-13 |
|---|---|---|
| **P2.0** | Banc 500 images, extrapolation | fait : `bench_assistant`, 579,5 s pour 500 images |
| **P2.1** | Job persistant : reprise, ETA, 500+, erreurs isolées, rapport | fait : reprise, ETA et rapport par image (schéma 4, relit les jobs 2 et 3) ; reste la validation 500 images |
| **P2.2** | Groupes de prise de vue, image de référence médiane | fait (`assistant_series.c`) |
| **P2.3** | Plan par groupe + offsets par image, bornes et garde-fous | fait : delta borné depuis la valeur courante de chaque image, garde-fou « pas d'exposition positive si clipping » testé ; reste le contrôle visuel sur 30 images |
| **P2.4** | Analyste léger optionnel sur les références | fait |
| **P2.5** | Tri après correction assistée : tags, label, collection, rapport | fait : tag, label, preset de collection, rapport (applied/failed/unchanged, fortes/faible confiance), revert du lot interrompu ; reste la validation « exceptions en < 5 min » |
| **P2.6** | Apprentissage du tri : biais, récence, ancres | non commencé (journal en place) |
| **P2.7** | Versionnage, doc, release | partiel : `schema_version` et `catalog_hash` présents, jobs invalides rejetés ; doc alignée |

## Détail

### P2.1 — Job persistant (2 sem., décision : brancher)

Décidé le 2026-12-13 : on branche la reprise plutôt que de retirer la promesse.

- `assistant_job.c` : fichier de job versionné, écrit et **relu** au démarrage
  du panneau (`_resume_probe` dans `ai_assistant.c`).
- Reprise branchée : les images `done` sont ignorées, les `failed` remises en
  `pending`, les images hors bibliothèque marquées `skipped` ; un bouton
  `Resume (n/total)` apparaît si des images restent.
- Job invalidé si `schema_version` ou `catalog_hash` ne correspond plus.
- `RELEASE_NOTES.md` et `dev-doc/AI_ASSISTANT.md` ont été alignés sur le
  comportement réel.
- Rapport par image persisté : `outcome` (`applied`, `no_change`, `rejected`,
  `failed`, `skipped`) et `reason` (`plan_invalid`, `apply_failed`,
  `stats_unavailable`, `image_missing`, …), en codes anglais stables, à côté de
  la note traduite et des drapeaux `strong` / `low_confidence`.
- Schéma 4, rétro-compatible : les jobs 2 et 3 sont relus avec les champs
  absents laissés vides ; seuls les schémas < 2 et > 4 sont refusés.
- Reste : validation 500 images avec reprise au milieu.
- Critère : 500 images, reprise au milieu, rapport complet.

### P2.2 — Groupes de prise de vue (1,5 sem.)

- `assistant_series.c` : écart horaire, boîtier, objectif, plage ISO, lumière.
- Référence = image médiane du groupe.
- Critère : groupes pertinents sur un vrai shoot, sans intervention.

### P2.3 — Plan de groupe et offsets (1,5 sem.)

- Un plan par groupe, réutilisant `assistant_candidates.c` de la Partie 1.
- Par image, uniquement des offsets bornés : exposition, ombres, hautes lumières,
  dominante.
- Garde-fous : pas d'exposition positive si clipping, plafonds de delta, image
  signalée si les stats sont invalides.
- Fait : `assistant_series.c` refuse tout offset d'exposition positif quand
  l'image clippe déjà (`clip_high_pct > 0,5` ou `luma_p99 > 0,995`, mêmes seuils
  que `assistant_stats.c`), tout en laissant passer les offsets négatifs.
  Couvert par `test_offsets_no_positive_when_clipping`.
- Reste : rien sur le code ; il faut le critère visuel « 30 images d'un groupe
  se ressemblent ».
- Critère : 30 images d'un groupe se ressemblent, aucun clipping ajouté.

### P2.4 — Analyste léger (1 sem.)

- Uniquement sur la référence de groupe : scène, lumière, sujet, problèmes.
- Petit modèle 3-8B, sortie courte ; le code transforme le diagnostic en plan.
- Si le serveur est absent, le lot tourne en déterministe.
- Critère : <= 20 appels pour 500 images.

### P2.5 — Tri après correction assistée (1 sem.)

- Tag `assistant/pretreated`, label couleur, collection « prétraité ».
- Rapport : traitées, ignorées, échouées, corrections fortes, confiance faible.
- Bouton « annuler tout le lot ».
- Critère : les exceptions sont trouvées en < 5 min.

### P2.6 — Apprentissage (1 sem.)

- Les corrections et décisions du tri alimentent des biais par module/paramètre et
  par condition.
- Récence, bornes, opt-in, remise à zéro.
- Les corrections d'un groupe deviennent des ancres pour le suivant.
- Critère : le lot suivant reprend les corrections, sans dépasser les bornes.

### P2.7 — Durcissement (0,5 sem.)

- `schema_version`, `catalog_hash`, invalidation des anciens jobs et biais.
- Documentation et release notes.

## Définition de fin de la Partie 2

1. 500 images traitées avec reprise et rapport.
2. Un plan par groupe, des offsets par image, cohérence vérifiée.
3. Aucun clipping ajouté, revert complet.
4. Analyste optionnel ; le lot fonctionne sans modèle.
5. Tag et collection pour le tri.
6. Fonctionnalité derrière un interrupteur, activée seulement quand elle est prête.

---

## Contrat d'intégration

La branche `assistant-batch` n'est plus le lieu de développement de la Partie 2 :
elle a été fusionnée dans `main` avant la 1.1.9 et son HEAD (`ccccd5d899`) n'a
plus rien d'unique. Le contrat porte donc sur `main`.

1. Tout ajout de Partie 2 arrive par `main`, derrière un interrupteur éteint par
   défaut (`plugins/assistant/batch_enabled`, `plugins/assistant/journal`, ou un
   interrupteur dédié).
2. Aucun lot n'est intégré à moitié : un fichier présent est complet, testé et
   documenté, ou il n'est pas présent.
3. La Partie 1 garde la priorité fonctionnelle : le chat, la table lumineuse par
   image et les textes existants ne changent pas de comportement sans une note
   de version.
4. La Partie 2 réutilise l'API du socle ; si elle a besoin d'une fonction, elle
   l'ajoute, elle ne change pas la sémantique existante.
5. Elle utilise ses propres fichiers de cache ; aucun changement de schéma DB.
6. Chaque poussée sur `main` est un état publiable : build Release et `ctest`
   verts, aucune promesse que le code ne tient pas.

## Ordre et jalons

```text
main : P1.0 -> P1.6                              (livrés)
       P2.1 -> P2.3 -> P2.5 -> P2.6 -> P2.7      (en continu, même tronc)
       1.2.0 : début 2027, projet complet
```

Jalon de sûreté : à chaque poussée, `main` peut être publiée en l'état. Un lot
inachevé reste éteint et absent des notes de version. La 1.2.0 n'est taguée
qu'une fois le projet complet.

## Métriques

| Partie 1 | Cible |
|---|---|
| Prompt | < 2,5 Ko |
| Demandes courantes sans modèle | >= 70 % |
| Latence p95 | -30 à -50 % |
| Lot de 100 images | fiable, rapporté, réversible |
| Plans valides | >= 99 % |

| Partie 2 | Cible |
|---|---|
| Appels modèle pour 500 images | <= 20 |
| Temps sans débruitage | < 30 min (mesuré : 9,7 min au banc) |
| Clipping ajouté | 0 |
| Reprise après arrêt | oui (à brancher en P2.1) |
| Tri des exceptions | < 5 min |

## Décisions à confirmer

1. P2.3, offsets : sémantique absolue ou delta depuis la valeur courante ? —
   **tranché le 2026-12-13 : delta depuis la valeur courante**. Le plan de
   groupe est lu comme un écart par rapport aux réglages de l'image de
   référence, puis cet écart est appliqué aux réglages courants de chaque
   image (`dt_assistant_series_rebase_json()`), qui garde ainsi sa propre base.
2. P2.3, garde-fou : bloquer l'exposition positive au-delà d'un `clip_high_pct`
   donné ? — **tranché le 2026-12-13 : oui**, `clip_high_pct > 0,5` ou
   `luma_p99 > 0,995` bloque tout offset d'exposition positif.
3. P2.1, invalidation : quel critère quand le catalogue a changé
   (`catalog_hash`, `schema_version`) ?
4. Partie 2, corrections techniques : profil d'objectif et débruitage ISO inclus,
   ou option séparée ?
5. Partie 2, images déjà éditées : ignorer (recommandé) ou ajouter à la suite ?

Décisions closes : limite de lot à 100 (max 1000) ; chemin rapide activé pour
les intentions reconnues ; journal local inclus en Partie 1 (P1.5).
