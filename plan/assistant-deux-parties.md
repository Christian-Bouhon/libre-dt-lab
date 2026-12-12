# Assistant IA — plan en deux parties

## Principe

- **Partie 1** optimise l'assistant **par image**, dans la chambre noire et la table
  lumineuse. C'est un produit complet, livrable, et on peut s'arrêter là.
- **Partie 2** ajoute l'intelligence **par collection** : groupes de prise de vue,
  job long, reprise, rapport. Elle est strictement additive.

Règle d'or : la Partie 2 dépend de la Partie 1, jamais l'inverse. Si on abandonne
la Partie 2, `main` reste un produit cohérent, sans code mort ni promesse
inachevée.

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
5. Les tests passent, la doc ne parle que de la Partie 1.
6. Aucun code, aucune clé, aucun texte de la Partie 2 n'est présent dans `main`.

À ce moment-là, on peut taguer **1.2.0** et s'arrêter. Le produit est complet :
assistant conversationnel plus rapide, chemin local, lot de 100 images fiable,
statut expérimental assumé.

## Ce que la Partie 1 ne fait pas

- Pas de regroupement par prise de vue.
- Pas de plan par groupe.
- Pas de reprise de job après crash.
- Pas de garantie 500 images.
- Pas d'apprentissage des préférences.
- Pas de revue et tri après correction assistée.

Ces éléments appartiennent à la Partie 2. La Partie 1 ne doit pas en dépendre.

---

# Partie 2 — Automatisation industrielle

## Objectif

Traiter une sélection de plusieurs centaines d'images avec une base neutre,
cohérente et réversible, sans intervention, puis faciliter le tri. Le modèle
lourd n'est plus nécessaire : le code décide, le petit modèle éclaire au niveau
des groupes.

## Lots

| Lot | Contenu | Livrable |
|---|---|---|
| **P2.0** | Banc 500 images, extrapolation | budget temps et goulets |
| **P2.1** | Job persistant : reprise, ETA, 500+, erreurs isolées, rapport | lot long fiable |
| **P2.2** | Groupes de prise de vue, image de référence médiane | 5-20 groupes pour 500 images |
| **P2.3** | Plan par groupe + offsets par image, bornes et garde-fous | cohérence de collection |
| **P2.4** | Analyste léger optionnel sur les références | <= 20 appels pour 500 images |
| **P2.5** | Tri après correction assistée : tags, label, collection, rapport | exceptions repérées en < 5 min |
| **P2.6** | Apprentissage du tri : biais, récence, ancres | le lot suivant reprend vos corrections |
| **P2.7** | Versionnage, doc, release | 1.3.0 ou bêta |

## Détail

### P2.1 — Job persistant (2 sem.)

- `assistant_job.c` : fichier de job versionné dans le cache.
- Reprise après arrêt, annulation, progression, ETA.
- Paquets de 100, sans retraiter les images déjà faites.
- Une erreur n'arrête jamais le job.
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

## Contrat de non-couplage

1. La Partie 2 vit sur la branche `assistant-batch`, jamais à moitié dans `main`.
2. Elle n'ajoute que des fichiers nouveaux et un seul point d'intégration dans la
   table lumineuse, derrière `plugins/assistant/batch_enabled`.
3. Elle ne modifie ni le comportement du chat, ni les textes des Préférences, ni
   les clés de configuration de la Partie 1.
4. Elle réutilise l'API du socle ; si elle a besoin d'une fonction, elle l'ajoute,
   elle ne change pas la sémantique existante.
5. Elle utilise ses propres fichiers de cache ; aucun changement de schéma DB.
6. Si on abandonne, on supprime la branche. `main` reste la 1.2.0, intacte.

## Ordre et jalons

```text
Partie 1 : P1.0 -> P1.1 -> P1.2 -> P1.3 -> P1.4 -> P1.5 -> P1.6 -> 1.2.0
Partie 2 : P2.0 -> P2.1 -> P2.2 -> P2.3 -> P2.4 -> P2.5 -> P2.6 -> P2.7 -> 1.3.0
```

Jalon d'arrêt : à la fin de P1.6, on peut publier et ne jamais ouvrir la Partie 2.
Le produit reste cohérent.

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
| Temps sans débruitage | < 30 min |
| Clipping ajouté | 0 |
| Reprise après arrêt | oui |
| Tri des exceptions | < 5 min |

## Décisions à confirmer

1. Partie 1, lot : limite à 100 images (recommandé) ou on reste à 10 par défaut ?
2. Partie 1, chemin rapide : activé pour toutes les intentions reconnues, avec un
   bouton « forcer le modèle » (recommandé) ?
3. Partie 1, journal : on l'inclut (P1.5) ou on le repousse en Partie 2 ?
4. Partie 2, corrections techniques : profil d'objectif et débruitage ISO inclus,
   ou option séparée ?
5. Partie 2, images déjà éditées : ignorer (recommandé) ou ajouter à la suite ?
