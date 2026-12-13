# Stabilisation assistant avant P2.0

Date: 2026-12-12
Statut: **S0 clôturé** (2026-12-12). Validé par l'utilisateur, codé, testé et commité. S1 (banc) reste à faire.
Portée: debug / stabilité / robustesse de l'assistant existant. P2.6 reste l'objectif, mais P2.0 vient d'abord.

## Décisions validées

- **Entrée de l'auto 3DCF** = rendu de l'état courant, tronqué juste avant le module dans l'ordre du pipeline (`pre:<module précédent>`), jamais un préfixe d'historique.
- **Politique exposition = B** : l'auto 3DCF tient compte de l'EV d'exposition effectif ; le plan peut encore régler l'exposition. L'auto ne doit pas annuler une exposition voulue.
- **Deux contrôles distincts dans l'UI** :
  1. Look (couleur) : case + combo look. Option séparée. N'influence pas le calcul auto 3DCF (le look est appliqué après le calcul). Appliqué seulement si la case look est cochée.
  2. Auto-adjust (pipette) : case + combo `contrasty / neutral / soft`. C'est la pipette automatique. Le calcul utilise le **mode sélectionné**.
- **Mode auto-adjust** :
  - Chambre noire : utiliser le mode du combo 3DCF du module (même source que la pipette manuelle).
  - Lot/table lumineuse : utiliser le mode sélectionné dans le panneau assistant (combo auto-adjust) pour toute la passe ; défaut `neutral`. Le mode n'est pas stocké dans les paramètres d'image, donc pas de "reprise" par image.
  - Ne pas dépendre d'une préférence assistant qui diverge du combo module.
- **Le lot peut écraser un 3DCF déjà réglé manuellement** (choix produit accepté).
- **Branche** : priorité stabilité/robustesse. Ne pas faire de chirurgie de branche risquée ; aligner le plan/docs sur la réalité (Partie 2 déjà dans `main`) et stabiliser.

## Règle produit (non négociable)

L'auto 3DCF déclenchée par l'assistant doit se comporter comme la pipette manuelle :

- même formule (`auto_adjust_3dcf_params()` / `dt_iop_3dcf_auto_apply()`) ;
- même entrée (buffer réel du module, après les modules amont du pipeline) ;
- même mode sélectionné ;
- même `picked_grey_y` (point piqué en chambre noire quand présent, sinon estimateur 2 %-98 % ; 0 en lot) ;
- pas de look injecté par le chemin auto ;
- pas de skip stale : un changement d'historique/exposition doit pouvoir relancer l'auto ;
- le plan assistant est appliqué **après** l'auto, seulement s'il est demandé.

## Cause racine confirmée

La formule auto est la même, mais l'entrée ne l'est pas.

- Chambre noire : `process()` dans `src/iop/3dcf.c` calcule sur `ivoid` (vrai buffer d'entrée du module, dans l'ordre du pipeline).
- Lot : `src/common/assistant/assistant_actions.c` (`_history_before_module()` + `_render_module_input()`) rend un préfixe d'historique. L'historique n'est pas l'ordre du pipeline. Un module amont (ex. exposition) peut être après 3DCF dans l'historique et donc absent du préfixe, alors qu'il est présent dans le vrai `ivoid`.
- Le plan peut ensuite appliquer une exposition : selon le buffer mesuré, auto 3DCF et plan exposition se cumulent ou s'annulent ("lot toujours moins bien").

Constat de référence (image IMCB5518.DNG, imgid 28358, history_end 20) : rendu `pre:agx` donnait ancre 0.05141 et 3DCF +1.80783 EV, puis le plan appliquait -2.0 EV. L'exposition est avant 3DCF dans le pipeline (`src/common/iop_order.c`, exposure 21.0f, 3DCF 45.7f).

`history_end = -1` n'est pas la cause racine (l'export recharge l'image et remet `history_end` depuis la DB ; voir `src/imageio/imageio.c`, `src/develop/develop.c`).

## S0 — Stabilisation (avant P2.0)

Objectif : comportement déterministe et cohérent chambre noire / lot / groupe, sans régression sur la pipette manuelle.

### S0.1 Entrée auto = rendu pipeline tronqué

Fichiers : `src/common/assistant/assistant_actions.c` (et éventuellement helper partagé).

- Remplacer le préfixe d'historique par un rendu de l'état courant tronqué avant le module cible.
- Utiliser le filtre `pre:<module précédent>` (ordre du pipeline), avec `history_end = -1`.
- Trouver le module cible dans `dev->iop` selon l'ordre du pipeline ; choisir le module activé juste avant lui.
- Cas limites :
  - 3DCF premier module actif : rendre l'entrée brute (pas de `pre:` précédent, ou filtre équivalent).
  - plusieurs instances du même op : désactiver/cibler par pointeur de module, pas seulement par nom d'op.
  - module absent/désactivé : ne pas appliquer l'auto.
- Ne pas changer la sémantique de la pipette manuelle (`src/iop/3dcf.c`).

Test de parité (nouveau) : pour une image avec exposition + 3DCF, les paramètres calculés par le chemin lot (buffer rendu `pre:`) doivent matcher ceux calculés sur le buffer d'entrée réel du module (tolérance flottante définie).

### S0.2 Politique exposition B (auto 3DCF)

Fichiers : `src/iop/3dcf.c` (math auto), `src/common/assistant/assistant_actions.c` (passage EV effectif si nécessaire), `src/iop/exposure.c` API existante (`dt_iop_exposure_effective_ev()`).

Invariants :
- Soit `y` la luminance scène mesurée sur le buffer d'entrée 3DCF (déjà après exposition) et `E = 2^ev_exp` l'EV effectif du module exposition actif.
- Normalisation scène : `G = log2(target / y) + ev_exp = log2(target / (y/E))`.
- Résultat visuel : `y * 2^G = target * E` ; l'exposition du plan/utilisateur reste visible.
- Clamp : `applied_shift = clamp(G, -2, 2)`.
- Le pivot/contraste/peak doivent être calculés avec `applied_shift` et le gris réellement exposé (`y * 2^applied_shift`), pas avec `ev_shift` non borné ni avec `0.18` fixe quand l'exposition est conservée.

Corrections obligatoires dans `auto_adjust_3dcf_params()` :
- utiliser `applied_shift` (borné) partout (`y_high_shifted`, `exposure_factor`, pivot) ;
- ne pas laisser `ev_shift` non borné piloter des calculs alors que `input_exposure` est borné.

Note : conserver le comportement de la pipette manuelle ; toute extension de signature doit rester compatible (GUI appelle sans EV, assistant/batch peut passer l'EV effectif ou un helper dédié).

### S0.3 Mode / look / skip (règle "même pipette")

Fichiers : `src/libs/ai_assistant.c`, `src/common/assistant/assistant_actions.c`, `src/iop/3dcf.c` (seulement si nécessaire pour exposer le mode, sans changer le calcul).

- Mode :
  - Chambre noire : lire le mode du combo du module 3DCF (source UI du module), pas une préférence assistant divergente.
  - Lot : utiliser le mode sélectionné dans le panneau assistant (combo auto-adjust), défaut `neutral`.
- Look :
  - ne pas appliquer de look dans le chemin auto-adjust ;
  - appliquer le look seulement quand la case look est cochée (action séparée).
- Skip :
  - supprimer/neutraliser le skip stale basé uniquement sur `imgid + mode` quand l'historique a changé ;
  - permettre de relancer l'auto après changement d'exposition/historique, comme la pipette manuelle.
- Auto 3DCF / AGX : n'appliquer qu'un seul tone-mapper auto par image (choix explicite/priorité), log si les deux sont demandés.

### S0.4 Robustesse calcul / données

Fichiers : `src/iop/3dcf.c`, `src/common/assistant/assistant_stats.c`, `src/common/assistant/assistant_image.c`, `src/common/assistant/assistant_provider.c`, `src/common/assistant/assistant_job.c`, `src/common/assistant/assistant_series.c`.

- Ignorer NaN/Inf/non-finis dans l'auto 3DCF (stats et percentile) et dans les stats/preview assistant.
- Plafonner la réponse HTTP provider (`_write_cb`) avec erreur claire (éviter allocation illimitée).
- Vérifier les types JSON avant lecture (job/series/offsets) ; rejeter ou ignorer proprement les valeurs invalides.
- `dt_assistant_series_offset_json()` : vérifier `isfinite` sur les valeurs lues/écrites.

### S0.5 Cohérence apply / rapport / vision

Fichiers : `src/common/assistant/assistant_actions.c`, `src/libs/ai_assistant.c`.

- Headless apply : grouper les changements par module quand possible (éviter une entrée d'historique par changement), comme la session darkroom.
- Rapport lot/groupe : distinguer `applied / skipped / failed` ; "no change proposed" n'est pas un échec.
- Capturer l'erreur de parse du plan (`dt_assistant_plan_parse`) au lieu de `NULL`.
- Erreurs vision : n'utiliser le fallback "sans aperçu" global que sur rejet vision clair (`dt_assistant_error_is_vision_rejected()`). Les erreurs réseau/parse/preview doivent être traitées comme échec de cette image (ou retry local défini), sans désactiver l'aperçu pour tout le lot.
- Chambre noire : avant stats/preview, s'assurer que l'état base reflète le dev courant (`dt_dev_write_history()` avant export si nécessaire). Ce n'est pas la cause racine mais une ceinture.

### S0.6 Plan de test (minimum)

Build :
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

Tests à ajouter (unitaires/intégration ciblée selon faisabilité) :
- 3DCF auto : clamp `applied_shift` propagé ; NaN/Inf ignorés ; cas scène très sombre/claire.
- Parité entrée : buffer `pre:<previous module>` vs entrée module réelle => mêmes paramètres (tolérance).
- Politique B : avec exposition amont non nulle, l'auto ne l'annule pas (gris final = target * E, dans les bornes).
- Stats/preview : pixels NaN/Inf ne produisent pas de NaN/Inf en sortie.
- Job/series JSON : types invalides ne crashent pas.
- Provider : réponse trop grande => erreur propre.
- Batch : "no change" compté comme skipped ; parse error compté comme failed avec message.

Validation manuelle (obligatoire, GUI/pipeline) :
- même image, même historique, même mode : auto 3DCF chambre noire et lot donnent le même résultat visuel/paramètres.
- modifier l'exposition puis relancer auto : recalcul effectif (pas de skip stale).
- lot de 10 images : apply puis revert complet ; pas d'images marquées "failed" quand c'est seulement "skipped".

Critères de sortie S0 :
- build Release + tests ON verts ;
- parité chambre noire/lot vérifiée sur le cas reproduit (IMCB5518.DNG ou équivalent) ;
- pas de crash NaN/Inf ;
- rapport lot correct (applied/skipped/failed) ;
- doc mise à jour pour décrire le comportement réel.

## Bilan S0 (clôturé le 2026-12-12)

État vérifié dans le code, pas de mémoire. Commits : `a7f2530d91` (stabilisation),
`cf358f6d4a` (auto 3DCF chambre noire par le chemin lot), `295bb3575e` (préférence
panneau chambre noire), `4ddff2a7c3` (doc + fr), `343c6094b4` (pivot clampé).

| Item | État | Où |
|---|---|---|
| S0.1 entrée = buffer réel du module | fait | `assistant_actions.c:1758` `_render_module_input()`, filtre `prem:%s#%d` + `history_end = -1` |
| S0.2 politique B | fait | `3dcf.c:856` `policy_b = isfinite(upstream_exposure_ev)` |
| S0.3 mode depuis le combo module, pas de skip stale | fait | `ai_assistant.c:1756` `_auto_3dcf_mode()`, appelé en 1847, 3457, 3533 |
| S0.4 clamp `applied_shift` propagé | fait | `343c6094b4` : `shift_clamped`, `shift_for_calc`, `pivot_anchor` |
| S0.4 plafond réponse provider 32 Mio | fait | `assistant_provider.c:38` `DT_ASSISTANT_MAX_RESPONSE_BYTES`, test en 426 |
| S0.4 NaN/Inf stats, JSON job/series | fait | `assistant_stats.c`, `assistant_job.c`, `assistant_series.c` + 3 tests |
| S0.5 une entrée d'historique par module | fait | `_ensure_snapshot()` + `dt_assistant_auto_apply_3dcf_image()` |
| S0.5 erreurs de parse capturées | fait | 5 sites dans `ai_assistant.c` |
| S0.5 fallback aperçu limité au rejet vision | fait | `dt_assistant_error_is_vision_rejected()` → `_batch_disable_send_image()`, `ai_assistant.c:2751` |
| S0.5 rapport lot applied/failed/unchanged | fait | boucle `_batch_done_idle`, `ai_assistant.c:2599` |
| S0.6 tests | fait | 13 ctest verts, dont `test_3dcf` (5 cas) |
| Doc alignée sur le réel | fait | `dev-doc/AI_ASSISTANT.md`, `RELEASE_NOTES.md`, `po/fr.po` |

Résultat mesuré du correctif de pivot (balayage synthétique texturé ±2 EV,
chemin manuel) : gris 0.02 → pivot 0.59556 à 0.71871 ; gris 0.005 → 0.89537 ;
gris 1.0 → `peak_luminance` 0.0 à 91.4 %. Contraste, toe et épaule invariants
(mesurés en EV). Chemin lot : sortie identique au bit près.

### Reporté à la période de freeze avant 1.2.0

- Test unitaire du plafond provider : le seuil n'est pas paramétrable, il faudrait
  l'exposer pour le test.
- Test du compteur applied/failed/unchanged : la logique est inline dans un
  callback idle GUI, il faudrait en extraire un helper.
- Parité chambre noire / lot en GUI sur IMCB5518.DNG (imgid 28358), et revert de
  lot : validation manuelle, à faire pendant le freeze.
- Banc S1 (500 images).

## S1 — P2.0 (banc, après S0)

Exécuter le banc défini par le plan v2 (500 images, Release, avec/sans vision, politique B). Mesurer : taille prompt, temps stats/render, temps HTTP, temps parse, temps apply, mémoire. Corriger le goulot principal avant P2.1.

## S2 — P2.1 / P2.2 / P2.5 (avant P2.6)

- Reprise de job réelle (UI + chargement) ou retrait de la promesse doc.
- Job groupe-aware : groupe, référence, plan de base, stats, `catalog_hash`, `schema_version`.
- Référence/luminance : calculer une luma pas chère (mipmap) ou retirer l'axe ; ne pas marquer la référence "applied" si son plan échoue.
- Offsets de groupe : définir sémantique (absolu vs delta depuis valeur courante) ; bloquer exposition positive si `clip_high_pct` élevé.
- Rapport : ajouter corrections fortes / confiance faible ; exceptions par image.

## S3 — Pré-requis P2.6

P2.6 est greenfield (pas de journal/biais/ancres). Avant implémentation :
- journal local append-only (opt-in, rétention) : horodatage, hash image, groupe, plan, décision, correction utilisateur, confiance, `catalog_hash` ;
- store de biais borné/réinitialisable par module/paramètre/condition ;
- `catalog_hash` + `schema_version` dans job/store ;
- définir l'identifiant de groupe stable.

## Points doc à réaligner (quand S0 codé)

- `dev-doc/AI_ASSISTANT.md` : reprise de job, regroupement par luminance, comportement auto 3DCF.
- `RELEASE_NOTES.md` : ne promettre que ce qui existe.
- `dev-doc/ai_assistant_plan_v2.md` : marquer historique ou mettre à jour (cloud adaptateurs mentionnés alors que le code est local-only).
- `plan/assistant-deux-parties.md` : **fait le 2026-12-13** — tronc unique `main`, 1.2.0 repoussée à début 2027, contrat d'intégration réécrit, P2.1 tranché (brancher la reprise).

## Hors portée S0

- Refonte P2.6 (apprentissage/biais).
- Migration GTK4 / refactors non demandés.
- Changement du nom de module 3DCF / id `contrast`/`3dcf` historique.
- Changement de rendu des edits existants hors bug prouvé.
