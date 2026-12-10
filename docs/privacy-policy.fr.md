# Politique de confidentialité — Libre DT-Lab

_Dernière mise à jour : 10 décembre 2026_

Libre DT-Lab est une application de bureau libre et open source (un fork
expérimental de darktable). Cette politique explique ce que l’application fait
de vos informations. En bref : **Libre DT-Lab ne collecte, ne stocke et ne
transmet aucune donnée personnelle au développeur.** L’assistant IA facultatif
n’envoie des requêtes qu’au serveur de modèles local que vous configurez
(Ollama, LM Studio, vLLM ou llama.cpp).

## Données que nous ne collectons pas

Libre DT-Lab n’a **ni télémétrie, ni analyse d’usage, ni rapport de plantage, ni
compte utilisateur**. Nous ne collectons ni votre nom, ni votre adresse e-mail,
ni votre localisation, ni d’identifiant d’appareil, ni de statistiques d’usage.
Le développeur n’exploite aucun serveur qui reçoit des informations sur vous ou
sur votre utilisation de l’application.

## Données traitées localement

L’application fonctionne entièrement sur votre ordinateur :

* **Vos photos** sont lues dans les dossiers que vous choisissez explicitement.
  Elles ne sont pas envoyées par défaut. Les retouches sont enregistrées dans
  des fichiers annexes (`*.lab.xmp`) et dans une base de données locale.
  L’aperçu IA facultatif est décrit ci-dessous.
* **La configuration et le cache** sont stockés localement dans
  `%APPDATA%\libre-dt-lab` (Windows) ou `~/.config/libre-dt-lab` et
  `~/.cache/libre-dt-lab` (Linux/macOS).
* **Les mots de passe** que vous enregistrez pour des services de publication
  sont stockés uniquement dans le coffre du système d’exploitation (par exemple
  le Gestionnaire d’informations d’identification de Windows).

## Accès réseau

Libre DT-Lab ne se connecte à Internet que pour les fonctions que vous utilisez
explicitement :

* le téléchargement des **profils de correction d’objectif** (lensfun) ;
* le téléchargement des **modèles IA ONNX** facultatifs lorsque vous activez
  ces modules ;
* le chargement des **tuiles de carte** (OpenStreetMap) dans la vue carte ;
* la connexion aux **destinations de publication** (par exemple une galerie
  Piwigo) que vous configurez vous-même ;
* la prise de vue connectée par USB, qui est une connexion locale.

**L’assistant IA n’utilise pas Internet.** Il n’envoie des requêtes qu’à
l’endpoint de modèles local que vous configurez, qui doit être une adresse de
bouclage ou une adresse privée du réseau local. Sur un réseau local, la requête
peut atteindre une autre machine de votre réseau, mais elle n’atteint jamais
Internet. Le serveur MCP s’exécute lui aussi localement et ne contacte pas le
développeur.

Ces connexions n’envoient que la requête nécessaire au fonctionnement de la
fonction concernée. Elles ne contiennent pas d’identifiant personnel, et aucune
donnée d’usage n’est renvoyée au développeur.

## Tiers

Nous ne vendons, ne louons et ne partageons aucune donnée personnelle avec des
tiers. Les téléchargements de profils d’objectif, de tuiles de carte ou de
modèles IA sont servis par leurs fournisseurs publics respectifs. L’assistant
IA ne contacte aucun fournisseur cloud.

## Assistant IA (serveur de modèles local)

L’assistant IA est désactivé par défaut. Il n’apparaît qu’après activation et
acceptation d’un écran d’avertissement. Par défaut, il n’envoie que du texte et
des nombres : métadonnées de l’appareil et de l’objectif, valeurs actuelles et
par défaut des curseurs, statistiques locales de l’image et votre demande. Il
n’envoie ni nom de fichier, ni coordonnées GPS, ni numéro de série, ni le
fichier original. Un aperçu de 1280 px peut être activé explicitement. Il est
généré en mémoire, dépouillé de ses métadonnées et envoyé uniquement à
l’endpoint de modèles local configuré.

Les fournisseurs cloud, les clés API et les modèles cloud ne sont pas pris en
charge. Le serveur de modèles (Ollama, LM Studio, vLLM ou llama.cpp) s’exécute
sur votre machine ou sur un serveur du réseau local et peut être utilisé
entièrement hors ligne. Les téléchargements et mises à jour de modèles effectués
par ces programmes sortent du cadre de cette application.

### Responsabilité

Libre DT-Lab est un logiciel libre fourni sous GNU GPLv3, sans garantie. Dans
les limites permises par la loi applicable, les auteurs et contributeurs ne
sont pas responsables des pertes ou dommages résultant d’une mauvaise
configuration du modèle local, du traitement par lot ou de l’affinage
automatique. Rien dans cet avis ne limite les droits que vous confère le droit
de la consommation impératif.

## Confidentialité des enfants

L’application ne collecte aucune donnée et ne cible pas les enfants.

## Modifications

Toute modification de cette politique sera publiée sur cette page avec une date
de mise à jour.

## Contact

Pour toute question relative à cette politique, ouvrez un ticket sur
<https://github.com/Christian-Bouhon/libre-dt-lab/issues>.

---

English: [Privacy policy (EN)](privacy-policy.md)
