# Politique de confidentialité — Libre DT-Lab

_Dernière mise à jour : 3 décembre 2026_

Libre DT-Lab est une application de bureau libre et open source (fork
expérimental de darktable). Cette politique décrit ce que l'application fait de
vos informations. En résumé : **Libre DT-Lab ne collecte, ne stocke et ne
transmet aucune donnée personnelle au développeur.** Certaines fonctions
optionnelles peuvent envoyer des données à des services tiers que vous
choisissez, comme décrit ci-dessous.

## Données que nous ne collectons pas

Libre DT-Lab n'a **ni télémétrie, ni analyse d'usage, ni rapport de plantage, ni
compte utilisateur**. Nous ne collectons ni votre nom, ni votre e-mail, ni votre
localisation, ni identifiant d'appareil, ni statistiques d'utilisation. Le
développeur ne dispose d'aucun serveur recevant des informations vous
concernant ou concernant votre usage de l'application.

## Données traitées localement

L'application fonctionne entièrement sur votre ordinateur :

* **Vos photos** sont lues dans les dossiers que vous choisissez explicitement.
  Elles ne sont pas téléversées par défaut. Les retouches sont enregistrées dans
  des fichiers annexes (`*.lab.xmp`) et dans une base de données locale. L'aperçu
  optionnel de l'assistant IA est décrit ci-dessous.
* **La configuration et le cache** sont stockés localement dans
  `%APPDATA%\libre-dt-lab` (Windows) ou `~/.config/libre-dt-lab` et
  `~/.cache/libre-dt-lab` (Linux/macOS).
* **Les mots de passe** éventuellement mémorisés pour des services de
  publication le sont uniquement dans le magasin d'identifiants du système
  (par ex. le Gestionnaire d'identifiants Windows).
* **Les clés API** de l'assistant IA optionnel sont stockées uniquement dans le
  magasin d'identifiants du système. Elles ne sont jamais écrites dans le
  fichier de configuration ni envoyées au développeur.

## Accès réseau

Libre DT-Lab se connecte à Internet uniquement pour les fonctions que vous
utilisez explicitement :

* téléchargement des **profils de correction d'objectifs** (données lensfun) ;
* téléchargement de **modèles AI** lorsque vous activez ces fonctions ;
* envoi d'une requête au **fournisseur d'IA que vous sélectionnez** lorsque vous
  utilisez l'assistant IA. Par défaut, cette requête ne contient que du texte et
  des nombres ; un aperçu optionnel est décrit ci-dessous ;
* chargement des **tuiles de carte** (OpenStreetMap) dans la vue carte ;
* connexion aux **destinations de publication** (par ex. une galerie Piwigo)
  que vous configurez vous-même ;
* le tethering appareil photo via USB, qui est une connexion locale.

Le serveur MCP s'exécute localement et ne contacte pas le développeur.

Ces connexions n'envoient que la requête nécessaire au fonctionnement de la
fonction concernée. Elles ne contiennent aucun identifiant personnel et aucune
donnée d'usage n'est renvoyée au développeur.

## Tiers

Nous ne vendons, ne louons et ne partageons aucune donnée personnelle avec des
tiers. Les téléchargements de profils d'objectifs, de tuiles de carte ou de
modèles AI sont fournis par leurs prestataires publics respectifs. Les requêtes
d'IA que vous déclenchez sont envoyées directement au fournisseur que vous avez
sélectionné. Les conditions et politiques de confidentialité de ces
fournisseurs s'appliquent à ces requêtes.

## Assistant IA, fournisseurs tiers et coûts

L'assistant IA est désactivé par défaut. Il n'est affiché qu'après activation
et acceptation d'un écran de risque dans l'application. Par défaut, il n'envoie
que du texte et des nombres : métadonnées du boîtier et de l'objectif, valeurs
actuelles et par défaut des curseurs, statistiques locales de l'image et votre
demande. Il n'envoie ni nom de fichier, ni coordonnées GPS, ni numéro de série,
ni fichier original. Un aperçu de 1280 px peut être activé explicitement. Il est
généré en mémoire, dépourvu de métadonnées et envoyé uniquement au fournisseur
que vous avez choisi.

La première fois que vous sélectionnez un fournisseur cloud, un second
avertissement couvre les coûts cloud et les photos qui peuvent quitter votre
machine.

Lorsque vous utilisez un fournisseur cloud, la requête part directement de
votre ordinateur vers ce fournisseur, pas vers le développeur. Les conditions et
la politique de confidentialité du fournisseur s'appliquent. Ollama s'exécute
localement et peut être utilisé entièrement hors ligne. Le serveur MCP
s'exécute lui aussi localement et ne transmet rien au développeur.

Les clés API sont stockées uniquement dans le magasin d'identifiants du système,
sans repli en clair. Libre DT-Lab n'intègre, ne partage et ne revend aucune clé
API.

### Coûts

Les appels aux modèles cloud sont facturés par le fournisseur que vous
choisissez, sur le compte associé à la clé API que vous saisissez. Libre DT-Lab
ne revend, ne préfinance et ne rembourse pas ces appels. Ollama et les autres
modèles locaux ne génèrent pas de frais d'API.

Certaines fonctions peuvent multiplier les requêtes. Un batch en table lumineuse
traite jusqu'à 1 000 images (10 par défaut), et l'auto-refine peut utiliser une
seconde requête par image. Consultez la tarification de votre fournisseur et
surveillez votre consommation. Vous êtes responsable de la sécurité de votre clé
API et des frais engagés avec celle-ci.

### Responsabilité

Libre DT-Lab est un logiciel libre fourni sous GNU GPLv3, sans garantie. Dans
les limites permises par le droit applicable, les auteurs et contributeurs ne
sont pas responsables des frais, pertes ou dommages résultant de services tiers,
notamment l'usage d'API, le traitement par batch, l'auto-refine, une
configuration erronée du fournisseur ou du modèle, ou une clé API compromise.
Rien dans cette notice ne limite les droits dont vous disposez au titre du droit
impératif de la consommation. Cette notice est informative et ne remplace pas
les conditions de votre fournisseur.

## Confidentialité des enfants

L'application ne collecte aucune donnée et ne cible pas les enfants.

## Modifications

Toute modification de cette politique sera publiée sur cette page avec une date
de mise à jour.

## Contact

Pour toute question relative à cette politique, ouvrez un ticket sur
<https://github.com/Christian-Bouhon/libre-dt-lab/issues>.

---

English: [Privacy Policy (EN)](privacy-policy.md)
