# Privacy Policy — Libre DT-Lab

_Last updated: 10 December 2026_

Libre DT-Lab is a free, open-source desktop application (an experimental fork
of darktable). This policy explains what the application does with your
information. In short: **Libre DT-Lab itself does not collect, store or
transmit any personal data to the developer.** The optional AI assistant sends
requests only to the local model server you configure (Ollama, LM Studio, vLLM
or llama.cpp).

## Data we do not collect

Libre DT-Lab has **no telemetry, no analytics, no crash reporting and no user
accounts**. We do not collect your name, e-mail, location, device identifiers
or any usage statistics. The developer has no server that receives information
about you or your use of the application.

## Data processed locally

The application works entirely on your own computer:

* **Your photos** are read from the folders you explicitly choose. They are
  not uploaded by default. Edits are stored in sidecar files (`*.lab.xmp`) and
  in a local database. The optional AI preview is described below.
* **Configuration and cache** are stored locally in `%APPDATA%\libre-dt-lab`
  (Windows) or `~/.config/libre-dt-lab` and `~/.cache/libre-dt-lab` (Linux/macOS).
* **Passwords** you may save for publishing services are stored only in the
  operating system's credential store (e.g. Windows Credential Manager).

## Network access

Libre DT-Lab connects to the Internet only for functionality you explicitly
use:

* downloading updated **lens correction profiles** (lensfun data);
* downloading the optional **ONNX AI models** when you enable those modules;
* loading **map tiles** (OpenStreetMap) in the map view;
* connecting to **publishing destinations** (for example a Piwigo gallery)
  that you configure yourself;
* camera tethering over USB, which is a local connection.

The **AI assistant does not use the Internet**. It sends requests only to the
local model endpoint you configure, which must be a loopback address or a
private LAN address. On a private LAN the request can reach another machine on
your network, but it never reaches the public Internet. The MCP server also runs
locally and does not contact the developer.

These connections send only the request needed for the feature to work. They do
not include personal identifiers, and no data about your usage is sent back to
the developer.

## Third parties

We do not sell, rent or share personal data with third parties. Downloads of
lens profiles, map tiles or AI models are served by their respective public
providers. The AI assistant does not contact a cloud provider.

## AI assistant (local model server)

The AI assistant is disabled by default. It is only shown after you enable it
and accept an in-app risk screen. By default it sends text and numbers only:
camera and lens metadata, current and default slider values, local image
statistics, and your request. It does not send file names, GPS coordinates,
serial numbers or the original file. A 1280 px preview can be enabled
explicitly. It is generated in memory, stripped of metadata, and sent only to
the local model endpoint you configured.

Cloud providers, API keys and cloud models are not supported. The model server
(Ollama, LM Studio, vLLM or llama.cpp) runs on your machine or on a private LAN
server and can be used fully offline. Model downloads and updates performed by
those programs are outside this application.

### Liability

Libre DT-Lab is free software provided under the GNU GPLv3, without warranty.
To the extent permitted by applicable law, the authors and contributors are not
liable for losses or damages resulting from local model misconfiguration, batch
processing or auto-refine. Nothing in this notice limits rights you may have
under mandatory consumer law.

## Children's privacy

The application does not collect any data and does not target children.

## Changes

Any change to this policy will be published on this page with an updated date.

## Contact

For any question about this policy, open an issue at
<https://github.com/Christian-Bouhon/libre-dt-lab/issues>.

---

Français : [Politique de confidentialité (FR)](privacy-policy.fr.md)
