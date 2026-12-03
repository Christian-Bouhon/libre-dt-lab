# Privacy Policy — Libre DT-Lab

_Last updated: 3 December 2026_

Libre DT-Lab is a free, open-source desktop application (an experimental fork
of darktable). This policy explains what the application does with your
information. In short: **Libre DT-Lab itself does not collect, store or
transmit any personal data to the developer.** Optional features can send data
to third-party services you choose, as described below.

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
* **API keys** for the optional AI assistant are stored only in the operating
  system's credential store. They are never written to the configuration file
  or sent to the developer.

## Network access

Libre DT-Lab connects to the Internet only for functionality you explicitly
use:

* downloading updated **lens correction profiles** (lensfun data);
* downloading **AI models** when you enable the corresponding features;
* sending a request to the **AI provider you select** when you use the AI
  assistant. By default this request contains text and numbers only; an
  optional preview image is described below;
* loading **map tiles** (OpenStreetMap) in the map view;
* connecting to **publishing destinations** (for example a Piwigo gallery)
  that you configure yourself;
* camera tethering over USB, which is a local connection.

The MCP server runs locally and does not contact the developer.

These connections send only the request needed for the feature to work. They do
not include personal identifiers, and no data about your usage is sent back to
the developer.

## Third parties

We do not sell, rent or share personal data with third parties. Downloads of
lens profiles, map tiles or AI models are served by their respective public
providers. AI requests you trigger are sent directly to the provider you
selected. Those providers' own terms and privacy policies apply to those
requests.

## AI assistant, third-party providers and costs

The AI assistant is disabled by default. It is only shown after you enable it
and accept an in-app risk screen. By default it sends text and numbers only:
camera and lens metadata, current and default slider values, local image
statistics, and your request. It does not send file names, GPS coordinates,
serial numbers or the original file. A 1280 px preview can be enabled
explicitly. It is generated in memory, stripped of metadata, and sent only to
the provider you selected.

The first time you select a cloud provider, a second warning covers cloud costs
and the photos that can leave your machine.

When you use a cloud provider, the request goes directly from your computer to
that provider, not to the developer. The provider's terms and privacy policy
apply. Ollama runs locally and can be used fully offline. The MCP server also
runs locally and does not report to the developer.

API keys are stored only in the operating system's credential store, with no
plaintext fallback. Libre DT-Lab does not embed, share or resell API keys.

### Costs

Calls to cloud models are billed by the provider you choose, to the account
tied to the API key you enter. Libre DT-Lab does not resell, prefund or
reimburse those calls. Ollama and other local models do not create API charges.

Some features can multiply requests. A lighttable batch processes up to 1,000
images (10 by default), and auto-refine can use a second request per image.
Check your provider's pricing and monitor your usage. You are responsible for
keeping your API key secure and for the charges made with it.

### Liability

Libre DT-Lab is free software provided under the GNU GPLv3, without warranty.
To the extent permitted by applicable law, the authors and contributors are not
liable for charges, losses or damages resulting from third-party services,
including API usage, batch processing, auto-refine, a misconfigured provider or
model, or a compromised API key. Nothing in this notice limits rights you may
have under mandatory consumer law. This notice is informational and does not
replace the terms of your provider.

## Children's privacy

The application does not collect any data and does not target children.

## Changes

Any change to this policy will be published on this page with an updated date.

## Contact

For any question about this policy, open an issue at
<https://github.com/Christian-Bouhon/libre-dt-lab/issues>.

---

Français : [Politique de confidentialité (FR)](privacy-policy.fr.md)
