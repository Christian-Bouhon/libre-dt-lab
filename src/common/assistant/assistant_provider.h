/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <glib.h>

#define DT_ASSISTANT_CONF_ENDPOINT "plugins/assistant/ollama/endpoint"
#define DT_ASSISTANT_CONF_MODEL    "plugins/assistant/ollama/model"
#define DT_ASSISTANT_CONF_TIMEOUT  "plugins/assistant/timeout"
#define DT_ASSISTANT_CONF_SEND_IMAGE "plugins/assistant/send_image"
#define DT_ASSISTANT_CONF_ENABLED "plugins/assistant/enabled"
#define DT_ASSISTANT_CONF_CONSENT "plugins/assistant/consent_version"

// legacy keys, read once to migrate an existing configuration
#define DT_ASSISTANT_LEGACY_ENDPOINT "plugins/assistant/endpoint"
#define DT_ASSISTANT_LEGACY_MODEL    "plugins/assistant/model"

#define DT_ASSISTANT_DEFAULT_ENDPOINT "http://localhost:11434/api/chat"
#define DT_ASSISTANT_CONSENT_VERSION 2

#define DT_ASSISTANT_PW_SLOT "ai_assistant"
#define DT_ASSISTANT_PW_KEY  "api_key"

typedef enum
{
  DT_ASSISTANT_BACKEND_OLLAMA = 0,
  DT_ASSISTANT_BACKEND_OPENAI,
} dt_assistant_backend_t;

typedef struct
{
  char *id;
  char *label;
  char *endpoint;
} dt_assistant_local_server_t;

typedef struct
{
  char *endpoint;
  char *model;
  int timeout_s;
  gboolean send_image;
  dt_assistant_backend_t backend;
} dt_assistant_config_t;

gboolean dt_assistant_is_enabled(void);
void dt_assistant_set_enabled(gboolean enabled);
void dt_assistant_accept_consent(void);

// only loopback, RFC1918 IPv4 and IPv6 ULA endpoints are accepted
gboolean dt_assistant_endpoint_is_allowed(const char *endpoint);
dt_assistant_backend_t dt_assistant_backend_from_endpoint(const char *endpoint);
// local Ollama and OpenAI-compatible servers on the machine
GPtrArray *dt_assistant_detect_local_servers(char **error);
// rejects the Ollama cloud model names, which leave the machine
gboolean dt_assistant_model_is_local(const char *model);

dt_assistant_config_t dt_assistant_config_load(void);
void dt_assistant_config_clear(dt_assistant_config_t *config);
gboolean dt_assistant_config_is_ready(const dt_assistant_config_t *config,
                                      char **reason);

char *dt_assistant_chat(const dt_assistant_config_t *config,
                        const char *system_prompt,
                        const char *user_prompt,
                        const char *image_base64,
                        volatile gint *cancel,
                        char **error);
char *dt_assistant_chat_json(const dt_assistant_config_t *config,
                             const char *system_prompt,
                             const char *user_prompt,
                             const char *image_base64,
                             volatile gint *cancel,
                             char **error);
// TRUE when the model can accept images. Ollama models are checked through
// /api/show; OpenAI-compatible servers are not verifiable and are allowed.
gboolean dt_assistant_model_supports_vision(
  const dt_assistant_config_t *config,
  char **error);
gboolean dt_assistant_error_is_image_retryable(const char *error);
// TRUE only when the model clearly rejected the image itself (vision
// unsupported), not a transport or payload-size failure.
gboolean dt_assistant_error_is_vision_rejected(const char *error);

GPtrArray *dt_assistant_list_models(const char *endpoint, char **error);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
