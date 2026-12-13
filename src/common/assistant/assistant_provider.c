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

#include "common/assistant/assistant_provider.h"

#include "common/assistant/assistant_catalog.h"
#include "common/curl_tools.h"
#include "common/darktable.h"
#include "common/pwstorage/pwstorage.h"
#include "control/conf.h"

#include <curl/curl.h>
#include <curl/urlapi.h>
#include <gio/gio.h>
#include <json-glib/json-glib.h>
#include <string.h>

#define DT_ASSISTANT_HTTP_ATTEMPTS 3
#define DT_ASSISTANT_NET_ATTEMPTS 2
// Hard cap on a single provider response body. A misbehaving or hostile
// server must not be able to grow the response GString without bound; the
// callback aborts the transfer (CURLE_WRITE_ERROR) once this is exceeded.
#define DT_ASSISTANT_MAX_RESPONSE_BYTES (32u * 1024u * 1024u)

/* keyring slots written by the former cloud providers; cleared once on the
   first start after the upgrade */
static const char *const _legacy_key_slots[] = {
  "ai_assistant",       "ai_assistant_ollama",     "ai_assistant_openai",
  "ai_assistant_gemini", "ai_assistant_anthropic", "ai_assistant_openai_gpt",
  "ai_assistant_deepseek", "ai_assistant_openrouter", "ai_assistant_groq",
  "ai_assistant_mistral", "ai_assistant_xai",      "ai_assistant_together",
  "ai_assistant_fireworks", "ai_assistant_perplexity",
  "ai_assistant_local_openai", "ai_assistant_custom", NULL
};

/* config keys of the former providers and presets */
static const char *const _legacy_config_keys[] = {
  "plugins/assistant/provider",
  "plugins/assistant/preset",
  "plugins/assistant/allow_cloud_models",
  "plugins/assistant/cloud_consent_version",
  "plugins/assistant/openai/endpoint", "plugins/assistant/openai/model",
  "plugins/assistant/openai_gpt/endpoint", "plugins/assistant/openai_gpt/model",
  "plugins/assistant/deepseek/endpoint", "plugins/assistant/deepseek/model",
  "plugins/assistant/openrouter/endpoint", "plugins/assistant/openrouter/model",
  "plugins/assistant/groq/endpoint", "plugins/assistant/groq/model",
  "plugins/assistant/mistral/endpoint", "plugins/assistant/mistral/model",
  "plugins/assistant/xai/endpoint", "plugins/assistant/xai/model",
  "plugins/assistant/together/endpoint", "plugins/assistant/together/model",
  "plugins/assistant/fireworks/endpoint", "plugins/assistant/fireworks/model",
  "plugins/assistant/perplexity/endpoint", "plugins/assistant/perplexity/model",
  "plugins/assistant/local_openai/endpoint", "plugins/assistant/local_openai/model",
  "plugins/assistant/gemini/endpoint", "plugins/assistant/gemini/model",
  "plugins/assistant/anthropic/endpoint", "plugins/assistant/anthropic/model",
  "plugins/assistant/custom/endpoint", "plugins/assistant/custom/model",
  NULL
};

static gboolean _secure_storage_available(void)
{
  return darktable.pwstorage
         && darktable.pwstorage->pw_storage_backend != PW_STORAGE_BACKEND_NONE;
}

static void _purge_legacy_keys(void)
{
  static gboolean done = FALSE;
  if(done) return;
  done = TRUE;
  if(!_secure_storage_available()) return;

  for(int i = 0; _legacy_key_slots[i]; i++)
  {
    GHashTable *table = dt_pwstorage_get(_legacy_key_slots[i]);
    if(!table) continue;
    const char *key = g_hash_table_lookup(table, DT_ASSISTANT_PW_KEY);
    const gboolean has_key = key && key[0];
    g_hash_table_destroy(table);
    if(!has_key) continue;

    GHashTable *empty
      = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, g_free);
    g_hash_table_insert(empty, g_strdup(DT_ASSISTANT_PW_KEY), g_strdup(""));
    dt_pwstorage_set(_legacy_key_slots[i], empty);
    g_hash_table_destroy(empty);
  }
}

static gboolean _is_private_address(GInetAddress *address)
{
  const guint8 *bytes = g_inet_address_to_bytes(address);
  if(!bytes) return FALSE;

  if(g_inet_address_get_family(address) == G_SOCKET_FAMILY_IPV4)
    return bytes[0] == 10
           || (bytes[0] == 172 && (bytes[1] & 0xF0) == 16)
           || (bytes[0] == 192 && bytes[1] == 168);

  if(g_inet_address_get_family(address) == G_SOCKET_FAMILY_IPV6)
    return (bytes[0] & 0xFE) == 0xFC; // fc00::/7

  return FALSE;
}

/* Only localhost and literal loopback, RFC1918 or ULA addresses are accepted.
   Host names are rejected so a DNS answer cannot move the request to the
   public Internet after validation. */
static gboolean _is_allowed_host(const char *host)
{
  if(!host || !host[0]) return FALSE;
  if(!g_ascii_strcasecmp(host, "localhost")) return TRUE;

  char *unbracketed = NULL;
  const size_t host_len = strlen(host);
  if(host[0] == '[' && host_len > 2 && host[host_len - 1] == ']')
  {
    unbracketed = g_strndup(host + 1, host_len - 2);
    host = unbracketed;
  }

  GInetAddress *address = g_inet_address_new_from_string(host);
  const gboolean allowed
    = address
      && (g_inet_address_get_is_loopback(address)
          || _is_private_address(address));
  if(address) g_object_unref(address);
  g_free(unbracketed);
  return allowed;
}

static char *_canonical_endpoint(const char *endpoint)
{
  if(!endpoint || !endpoint[0]) return NULL;

  CURLU *url = curl_url();
  if(!url) return NULL;
  if(curl_url_set(url, CURLUPART_URL, endpoint, 0) != CURLUE_OK)
  {
    curl_url_cleanup(url);
    return NULL;
  }

  char *host = NULL;
  if(curl_url_get(url, CURLUPART_HOST, &host, 0) == CURLUE_OK && host
     && !g_ascii_strcasecmp(host, "localhost"))
    curl_url_set(url, CURLUPART_HOST, "127.0.0.1", 0);
  curl_free(host);

  char *path = NULL;
  if(curl_url_get(url, CURLUPART_PATH, &path, 0) == CURLUE_OK && path)
  {
    size_t len = strlen(path);
    while(len > 0 && path[len - 1] == '/') len--;
    if(len != strlen(path))
    {
      path[len] = '\0';
      curl_url_set(url, CURLUPART_PATH, path, 0);
    }
  }
  curl_free(path);

  char *normalized = NULL;
  char *result = NULL;
  if(curl_url_get(url, CURLUPART_URL, &normalized, 0) == CURLUE_OK
     && normalized)
  {
    result = g_strdup(normalized);
    curl_free(normalized);
  }
  curl_url_cleanup(url);
  return result;
}

gboolean dt_assistant_endpoint_is_allowed(const char *endpoint)
{
  if(!endpoint || !endpoint[0]) return FALSE;

  CURLU *url = curl_url();
  if(!url) return FALSE;
  if(curl_url_set(url, CURLUPART_URL, endpoint, 0) != CURLUE_OK)
  {
    curl_url_cleanup(url);
    return FALSE;
  }

  char *scheme = NULL;
  char *host = NULL;
  char *path = NULL;
  gboolean allowed = FALSE;

  if(curl_url_get(url, CURLUPART_SCHEME, &scheme, 0) != CURLUE_OK
     || !scheme
     || (g_ascii_strcasecmp(scheme, "http")
         && g_ascii_strcasecmp(scheme, "https")))
    goto cleanup;

  if(curl_url_get(url, CURLUPART_HOST, &host, 0) != CURLUE_OK
     || !host || !_is_allowed_host(host))
    goto cleanup;

  char *user = NULL;
  char *password = NULL;
  char *query = NULL;
  char *fragment = NULL;
  const gboolean has_credentials
    = curl_url_get(url, CURLUPART_USER, &user, 0) == CURLUE_OK && user
      && user[0];
  const gboolean has_password
    = curl_url_get(url, CURLUPART_PASSWORD, &password, 0) == CURLUE_OK
      && password && password[0];
  const gboolean has_query
    = curl_url_get(url, CURLUPART_QUERY, &query, 0) == CURLUE_OK && query
      && query[0];
  const gboolean has_fragment
    = curl_url_get(url, CURLUPART_FRAGMENT, &fragment, 0) == CURLUE_OK
      && fragment && fragment[0];
  curl_free(user);
  curl_free(password);
  curl_free(query);
  curl_free(fragment);
  if(has_credentials || has_password || has_query || has_fragment)
    goto cleanup;

  char *port = NULL;
  if(curl_url_get(url, CURLUPART_PORT, &port, 0) == CURLUE_OK && port)
  {
    char *end = NULL;
    const long value = strtol(port, &end, 10);
    const gboolean valid_port = end && !*end && value >= 1 && value <= 65535;
    curl_free(port);
    if(!valid_port) goto cleanup;
  }

  if(curl_url_get(url, CURLUPART_PATH, &path, 0) != CURLUE_OK || !path)
    goto cleanup;

  size_t path_len = strlen(path);
  while(path_len > 0 && path[path_len - 1] == '/') path_len--;
  allowed = (path_len == strlen("/api/chat")
             && !strncmp(path, "/api/chat", path_len))
            || (path_len == strlen("/v1/chat/completions")
                && !strncmp(path, "/v1/chat/completions", path_len));

cleanup:
  curl_free(scheme);
  curl_free(host);
  curl_free(path);
  curl_url_cleanup(url);
  return allowed;
}

dt_assistant_backend_t dt_assistant_backend_from_endpoint(const char *endpoint)
{
  if(!endpoint) return DT_ASSISTANT_BACKEND_OLLAMA;
  size_t len = strlen(endpoint);
  while(len > 0 && endpoint[len - 1] == '/') len--;
  static const char *const openai_suffix = "/v1/chat/completions";
  const size_t suffix_len = strlen(openai_suffix);
  if(len >= suffix_len
     && !strncmp(endpoint + len - suffix_len, openai_suffix, suffix_len))
    return DT_ASSISTANT_BACKEND_OPENAI;
  return DT_ASSISTANT_BACKEND_OLLAMA;
}

gboolean dt_assistant_model_is_local(const char *model)
{
  if(!model || !model[0]) return FALSE;
  return !g_str_has_suffix(model, "-cloud")
         && !g_str_has_suffix(model, ":cloud");
}

static void _migrate_legacy_config(void)
{
  _purge_legacy_keys();

  char *new_endpoint
    = g_strdup(dt_conf_get_string_const(DT_ASSISTANT_CONF_ENDPOINT));
  if(!new_endpoint || !new_endpoint[0]
     || !dt_assistant_endpoint_is_allowed(new_endpoint))
  {
    char *legacy
      = g_strdup(dt_conf_get_string_const(DT_ASSISTANT_LEGACY_ENDPOINT));
    char *canonical = legacy && legacy[0] ? _canonical_endpoint(legacy) : NULL;
    dt_conf_set_string(DT_ASSISTANT_CONF_ENDPOINT,
                       canonical && dt_assistant_endpoint_is_allowed(canonical)
                         ? canonical
                         : DT_ASSISTANT_DEFAULT_ENDPOINT);
    g_free(canonical);
    g_free(legacy);
  }
  g_free(new_endpoint);
  if(dt_conf_key_exists(DT_ASSISTANT_LEGACY_ENDPOINT))
    dt_conf_remove_key(DT_ASSISTANT_LEGACY_ENDPOINT);

  char *new_model
    = g_strdup(dt_conf_get_string_const(DT_ASSISTANT_CONF_MODEL));
  if(!new_model || !new_model[0]
     || !dt_assistant_model_is_local(new_model))
  {
    char *legacy
      = g_strdup(dt_conf_get_string_const(DT_ASSISTANT_LEGACY_MODEL));
    dt_conf_set_string(DT_ASSISTANT_CONF_MODEL,
                       legacy && dt_assistant_model_is_local(legacy) ? legacy
                                                                     : "");
    g_free(legacy);
  }
  g_free(new_model);
  if(dt_conf_key_exists(DT_ASSISTANT_LEGACY_MODEL))
    dt_conf_remove_key(DT_ASSISTANT_LEGACY_MODEL);

  for(int i = 0; _legacy_config_keys[i]; i++)
    if(dt_conf_key_exists(_legacy_config_keys[i]))
      dt_conf_remove_key(_legacy_config_keys[i]);
}

gboolean dt_assistant_is_enabled(void)
{
  return dt_conf_get_bool(DT_ASSISTANT_CONF_ENABLED)
         && dt_conf_get_int(DT_ASSISTANT_CONF_CONSENT)
              >= DT_ASSISTANT_CONSENT_VERSION;
}

void dt_assistant_set_enabled(const gboolean enabled)
{
  dt_conf_set_bool(DT_ASSISTANT_CONF_ENABLED, enabled);
  /* disabling withdraws the consent: re-enabling goes through the local-only
     warning again, and a hand-edited config cannot reopen the panel */
  if(!enabled) dt_conf_set_int(DT_ASSISTANT_CONF_CONSENT, 0);
}

void dt_assistant_accept_consent(void)
{
  dt_conf_set_int(DT_ASSISTANT_CONF_CONSENT, DT_ASSISTANT_CONSENT_VERSION);
}

dt_assistant_config_t dt_assistant_config_load(void)
{
  _migrate_legacy_config();

  dt_assistant_config_t config = { 0 };

  const char *stored_endpoint
    = dt_conf_get_string_const(DT_ASSISTANT_CONF_ENDPOINT);
  char *canonical = _canonical_endpoint(stored_endpoint);
  config.endpoint = canonical && dt_assistant_endpoint_is_allowed(canonical)
                      ? canonical
                      : g_strdup(DT_ASSISTANT_DEFAULT_ENDPOINT);
  if(config.endpoint != canonical) g_free(canonical);

  const char *stored_model = dt_conf_get_string_const(DT_ASSISTANT_CONF_MODEL);
  config.model = g_strdup(stored_model && dt_assistant_model_is_local(stored_model)
                            ? stored_model
                            : "");

  const int timeout = dt_conf_get_int(DT_ASSISTANT_CONF_TIMEOUT);
  config.timeout_s = timeout > 0 ? timeout : 600;
  config.send_image = dt_conf_get_bool(DT_ASSISTANT_CONF_SEND_IMAGE);
  config.backend = dt_assistant_backend_from_endpoint(config.endpoint);
  return config;
}

void dt_assistant_config_clear(dt_assistant_config_t *config)
{
  if(!config) return;
  g_free(config->endpoint);
  g_free(config->model);
  memset(config, 0, sizeof(*config));
}

gboolean dt_assistant_config_is_ready(const dt_assistant_config_t *config,
                                      char **reason)
{
  if(reason) *reason = NULL;

  if(!dt_assistant_is_enabled())
  {
    if(reason) *reason = g_strdup(_("the assistant is disabled"));
    return FALSE;
  }

  if(!config || !config->endpoint || !config->endpoint[0])
  {
    if(reason) *reason = g_strdup(_("endpoint is empty"));
    return FALSE;
  }
  if(!dt_assistant_endpoint_is_allowed(config->endpoint))
  {
    if(reason)
      *reason = g_strdup(_("the endpoint must be a loopback or private LAN "
                           "address ending in /api/chat or /v1/chat/completions"));
    return FALSE;
  }
  if(!config->model || !config->model[0])
  {
    if(reason) *reason = g_strdup(_("model is empty; use detect or type a model"));
    return FALSE;
  }
  if(!dt_assistant_model_is_local(config->model))
  {
    if(reason)
      *reason = g_strdup(_("cloud models are not allowed; choose a local model"));
    return FALSE;
  }
  return TRUE;
}

static size_t _write_cb(char *ptr, size_t size, size_t nmemb, void *userdata)
{
  GString *response = (GString *)userdata;
  const size_t bytes = size * nmemb;
  if(response->len + bytes > DT_ASSISTANT_MAX_RESPONSE_BYTES)
  {
    // Abort the transfer; the caller turns CURLE_WRITE_ERROR into a clear
    // "response too large" message.
    return 0;
  }
  g_string_append_len(response, ptr, bytes);
  return bytes;
}

static int _progress_cb(void *clientp, curl_off_t dltotal, curl_off_t dlnow,
                        curl_off_t ultotal, curl_off_t ulnow)
{
  (void)dltotal;
  (void)dlnow;
  (void)ultotal;
  (void)ulnow;
  const volatile gint *cancel = (const volatile gint *)clientp;
  return cancel && g_atomic_int_get(cancel) ? 1 : 0;
}

static gint _compare_strings(gconstpointer a, gconstpointer b)
{
  return g_strcmp0(*(const char *const *)a, *(const char *const *)b);
}

static void _collect_plan_names(GPtrArray *ops, GPtrArray *params)
{
  GHashTable *seen = g_hash_table_new(g_str_hash, g_str_equal);
  GPtrArray *allowed = dt_assistant_allowed_ops();
  for(guint i = 0; i < allowed->len; i++)
  {
    const char *op = g_ptr_array_index(allowed, i);
    const dt_assistant_catalog_module_t *module = dt_assistant_catalog_get(op);
    if(!module) continue;
    g_ptr_array_add(ops, g_strdup(op));
    for(guint j = 0; j < module->params->len; j++)
    {
      const dt_assistant_catalog_param_t *param
        = g_ptr_array_index(module->params, j);
      if(!g_hash_table_contains(seen, param->name))
      {
        g_hash_table_add(seen, g_strdup(param->name));
        g_ptr_array_add(params, g_strdup(param->name));
      }
    }
  }
  g_hash_table_destroy(seen);
  g_ptr_array_free(allowed, TRUE);
  g_ptr_array_sort(ops, _compare_strings);
  g_ptr_array_sort(params, _compare_strings);
}

static void _add_enum_member(JsonBuilder *builder,
                             const char *name,
                             const GPtrArray *values)
{
  json_builder_set_member_name(builder, name);
  json_builder_begin_array(builder);
  for(guint i = 0; i < values->len; i++)
    json_builder_add_string_value(builder, g_ptr_array_index(values, i));
  json_builder_end_array(builder);
}

static void _add_plan_schema(JsonBuilder *builder)
{
  GPtrArray *ops = g_ptr_array_new_with_free_func(g_free);
  GPtrArray *params = g_ptr_array_new_with_free_func(g_free);
  _collect_plan_names(ops, params);

  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "type");
  json_builder_add_string_value(builder, "object");
  json_builder_set_member_name(builder, "additionalProperties");
  json_builder_add_boolean_value(builder, FALSE);
  json_builder_set_member_name(builder, "properties");
  json_builder_begin_object(builder);

  json_builder_set_member_name(builder, "summary");
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "type");
  json_builder_add_string_value(builder, "string");
  json_builder_end_object(builder);

  json_builder_set_member_name(builder, "changes");
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "type");
  json_builder_add_string_value(builder, "array");
  json_builder_set_member_name(builder, "items");
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "type");
  json_builder_add_string_value(builder, "object");
  json_builder_set_member_name(builder, "additionalProperties");
  json_builder_add_boolean_value(builder, FALSE);
  json_builder_set_member_name(builder, "properties");
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "operation");
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "type");
  json_builder_add_string_value(builder, "string");
  _add_enum_member(builder, "enum", ops);
  json_builder_end_object(builder);
  json_builder_set_member_name(builder, "param");
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "type");
  json_builder_add_string_value(builder, "string");
  _add_enum_member(builder, "enum", params);
  json_builder_end_object(builder);
  json_builder_set_member_name(builder, "value");
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "type");
  json_builder_add_string_value(builder, "number");
  json_builder_end_object(builder);
  json_builder_set_member_name(builder, "reason");
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "type");
  json_builder_add_string_value(builder, "string");
  json_builder_end_object(builder);
  json_builder_end_object(builder);
  json_builder_set_member_name(builder, "required");
  json_builder_begin_array(builder);
  json_builder_add_string_value(builder, "operation");
  json_builder_add_string_value(builder, "param");
  json_builder_add_string_value(builder, "value");
  json_builder_add_string_value(builder, "reason");
  json_builder_end_array(builder);
  json_builder_end_object(builder);
  json_builder_end_object(builder);

  json_builder_end_object(builder);
  json_builder_set_member_name(builder, "required");
  json_builder_begin_array(builder);
  json_builder_add_string_value(builder, "summary");
  json_builder_add_string_value(builder, "changes");
  json_builder_end_array(builder);
  json_builder_end_object(builder);

  g_ptr_array_free(ops, TRUE);
  g_ptr_array_free(params, TRUE);
}

static void _add_messages_ollama(JsonBuilder *builder,
                                 const char *system_prompt,
                                 const char *user_prompt,
                                 const char *image_base64)
{
  const gboolean has_image = image_base64 && image_base64[0];

  json_builder_set_member_name(builder, "messages");
  json_builder_begin_array(builder);

  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "role");
  json_builder_add_string_value(builder, "system");
  json_builder_set_member_name(builder, "content");
  json_builder_add_string_value(builder, system_prompt);
  json_builder_end_object(builder);

  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "role");
  json_builder_add_string_value(builder, "user");
  json_builder_set_member_name(builder, "content");
  json_builder_add_string_value(builder, user_prompt);
  if(has_image)
  {
    json_builder_set_member_name(builder, "images");
    json_builder_begin_array(builder);
    json_builder_add_string_value(builder, image_base64);
    json_builder_end_array(builder);
  }
  json_builder_end_object(builder);
  json_builder_end_array(builder);
}

static void _add_messages_openai(JsonBuilder *builder,
                                 const char *system_prompt,
                                 const char *user_prompt,
                                 const char *image_base64)
{
  const gboolean has_image = image_base64 && image_base64[0];

  json_builder_set_member_name(builder, "messages");
  json_builder_begin_array(builder);

  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "role");
  json_builder_add_string_value(builder, "system");
  json_builder_set_member_name(builder, "content");
  json_builder_add_string_value(builder, system_prompt);
  json_builder_end_object(builder);

  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "role");
  json_builder_add_string_value(builder, "user");
  json_builder_set_member_name(builder, "content");
  if(has_image)
  {
    json_builder_begin_array(builder);
    json_builder_begin_object(builder);
    json_builder_set_member_name(builder, "type");
    json_builder_add_string_value(builder, "text");
    json_builder_set_member_name(builder, "text");
    json_builder_add_string_value(builder, user_prompt);
    json_builder_end_object(builder);

    json_builder_begin_object(builder);
    json_builder_set_member_name(builder, "type");
    json_builder_add_string_value(builder, "image_url");
    json_builder_set_member_name(builder, "image_url");
    json_builder_begin_object(builder);
    json_builder_set_member_name(builder, "url");
    char *data_url = g_strdup_printf("data:image/jpeg;base64,%s", image_base64);
    json_builder_add_string_value(builder, data_url);
    g_free(data_url);
    json_builder_end_object(builder);
    json_builder_end_object(builder);
    json_builder_end_array(builder);
  }
  else
    json_builder_add_string_value(builder, user_prompt);
  json_builder_end_object(builder);
  json_builder_end_array(builder);
}

typedef enum
{
  DT_ASSISTANT_STRUCTURED_NONE = 0,
  DT_ASSISTANT_STRUCTURED_JSON = 1,
  DT_ASSISTANT_STRUCTURED_SCHEMA = 2,
} _structured_mode_t;

static const char *_structured_mode_name(const _structured_mode_t mode)
{
  switch(mode)
  {
    case DT_ASSISTANT_STRUCTURED_SCHEMA: return "schema";
    case DT_ASSISTANT_STRUCTURED_JSON: return "json";
    default: return "none";
  }
}

static int _context_size(const char *image_base64)
{
  // A 1280 px preview costs well over a thousand tokens. The text-only
  // requests stay at 4096; vision requests need room for the prompt, the
  // image, the answer and the repair/refine round.
  return image_base64 ? 16384 : 4096;
}

static char *_error_from_body(const char *body);

static gboolean _perform_model_post(const char *url,
                                    const char *body,
                                    const long timeout_s,
                                    GString **response,
                                    long *http_code,
                                    char **error)
{
  CURL *curl = curl_easy_init();
  if(!curl)
  {
    if(error) *error = g_strdup(_("could not initialize the network client"));
    return FALSE;
  }

  dt_curl_init(curl, FALSE);
  GString *answer = g_string_new(NULL);
  struct curl_slist *headers = NULL;
  headers = curl_slist_append(headers, "Content-Type: application/json");

  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_POST, 1L);
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, (long)strlen(body));
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, _write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, answer);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
  curl_easy_setopt(curl, CURLOPT_PROXY, "");
  curl_easy_setopt(curl, CURLOPT_NOPROXY, "*");
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, timeout_s);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_s);

  const CURLcode result = curl_easy_perform(curl);
  *http_code = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, http_code);
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);

  if(result != CURLE_OK)
  {
    if(error)
      *error = (result == CURLE_WRITE_ERROR)
                 ? g_strdup(_("the model server response is too large to be processed"))
                 : g_strdup(curl_easy_strerror(result));
    g_string_free(answer, TRUE);
    return FALSE;
  }
  *response = answer;
  return TRUE;
}

gboolean dt_assistant_model_supports_vision(
  const dt_assistant_config_t *config,
  char **error)
{
  if(error) *error = NULL;
  if(!config)
  {
    if(error) *error = g_strdup(_("assistant is not configured"));
    return FALSE;
  }

  // There is no standard capability endpoint for OpenAI-compatible local
  // servers. Let the server answer; a rejection is reported and falls back.
  if(config->backend != DT_ASSISTANT_BACKEND_OLLAMA)
    return TRUE;

  char *base = g_strdup(config->endpoint);
  char *api = g_strstr_len(base, -1, "/api/chat");
  if(api)
    *api = '\0';
  else
  {
    while(base[0] && base[strlen(base) - 1] == '/')
      base[strlen(base) - 1] = '\0';
  }
  char *url = g_strdup_printf("%s/api/show", base);
  g_free(base);

  JsonBuilder *builder = json_builder_new();
  json_builder_begin_object(builder);
  json_builder_set_member_name(builder, "model");
  json_builder_add_string_value(builder, config->model ? config->model : "");
  json_builder_end_object(builder);
  JsonNode *root = json_builder_get_root(builder);
  JsonGenerator *generator = json_generator_new();
  json_generator_set_root(generator, root);
  char *body = json_generator_to_data(generator, NULL);
  json_node_free(root);
  g_object_unref(generator);
  g_object_unref(builder);

  GString *response = NULL;
  long http_code = 0;
  char *net_error = NULL;
  const gboolean ok = _perform_model_post(url, body, 10L, &response,
                                          &http_code, &net_error);
  g_free(url);
  g_free(body);

  if(!ok)
  {
    if(error)
      *error = g_strdup_printf(_("could not check the model capabilities: %s"),
                               net_error ? net_error : _("network error"));
    g_free(net_error);
    return FALSE;
  }

  if(http_code < 200 || http_code >= 300)
  {
    char *detail = _error_from_body(response->str);
    if(error)
      *error = g_strdup_printf(_("Ollama returned HTTP %ld while checking "
                                 "the model capabilities: %s"),
                               http_code, detail ? detail : "");
    g_free(detail);
    g_string_free(response, TRUE);
    return FALSE;
  }

  gboolean vision = FALSE;
  gboolean has_capabilities = FALSE;
  JsonParser *parser = json_parser_new();
  if(json_parser_load_from_data(parser, response->str, -1, NULL))
  {
    JsonNode *node = json_parser_get_root(parser);
    if(node && JSON_NODE_HOLDS_OBJECT(node))
    {
      JsonObject *object = json_node_get_object(node);
      if(json_object_has_member(object, "capabilities"))
      {
        JsonNode *caps_node = json_object_get_member(object, "capabilities");
        if(caps_node && JSON_NODE_HOLDS_ARRAY(caps_node))
        {
          has_capabilities = TRUE;
          JsonArray *caps = json_node_get_array(caps_node);
          for(guint i = 0; i < json_array_get_length(caps); i++)
          {
            JsonNode *cap = json_array_get_element(caps, i);
            if(cap && JSON_NODE_HOLDS_VALUE(cap)
               && json_node_get_value_type(cap) == G_TYPE_STRING
               && !g_strcmp0(json_node_get_string(cap), "vision"))
            {
              vision = TRUE;
              break;
            }
          }
        }
      }
    }
  }
  g_object_unref(parser);
  g_string_free(response, TRUE);

  // Older Ollama versions do not report capabilities. Let the request try,
  // and let the server reject it if the model cannot see images.
  if(!has_capabilities)
  {
    dt_print(DT_DEBUG_AI,
             "[assistant] model '%s' does not report capabilities; "
             "vision is unverified",
             config->model ? config->model : "");
    return TRUE;
  }

  if(!vision && error)
    *error = g_strdup_printf(_("the selected model '%s' does not support "
                               "vision. Choose a vision model or turn off the "
                               "preview image."),
                             config->model ? config->model : "");
  return vision;
}

static char *_build_request_body(const dt_assistant_config_t *config,
                                 const char *system_prompt,
                                 const char *user_prompt,
                                 const char *image_base64,
                                 const _structured_mode_t structured,
                                 const gboolean wide_limits)
{
  const int token_limit = wide_limits ? 2048 : 768;
  JsonBuilder *builder = json_builder_new();
  json_builder_begin_object(builder);

  json_builder_set_member_name(builder, "model");
  json_builder_add_string_value(builder, config->model);

  if(config->backend == DT_ASSISTANT_BACKEND_OLLAMA)
  {
    _add_messages_ollama(builder, system_prompt, user_prompt, image_base64);

    json_builder_set_member_name(builder, "stream");
    json_builder_add_boolean_value(builder, FALSE);

    if(structured == DT_ASSISTANT_STRUCTURED_SCHEMA)
    {
      json_builder_set_member_name(builder, "format");
      _add_plan_schema(builder);
    }
    else if(structured == DT_ASSISTANT_STRUCTURED_JSON)
    {
      json_builder_set_member_name(builder, "format");
      json_builder_add_string_value(builder, "json");
    }

    json_builder_set_member_name(builder, "options");
    json_builder_begin_object(builder);
    json_builder_set_member_name(builder, "temperature");
    json_builder_add_double_value(builder, 0.2);
    json_builder_set_member_name(builder, "num_ctx");
    json_builder_add_int_value(builder, _context_size(image_base64));
    json_builder_set_member_name(builder, "num_predict");
    json_builder_add_int_value(builder, token_limit);
    json_builder_end_object(builder);
  }
  else
  {
    _add_messages_openai(builder, system_prompt, user_prompt, image_base64);

    json_builder_set_member_name(builder, "temperature");
    json_builder_add_double_value(builder, 0.2);
    json_builder_set_member_name(builder, "max_tokens");
    json_builder_add_int_value(builder, token_limit);
    json_builder_set_member_name(builder, "stream");
    json_builder_add_boolean_value(builder, FALSE);

    if(structured == DT_ASSISTANT_STRUCTURED_SCHEMA)
    {
      json_builder_set_member_name(builder, "response_format");
      json_builder_begin_object(builder);
      json_builder_set_member_name(builder, "type");
      json_builder_add_string_value(builder, "json_schema");
      json_builder_set_member_name(builder, "json_schema");
      json_builder_begin_object(builder);
      json_builder_set_member_name(builder, "name");
      json_builder_add_string_value(builder, "assistant_plan");
      json_builder_set_member_name(builder, "strict");
      json_builder_add_boolean_value(builder, TRUE);
      json_builder_set_member_name(builder, "schema");
      _add_plan_schema(builder);
      json_builder_end_object(builder);
      json_builder_end_object(builder);
    }
    else if(structured == DT_ASSISTANT_STRUCTURED_JSON)
    {
      json_builder_set_member_name(builder, "response_format");
      json_builder_begin_object(builder);
      json_builder_set_member_name(builder, "type");
      json_builder_add_string_value(builder, "json_object");
      json_builder_end_object(builder);
    }
  }

  json_builder_end_object(builder);

  JsonNode *root = json_builder_get_root(builder);
  JsonGenerator *generator = json_generator_new();
  json_generator_set_root(generator, root);
  char *body = json_generator_to_data(generator, NULL);

  json_node_free(root);
  g_object_unref(generator);
  g_object_unref(builder);
  return body;
}

static char *_truncate_utf8(const char *text, const size_t max_bytes)
{
  if(!text) return g_strdup("");
  const size_t len = strlen(text);
  if(len <= max_bytes) return g_strdup(text);
  char *copy = g_strndup(text, max_bytes);
  while(copy[0] && !g_utf8_validate(copy, -1, NULL))
  {
    const size_t n = strlen(copy);
    if(n == 0) break;
    copy[n - 1] = '\0';
  }
  char *result = g_strdup_printf("%s…", copy);
  g_free(copy);
  return result;
}

static char *_error_from_body(const char *body)
{
  if(!body || !body[0]) return NULL;

  JsonParser *parser = json_parser_new();
  if(json_parser_load_from_data(parser, body, -1, NULL))
  {
    JsonNode *root = json_parser_get_root(parser);
    if(root && JSON_NODE_HOLDS_OBJECT(root))
    {
      JsonObject *obj = json_node_get_object(root);
      if(json_object_has_member(obj, "error"))
      {
        JsonNode *err_node = json_object_get_member(obj, "error");
        if(err_node && JSON_NODE_HOLDS_VALUE(err_node))
        {
          const char *message = json_node_get_string(err_node);
          if(message)
          {
            char *result = g_strdup(message);
            g_object_unref(parser);
            return result;
          }
        }
        if(err_node && JSON_NODE_HOLDS_OBJECT(err_node))
        {
          JsonObject *err_obj = json_node_get_object(err_node);
          if(json_object_has_member(err_obj, "message"))
          {
            const char *message
              = json_object_get_string_member(err_obj, "message");
            if(message)
            {
              char *result = g_strdup(message);
              g_object_unref(parser);
              return result;
            }
          }
        }
      }
    }
  }
  g_object_unref(parser);
  return _truncate_utf8(body, 500);
}

static gint _compare_model_names(gconstpointer a, gconstpointer b)
{
  const char *sa = *(const char * const *)a;
  const char *sb = *(const char * const *)b;
  return g_strcmp0(sa, sb);
}

static gboolean _is_non_chat_model(const char *name)
{
  static const char *const skip[] = {
    "embedding", "whisper", "tts", "dall-e", "moderation", "rerank",
    "transcribe", "realtime", "audio", "image", NULL
  };
  if(!name) return TRUE;
  for(int i = 0; skip[i]; i++)
    if(g_strstr_len(name, -1, skip[i])) return TRUE;
  return FALSE;
}

static gboolean _perform_model_get(const char *url,
                                   const long timeout_s,
                                   GString **response,
                                   long *http_code,
                                   char **error)
{
  CURL *curl = curl_easy_init();
  if(!curl)
  {
    if(error) *error = g_strdup(_("could not initialize the network client"));
    return FALSE;
  }

  dt_curl_init(curl, FALSE);
  GString *body = g_string_new(NULL);
  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, _write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, body);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
  curl_easy_setopt(curl, CURLOPT_PROXY, "");
  curl_easy_setopt(curl, CURLOPT_NOPROXY, "*");
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, timeout_s);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_s);

  const CURLcode result = curl_easy_perform(curl);
  *http_code = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, http_code);
  curl_easy_cleanup(curl);

  if(result != CURLE_OK)
  {
    if(error)
      *error = (result == CURLE_WRITE_ERROR)
                 ? g_strdup(_("the model server response is too large to be processed"))
                 : g_strdup(curl_easy_strerror(result));
    g_string_free(body, TRUE);
    return FALSE;
  }
  *response = body;
  return TRUE;
}

static GPtrArray *_list_models_ollama(const char *endpoint,
                                      const long timeout_s,
                                      char **error)
{
  char *base = g_strdup(endpoint);
  char *api = g_strstr_len(base, -1, "/api/chat");
  if(api)
    *api = '\0';
  else
  {
    while(base[0] && base[strlen(base) - 1] == '/')
      base[strlen(base) - 1] = '\0';
  }
  char *url = g_strdup_printf("%s/api/tags", base);
  g_free(base);

  GString *response = NULL;
  long http_code = 0;
  char *net_error = NULL;
  if(!_perform_model_get(url, timeout_s, &response, &http_code, &net_error))
  {
    if(error)
      *error = g_strdup_printf(_("Ollama is not reachable: %s"),
                               net_error ? net_error : _("network error"));
    g_free(net_error);
    g_free(url);
    return NULL;
  }
  g_free(url);

  if(http_code < 200 || http_code >= 300)
  {
    char *detail = _error_from_body(response->str);
    if(error)
      *error = g_strdup_printf(_("Ollama returned HTTP %ld: %s"),
                               http_code, detail ? detail : "");
    g_free(detail);
    g_string_free(response, TRUE);
    return NULL;
  }

  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, response->str, -1, NULL))
  {
    if(error) *error = g_strdup(_("Ollama returned invalid JSON"));
    g_object_unref(parser);
    g_string_free(response, TRUE);
    return NULL;
  }

  GPtrArray *models = g_ptr_array_new_with_free_func(g_free);
  JsonNode *root = json_parser_get_root(parser);
  if(root && JSON_NODE_HOLDS_OBJECT(root))
  {
    JsonObject *obj = json_node_get_object(root);
    if(json_object_has_member(obj, "models"))
    {
      JsonNode *node = json_object_get_member(obj, "models");
      if(node && JSON_NODE_HOLDS_ARRAY(node))
      {
        JsonArray *array = json_node_get_array(node);
        for(guint i = 0; i < json_array_get_length(array); i++)
        {
          JsonNode *item = json_array_get_element(array, i);
          if(!item || !JSON_NODE_HOLDS_OBJECT(item)) continue;
          JsonObject *model = json_node_get_object(item);
          const char *name = NULL;
          if(json_object_has_member(model, "name"))
            name = json_object_get_string_member(model, "name");
          else if(json_object_has_member(model, "model"))
            name = json_object_get_string_member(model, "model");
          if(!name || !name[0]) continue;
          if(!dt_assistant_model_is_local(name) || _is_non_chat_model(name))
            continue;
          g_ptr_array_add(models, g_strdup(name));
        }
      }
    }
  }

  g_object_unref(parser);
  g_string_free(response, TRUE);
  g_ptr_array_sort(models, _compare_model_names);
  return models;
}

static GPtrArray *_list_models_openai(const char *endpoint,
                                      const long timeout_s,
                                      char **error)
{
  char *base = g_strdup(endpoint);
  char *suffix = g_strstr_len(base, -1, "/v1/chat/completions");
  if(suffix)
    *suffix = '\0';
  else
  {
    while(base[0] && base[strlen(base) - 1] == '/')
      base[strlen(base) - 1] = '\0';
  }
  char *url = g_strdup_printf("%s/v1/models", base);
  g_free(base);

  GString *response = NULL;
  long http_code = 0;
  char *net_error = NULL;
  if(!_perform_model_get(url, timeout_s, &response, &http_code, &net_error))
  {
    if(error)
      *error = g_strdup_printf(_("the local server is not reachable: %s"),
                               net_error ? net_error : _("network error"));
    g_free(net_error);
    g_free(url);
    return NULL;
  }
  g_free(url);

  if(http_code < 200 || http_code >= 300)
  {
    char *detail = _error_from_body(response->str);
    if(error)
      *error = g_strdup_printf(_("the local server returned HTTP %ld: %s"),
                               http_code, detail ? detail : "");
    g_free(detail);
    g_string_free(response, TRUE);
    return NULL;
  }

  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, response->str, -1, NULL))
  {
    if(error) *error = g_strdup(_("the local server returned invalid JSON"));
    g_object_unref(parser);
    g_string_free(response, TRUE);
    return NULL;
  }

  GPtrArray *models = g_ptr_array_new_with_free_func(g_free);
  JsonNode *root = json_parser_get_root(parser);
  if(root && JSON_NODE_HOLDS_OBJECT(root))
  {
    JsonObject *obj = json_node_get_object(root);
    if(json_object_has_member(obj, "data"))
    {
      JsonNode *node = json_object_get_member(obj, "data");
      if(node && JSON_NODE_HOLDS_ARRAY(node))
      {
        JsonArray *array = json_node_get_array(node);
        for(guint i = 0; i < json_array_get_length(array); i++)
        {
          JsonNode *item = json_array_get_element(array, i);
          if(!item || !JSON_NODE_HOLDS_OBJECT(item)) continue;
          JsonObject *model = json_node_get_object(item);
          const char *name = NULL;
          if(json_object_has_member(model, "id"))
            name = json_object_get_string_member(model, "id");
          if(!name || !name[0]) continue;
          if(!dt_assistant_model_is_local(name) || _is_non_chat_model(name))
            continue;
          g_ptr_array_add(models, g_strdup(name));
        }
      }
    }
  }

  g_object_unref(parser);
  g_string_free(response, TRUE);
  g_ptr_array_sort(models, _compare_model_names);
  return models;
}

GPtrArray *dt_assistant_list_models(const char *endpoint, char **error)
{
  if(error) *error = NULL;
  if(!dt_assistant_endpoint_is_allowed(endpoint))
  {
    if(error)
      *error = g_strdup(_("the endpoint must be a loopback or private LAN "
                          "address ending in /api/chat or /v1/chat/completions"));
    return NULL;
  }
  return dt_assistant_backend_from_endpoint(endpoint)
             == DT_ASSISTANT_BACKEND_OLLAMA
           ? _list_models_ollama(endpoint, 60, error)
           : _list_models_openai(endpoint, 60, error);
}

static char *_ollama_host_endpoint(void)
{
  const char *env = g_getenv("OLLAMA_HOST");
  if(!env || !env[0]) return NULL;

  char *value = g_strdup(env);
  char *host = value;
  char *scheme = strstr(host, "://");
  if(scheme) host = scheme + 3;
  char *slash = strchr(host, '/');
  if(slash) *slash = '\0';

  char *port = NULL;
  if(host[0] == '[')
  {
    char *close = strchr(host, ']');
    if(!close)
    {
      g_free(value);
      return NULL;
    }
    host++;
    *close = '\0';
    if(close[1] == ':') port = close + 2;
  }
  else
  {
    char *colon = strrchr(host, ':');
    const gboolean multiple_colons = colon && strchr(host, ':') != colon;
    if(colon && !multiple_colons && colon[1]
       && strspn(colon + 1, "0123456789") == strlen(colon + 1))
    {
      *colon = '\0';
      port = colon + 1;
    }
  }

  if(!g_strcmp0(host, "0.0.0.0")) host = "127.0.0.1";
  else if(!g_strcmp0(host, "::")) host = "::1";

  const gboolean ipv6 = strchr(host, ':') != NULL;
  char *url = g_strdup_printf(ipv6 ? "http://[%s]:%s/api/chat"
                                   : "http://%s:%s/api/chat",
                              host, port ? port : "11434");
  g_free(value);
  if(!dt_assistant_endpoint_is_allowed(url))
  {
    g_free(url);
    return NULL;
  }
  return url;
}

static void _local_server_free(gpointer ptr)
{
  dt_assistant_local_server_t *server = ptr;
  if(!server) return;
  g_free(server->id);
  g_free(server->label);
  g_free(server->endpoint);
  g_free(server);
}

static gboolean _server_endpoint_exists(GPtrArray *servers, const char *endpoint)
{
  for(guint i = 0; i < servers->len; i++)
  {
    const dt_assistant_local_server_t *server = g_ptr_array_index(servers, i);
    if(!g_strcmp0(server->endpoint, endpoint)) return TRUE;
  }
  return FALSE;
}

GPtrArray *dt_assistant_detect_local_servers(char **error)
{
  if(error) *error = NULL;

  static const struct
  {
    const char *id;
    const char *label;
    const char *endpoint;
  } candidates[] = {
    { "ollama", "Ollama", "http://127.0.0.1:11434/api/chat" },
    { "lmstudio", "LM Studio", "http://127.0.0.1:1234/v1/chat/completions" },
    { "vllm", "vLLM", "http://127.0.0.1:8000/v1/chat/completions" },
    { "llamacpp", "llama.cpp", "http://127.0.0.1:8080/v1/chat/completions" },
  };

  GPtrArray *servers = g_ptr_array_new_with_free_func(_local_server_free);

  for(guint i = 0; i < G_N_ELEMENTS(candidates); i++)
  {
    if(!dt_assistant_endpoint_is_allowed(candidates[i].endpoint))
      continue;

    GPtrArray *models
      = dt_assistant_backend_from_endpoint(candidates[i].endpoint)
            == DT_ASSISTANT_BACKEND_OLLAMA
          ? _list_models_ollama(candidates[i].endpoint, 2, NULL)
          : _list_models_openai(candidates[i].endpoint, 2, NULL);
    if(!models) continue;
    g_ptr_array_free(models, TRUE);

    if(_server_endpoint_exists(servers, candidates[i].endpoint)) continue;
    dt_assistant_local_server_t *server
      = g_new0(dt_assistant_local_server_t, 1);
    server->id = g_strdup(candidates[i].id);
    server->label = g_strdup(candidates[i].label);
    server->endpoint = g_strdup(candidates[i].endpoint);
    g_ptr_array_add(servers, server);
  }

  char *from_env = _ollama_host_endpoint();
  if(from_env)
  {
    GPtrArray *models = _list_models_ollama(from_env, 2, NULL);
    if(models)
    {
      g_ptr_array_free(models, TRUE);
      if(!_server_endpoint_exists(servers, from_env))
      {
        dt_assistant_local_server_t *server
          = g_new0(dt_assistant_local_server_t, 1);
        server->id = g_strdup("ollama-env");
        server->label = g_strdup("Ollama (OLLAMA_HOST)");
        server->endpoint = g_strdup(from_env);
        g_ptr_array_add(servers, server);
      }
    }
    g_free(from_env);
  }

  if(servers->len == 0 && error)
    *error = g_strdup(_("No local model server found. Start Ollama, LM Studio, "
                        "vLLM or llama.cpp, then click detect again."));
  return servers;
}

static gboolean _member_is_string(JsonObject *object,
                                  const char *key,
                                  const char *value)
{
  if(!object || !json_object_has_member(object, key)) return FALSE;
  JsonNode *node = json_object_get_member(object, key);
  if(!node || json_node_get_value_type(node) != G_TYPE_STRING) return FALSE;
  const char *text = json_node_get_string(node);
  return text && !g_strcmp0(text, value);
}

static JsonObject *_first_element(JsonObject *object, const char *array_key)
{
  if(!object || !json_object_has_member(object, array_key)) return NULL;
  JsonNode *node = json_object_get_member(object, array_key);
  if(!node || !JSON_NODE_HOLDS_ARRAY(node)) return NULL;
  JsonArray *array = json_node_get_array(node);
  if(json_array_get_length(array) == 0) return NULL;
  JsonNode *first = json_array_get_element(array, 0);
  if(!first || !JSON_NODE_HOLDS_OBJECT(first)) return NULL;
  return json_node_get_object(first);
}

static gboolean _finish_reason_hit_limit(dt_assistant_backend_t backend,
                                         JsonObject *obj)
{
  if(backend == DT_ASSISTANT_BACKEND_OLLAMA)
    return _member_is_string(obj, "done_reason", "length")
           || _member_is_string(obj, "done_reason", "max_tokens");

  JsonObject *choice = _first_element(obj, "choices");
  return _member_is_string(choice, "finish_reason", "length")
         || _member_is_string(choice, "finish_reason", "max_tokens");
}

static char *_parse_response(dt_assistant_backend_t backend,
                             const char *body,
                             gboolean *truncated,
                             char **error)
{
  if(truncated) *truncated = FALSE;
  JsonParser *parser = json_parser_new();
  if(!json_parser_load_from_data(parser, body, -1, NULL))
  {
    if(error) *error = g_strdup(_("the local server returned invalid JSON"));
    g_object_unref(parser);
    return NULL;
  }

  JsonNode *root = json_parser_get_root(parser);
  if(!root || !JSON_NODE_HOLDS_OBJECT(root))
  {
    if(error)
      *error = g_strdup(_("the local server returned an unexpected response"));
    g_object_unref(parser);
    return NULL;
  }

  JsonObject *obj = json_node_get_object(root);
  const gboolean cut_off = _finish_reason_hit_limit(backend, obj);
  if(truncated) *truncated = cut_off;

  char *result = NULL;
  if(backend == DT_ASSISTANT_BACKEND_OLLAMA)
  {
    JsonObject *message = json_object_get_object_member(obj, "message");
    if(message && json_object_has_member(message, "content"))
    {
      JsonNode *content_node = json_object_get_member(message, "content");
      if(content_node && JSON_NODE_HOLDS_VALUE(content_node)
         && json_node_get_value_type(content_node) == G_TYPE_STRING)
      {
        const char *content = json_node_get_string(content_node);
        if(content) result = g_strdup(content);
      }
    }
  }
  else
  {
    JsonObject *choice = _first_element(obj, "choices");
    if(choice && json_object_has_member(choice, "message"))
    {
      JsonObject *message = json_object_get_object_member(choice, "message");
      if(message && json_object_has_member(message, "content"))
      {
        JsonNode *content_node = json_object_get_member(message, "content");
        if(content_node && JSON_NODE_HOLDS_VALUE(content_node)
           && json_node_get_value_type(content_node) == G_TYPE_STRING)
        {
          const char *content = json_node_get_string(content_node);
          if(content) result = g_strdup(content);
        }
        else if(content_node && JSON_NODE_HOLDS_ARRAY(content_node))
        {
          GString *text = g_string_new(NULL);
          JsonArray *parts = json_node_get_array(content_node);
          for(guint i = 0; i < json_array_get_length(parts); i++)
          {
            JsonNode *part_node = json_array_get_element(parts, i);
            if(!part_node || !JSON_NODE_HOLDS_OBJECT(part_node)) continue;
            JsonObject *part = json_node_get_object(part_node);
            if(json_object_has_member(part, "text"))
            {
              JsonNode *text_node = json_object_get_member(part, "text");
              if(text_node && JSON_NODE_HOLDS_VALUE(text_node)
                 && json_node_get_value_type(text_node) == G_TYPE_STRING)
                g_string_append(text, json_node_get_string(text_node));
            }
          }
          if(text->len) result = g_string_free(text, FALSE);
          else g_string_free(text, TRUE);
        }
      }
    }
  }

  if(!result && error)
    *error = cut_off
               ? g_strdup(_("the model stopped before the answer was complete "
                            "(token limit reached)"))
               : g_strdup(_("the local server returned no usable message "
                            "content"));

  g_object_unref(parser);
  return result;
}

static gboolean _contains_ascii_ci(const char *text, const char *needle)
{
  if(!text || !needle) return FALSE;
  char *lower = g_ascii_strdown(text, -1);
  const gboolean found = strstr(lower, needle) != NULL;
  g_free(lower);
  return found;
}

gboolean dt_assistant_error_is_image_retryable(const char *error)
{
  if(!error) return FALSE;
  // A context overflow is not an image rejection. Retrying without the image
  // only produces a generic text plan; surface the real error instead.
  if(_contains_ascii_ci(error, "context")
     || _contains_ascii_ci(error, "too long")
     || _contains_ascii_ci(error, "longer than")
     || _contains_ascii_ci(error, "token"))
    return FALSE;
  return strstr(error, "HTTP 400") || strstr(error, "HTTP 413")
         || strstr(error, "HTTP 415") || strstr(error, "HTTP 422")
         || _contains_ascii_ci(error, "multimodal")
         || _contains_ascii_ci(error, "image")
         || _contains_ascii_ci(error, "vision");
}

gboolean dt_assistant_error_is_vision_rejected(const char *error)
{
  if(!error) return FALSE;
  if(_contains_ascii_ci(error, "context")
     || _contains_ascii_ci(error, "too long")
     || _contains_ascii_ci(error, "longer than")
     || _contains_ascii_ci(error, "token"))
    return FALSE;

  // 413 is a payload-size failure. Retrying text-only is useful, but it does
  // not prove that the model cannot accept images.
  if(strstr(error, "HTTP 413")) return FALSE;

  const gboolean image_request_error = strstr(error, "HTTP 400")
                                       || strstr(error, "HTTP 415")
                                       || strstr(error, "HTTP 422");
  if(!image_request_error) return FALSE;

  return _contains_ascii_ci(error, "vision")
         || _contains_ascii_ci(error, "multimodal")
         || _contains_ascii_ci(error, "image")
         || _contains_ascii_ci(error, "media");
}

// Interruptible backoff between two attempts of the same request.
static void _assistant_backoff(volatile gint *cancel, const int seconds)
{
  for(int i = 0; i < seconds * 10; i++)
  {
    if(cancel && g_atomic_int_get(cancel)) return;
    g_usleep(100000); // 100 ms
  }
}

static const char *_backend_label(dt_assistant_backend_t backend)
{
  return backend == DT_ASSISTANT_BACKEND_OPENAI ? "openai" : "ollama";
}

static char *_chat(const dt_assistant_config_t *config,
                   const char *system_prompt,
                   const char *user_prompt,
                   const char *image_base64,
                   const _structured_mode_t initial_structured,
                   volatile gint *cancel,
                   char **error)
{
  if(error) *error = NULL;

  char *reason = NULL;
  if(!dt_assistant_config_is_ready(config, &reason))
  {
    if(error) *error = reason ? reason : g_strdup(_("assistant is not configured"));
    else g_free(reason);
    return NULL;
  }

  CURL *curl = curl_easy_init();
  if(!curl)
  {
    if(error) *error = g_strdup(_("could not initialize the network client"));
    return NULL;
  }

  dt_curl_init(curl, FALSE);

  const char *url = config->endpoint;
  GString *response = g_string_new(NULL);
  struct curl_slist *headers = NULL;
  headers = curl_slist_append(headers, "Content-Type: application/json");

  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_POST, 1L);
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, _write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, response);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
  curl_easy_setopt(curl, CURLOPT_PROXY, "");
  curl_easy_setopt(curl, CURLOPT_NOPROXY, "*");
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, (long)config->timeout_s);
  curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, _progress_cb);
  curl_easy_setopt(curl, CURLOPT_XFERINFODATA, cancel);

  dt_print(DT_DEBUG_AI,
           "[assistant] chat: backend=%s model='%s' endpoint=%s timeout=%ds "
           "ctx=%d prompt=%zu bytes image=%s (%zu b64 bytes)",
           _backend_label(config->backend),
           config->model ? config->model : "", config->endpoint,
           config->timeout_s, _context_size(image_base64),
           user_prompt ? strlen(user_prompt) : 0,
           image_base64 ? "yes" : "no",
           image_base64 ? strlen(image_base64) : 0);

  // Stage timings. They are logged once per request as a single line so that a
  // bench run can attribute the cost instead of only seeing a total.
  const gint64 chat_started_us = g_get_monotonic_time();
  double build_s = 0.0, http_s = 0.0, parse_s = 0.0;

  // Transient failures (server errors, timeouts) are retried with a short
  // backoff, an answer cut short by the token limit is retried once with a
  // larger budget, and structured output is dropped when the model rejects it
  // with HTTP 400.
  char *text = NULL;
  _structured_mode_t structured = initial_structured;
  gboolean wide_limits = FALSE;
  int attempt = 0;

  while(attempt < DT_ASSISTANT_HTTP_ATTEMPTS)
  {
    attempt++;
    if(error)
    {
      g_free(*error);
      *error = NULL;
    }

    const gint64 build_started_us = g_get_monotonic_time();
    char *body = _build_request_body(config, system_prompt, user_prompt,
                                     image_base64, structured, wide_limits);
    build_s += (double)(g_get_monotonic_time() - build_started_us) / 1e6;
    if(!body)
    {
      if(error) *error = g_strdup(_("could not build the request"));
      break;
    }

    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, (long)strlen(body));
    g_string_truncate(response, 0);

    dt_print(DT_DEBUG_AI,
             "[assistant] attempt %d/%d: POST %zu bytes, structure=%s, "
             "wide_limits=%s",
             attempt, DT_ASSISTANT_HTTP_ATTEMPTS, strlen(body),
             _structured_mode_name(structured), wide_limits ? "on" : "off");

    const gint64 http_started_us = g_get_monotonic_time();
    const CURLcode result = curl_easy_perform(curl);
    http_s += (double)(g_get_monotonic_time() - http_started_us) / 1e6;
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    g_free(body);

    dt_print(DT_DEBUG_AI,
             "[assistant] attempt %d: curl=%s HTTP=%ld response=%zu bytes",
             attempt, curl_easy_strerror(result), http_code, response->len);

    int limit = DT_ASSISTANT_HTTP_ATTEMPTS;
    gboolean wait_before_retry = TRUE;

    if(result == CURLE_ABORTED_BY_CALLBACK && cancel && g_atomic_int_get(cancel))
    {
      if(error) *error = g_strdup(_("request cancelled"));
      break;
    }
    else if(result == CURLE_OPERATION_TIMEDOUT)
    {
      limit = DT_ASSISTANT_NET_ATTEMPTS;
      if(error)
        *error = g_strdup_printf(_("the local model server did not answer within "
                                   "%d seconds. The model may still be loading, or "
                                   "it may be too large for this machine. Try a "
                                   "smaller model."),
                                 config->timeout_s);
    }
    else if(result == CURLE_COULDNT_CONNECT
            || result == CURLE_COULDNT_RESOLVE_HOST
            || result == CURLE_SEND_ERROR
            || result == CURLE_RECV_ERROR)
    {
      limit = DT_ASSISTANT_NET_ATTEMPTS;
      if(error)
        *error = g_strdup_printf(_("the local model server is not reachable at "
                                   "%s. Make sure it is running."),
                                 config->endpoint);
    }
    else if(result != CURLE_OK)
    {
      if(error)
        *error = (result == CURLE_WRITE_ERROR)
                   ? g_strdup(_("the model server response is too large to be processed"))
                   : g_strdup_printf(_("the local model server request failed at "
                                       "%s: %s"),
                                     config->endpoint, curl_easy_strerror(result));
      break;
    }
    else if(http_code >= 200 && http_code < 300)
    {
      gboolean truncated = FALSE;
      const gint64 parse_started_us = g_get_monotonic_time();
      text = _parse_response(config->backend, response->str, &truncated, error);
      parse_s += (double)(g_get_monotonic_time() - parse_started_us) / 1e6;
      if(text)
      {
        char *preview = _truncate_utf8(text, 600);
        dt_print(DT_DEBUG_AI, "[assistant] answer (%zu bytes): %s", strlen(text),
                 preview);
        g_free(preview);
      }
      else if(error && *error)
        dt_print(DT_DEBUG_AI, "[assistant] parse error: %s", *error);

      if(truncated && !wide_limits && attempt < DT_ASSISTANT_HTTP_ATTEMPTS)
      {
        dt_print(DT_DEBUG_AI,
                 "[assistant] answer hit the token limit; retrying with a "
                 "larger budget");
        wide_limits = TRUE;
        g_free(text);
        text = NULL;
        wait_before_retry = FALSE;
      }
      else
        break;
    }
    else if(http_code == 400
            && structured != DT_ASSISTANT_STRUCTURED_NONE
            && attempt < DT_ASSISTANT_HTTP_ATTEMPTS)
    {
      // Prefer a schema, then fall back to JSON mode, then to plain text with
      // the prompt/validator. Some local models do not accept a schema.
      const _structured_mode_t next
        = (structured == DT_ASSISTANT_STRUCTURED_SCHEMA)
            ? DT_ASSISTANT_STRUCTURED_JSON
            : DT_ASSISTANT_STRUCTURED_NONE;
      dt_print(DT_DEBUG_AI,
               "[assistant] HTTP 400 with structure=%s; retrying with %s",
               _structured_mode_name(structured), _structured_mode_name(next));
      structured = next;
      wait_before_retry = FALSE;
    }
    else if(http_code == 408 || http_code == 429 || http_code >= 500)
    {
      if(error)
      {
        char *detail = _error_from_body(response->str);
        *error = g_strdup_printf(_("the local model server returned HTTP %ld: %s"),
                                 http_code, detail ? detail : "");
        g_free(detail);
      }
    }
    else
    {
      // permanent client error (404, 401, 403, unsupported request, ...)
      if(error)
      {
        char *detail = _error_from_body(response->str);
        if(http_code == 404 && config->backend == DT_ASSISTANT_BACKEND_OLLAMA)
          *error = g_strdup_printf(_("Ollama model '%s' is not installed. "
                                     "Open Preferences > Assistant and click Detect."),
                                   config->model);
        else if(http_code == 404)
          *error = g_strdup_printf(_("the local server does not expose model "
                                     "'%s'. Load it in LM Studio, vLLM or "
                                     "llama.cpp, then click Detect."),
                                   config->model);
        else
          *error = g_strdup_printf(_("the local model server returned HTTP %ld: %s"),
                                   http_code, detail ? detail : "");
        g_free(detail);
      }
      break;
    }

    if(attempt >= limit) break;
    dt_print(DT_DEBUG_AI, "[assistant] retrying after attempt %d (limit %d)",
             attempt, limit);
    if(wait_before_retry) _assistant_backoff(cancel, attempt);
    if(cancel && g_atomic_int_get(cancel))
    {
      if(error)
      {
        g_free(*error);
        *error = g_strdup(_("request cancelled"));
      }
      break;
    }
  }

  curl_slist_free_all(headers);
  dt_print(DT_DEBUG_AI,
           "[assistant] timings: total=%.3fs build=%.3fs http=%.3fs "
           "parse=%.3fs attempts=%d prompt=%zuB response_last=%zuB",
           (double)(g_get_monotonic_time() - chat_started_us) / 1e6, build_s,
           http_s, parse_s, attempt,
           user_prompt ? strlen(user_prompt) : 0, response->len);

  curl_easy_cleanup(curl);
  g_string_free(response, TRUE);

  if(!text && error && !*error)
    *error = g_strdup(_("request failed"));

  if(!text && error && *error)
    dt_print(DT_DEBUG_AI, "[assistant] chat failed after %d attempt(s): %s",
             attempt, *error);

  return text;
}

char *dt_assistant_chat(const dt_assistant_config_t *config,
                        const char *system_prompt,
                        const char *user_prompt,
                        const char *image_base64,
                        volatile gint *cancel,
                        char **error)
{
  return _chat(config, system_prompt, user_prompt, image_base64,
               DT_ASSISTANT_STRUCTURED_SCHEMA, cancel, error);
}

char *dt_assistant_chat_json(const dt_assistant_config_t *config,
                             const char *system_prompt,
                             const char *user_prompt,
                             const char *image_base64,
                             volatile gint *cancel,
                             char **error)
{
  return _chat(config, system_prompt, user_prompt, image_base64,
               DT_ASSISTANT_STRUCTURED_JSON, cancel, error);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
