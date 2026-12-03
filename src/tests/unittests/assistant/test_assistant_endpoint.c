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

#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <cmocka.h>

#include "common/assistant/assistant_provider.h"
#include "common/darktable.h"
#include "control/conf.h"

static dt_conf_t _conf;

static int _setup(void **state)
{
  (void)state;
  if(!_conf.table)
  {
    memset(&_conf, 0, sizeof(_conf));
    _conf.x_confgen = g_hash_table_new(g_str_hash, g_str_equal);
    darktable.conf = &_conf;
    dt_conf_init(&_conf, "", FALSE, NULL);
  }
  g_hash_table_remove_all(_conf.table);
  g_hash_table_remove_all(_conf.override_entries);
  return 0;
}

static gboolean _check_endpoint(const char *endpoint, char **reason)
{
  dt_assistant_accept_consent();
  dt_assistant_set_enabled(TRUE);

  dt_assistant_config_t config = { 0 };
  config.provider = DT_ASSISTANT_PROVIDER_OPENAI;
  config.preset = g_strdup("custom");
  config.endpoint = g_strdup(endpoint);
  config.model = g_strdup("test-model");
  config.cloud = FALSE;
  config.needs_key = FALSE;
  if(reason) *reason = NULL;
  const gboolean ready = dt_assistant_config_is_ready(&config, reason);
  dt_assistant_config_clear(&config);
  return ready;
}

static gboolean _endpoint_ready(const char *endpoint)
{
  char *reason = NULL;
  const gboolean ready = _check_endpoint(endpoint, &reason);
  g_free(reason);
  return ready;
}

static void test_http_localhost(void **state)
{
  (void)state;
  assert_true(_endpoint_ready("http://localhost:11434/api/chat"));
}

static void test_http_ipv4_loopback(void **state)
{
  (void)state;
  assert_true(_endpoint_ready("http://127.0.0.1:8080/v1/chat/completions"));
  assert_true(_endpoint_ready("http://127.2.3.4/v1/chat/completions"));
}

static void test_http_ipv6_loopback(void **state)
{
  (void)state;
  assert_true(_endpoint_ready("http://[::1]:8080/v1/chat/completions"));
}

static void test_http_remote_rejected(void **state)
{
  (void)state;
  assert_false(_endpoint_ready("http://example.com/v1/chat/completions"));
}

static void test_http_remote_path_localhost_rejected(void **state)
{
  (void)state;
  assert_false(_endpoint_ready("http://example.com/http://localhost/v1/chat"));
}

static void test_http_remote_query_localhost_rejected(void **state)
{
  (void)state;
  assert_false(_endpoint_ready("http://example.com/v1/chat?target=http://localhost"));
}

static void test_malformed_rejected(void **state)
{
  (void)state;
  const char *const malformed[] = {
    "http://",
    "http://[::1",
    "not a URL",
  };

  for(size_t i = 0; i < G_N_ELEMENTS(malformed); i++)
  {
    char *reason = NULL;
    assert_false(_check_endpoint(malformed[i], &reason));
    assert_non_null(reason);
    assert_true(reason[0] != '\0');
    g_free(reason);
  }
}

static void test_https_remote_allowed(void **state)
{
  (void)state;
  assert_true(_endpoint_ready("https://example.com/v1/chat/completions"));
}

static void test_lookalike_localhost_rejected(void **state)
{
  (void)state;
  assert_false(_endpoint_ready("http://localhost.example.com/v1/chat"));
}

static void test_userinfo_does_not_hide_remote_host(void **state)
{
  (void)state;
  assert_false(_endpoint_ready("http://localhost@example.com/v1/chat"));
}

static void test_vision_rejection_classification(void **state)
{
  (void)state;
  assert_true(dt_assistant_error_is_vision_rejected(
    "OpenAI returned HTTP 400: this model does not support image input"));
  assert_true(dt_assistant_error_is_vision_rejected(
    "Anthropic returned HTTP 400: multimodal content is not supported"));
  assert_true(dt_assistant_error_is_vision_rejected(
    "Custom returned HTTP 422: This Model Does Not Support Image Input"));
  assert_false(dt_assistant_error_is_vision_rejected(
    "provider returned HTTP 413: request entity too large"));
  assert_false(dt_assistant_error_is_vision_rejected(
    "authentication failed for OpenAI (HTTP 401): bad key"));
  assert_false(dt_assistant_error_is_vision_rejected("network error"));
}

static void test_legacy_providers_map_to_openai_presets(void **state)
{
  (void)state;
  assert_int_equal(dt_assistant_provider_from_string("deepseek"),
                   DT_ASSISTANT_PROVIDER_OPENAI);
  assert_string_equal(dt_assistant_preset_from_legacy_provider("deepseek"),
                      "deepseek");
  assert_int_equal(dt_assistant_provider_from_string("openrouter"),
                   DT_ASSISTANT_PROVIDER_OPENAI);
  assert_string_equal(dt_assistant_preset_from_legacy_provider("openrouter"),
                      "openrouter");
  assert_string_equal(dt_assistant_preset_from_legacy_provider("openai"),
                      "custom");
  assert_int_equal(dt_assistant_provider_from_string("gemini"),
                   DT_ASSISTANT_PROVIDER_GEMINI);
  assert_int_equal(dt_assistant_provider_from_string("anthropic"),
                   DT_ASSISTANT_PROVIDER_ANTHROPIC);
}

static void test_preset_conf_keys_preserve_existing_slots(void **state)
{
  (void)state;
  char *key = dt_assistant_preset_conf_key("deepseek", "endpoint");
  assert_string_equal(key, "plugins/assistant/deepseek/endpoint");
  g_free(key);
  key = dt_assistant_preset_conf_key("openai_gpt", "model");
  assert_string_equal(key, "plugins/assistant/openai_gpt/model");
  g_free(key);
}

static void test_endpoint_locality(void **state)
{
  (void)state;
  assert_true(dt_assistant_endpoint_is_local("http://localhost:11434/api/chat"));
  assert_true(dt_assistant_endpoint_is_local("http://127.0.0.1:8080/v1/chat"));
  assert_true(dt_assistant_endpoint_is_local("https://[::1]/v1/chat"));
  assert_false(dt_assistant_endpoint_is_local("https://api.openai.com/v1/chat"));
  assert_false(dt_assistant_endpoint_is_local(NULL));
}

static void test_disabled_assistant_blocks_requests(void **state)
{
  (void)state;
  dt_assistant_set_enabled(FALSE);

  dt_assistant_config_t config = { 0 };
  config.provider = DT_ASSISTANT_PROVIDER_OPENAI;
  config.preset = g_strdup("custom");
  config.endpoint = g_strdup("https://example.com/v1/chat/completions");
  config.model = g_strdup("test-model");
  config.cloud = FALSE;
  config.needs_key = FALSE;

  char *reason = NULL;
  assert_false(dt_assistant_config_is_ready(&config, &reason));
  assert_non_null(reason);
  assert_true(reason[0] != '\0');
  g_free(reason);
  dt_assistant_config_clear(&config);
}

static void test_legacy_config_loads_as_preset(void **state)
{
  (void)state;
  dt_conf_set_string(DT_ASSISTANT_CONF_PROVIDER, "deepseek");
  dt_conf_set_string(DT_ASSISTANT_CONF_PRESET, "");
  dt_conf_set_string("plugins/assistant/deepseek/endpoint",
                     "https://api.deepseek.com/chat/completions");
  dt_conf_set_string("plugins/assistant/deepseek/model", "deepseek-chat");

  dt_assistant_config_t config = dt_assistant_config_load();
  assert_int_equal(config.provider, DT_ASSISTANT_PROVIDER_OPENAI);
  assert_string_equal(config.preset, "deepseek");
  assert_string_equal(config.endpoint,
                      "https://api.deepseek.com/chat/completions");
  assert_string_equal(config.model, "deepseek-chat");
  assert_true(config.cloud);
  assert_true(config.needs_key);
  dt_assistant_config_clear(&config);
}

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_http_localhost),
    cmocka_unit_test(test_http_ipv4_loopback),
    cmocka_unit_test(test_http_ipv6_loopback),
    cmocka_unit_test(test_http_remote_rejected),
    cmocka_unit_test(test_http_remote_path_localhost_rejected),
    cmocka_unit_test(test_http_remote_query_localhost_rejected),
    cmocka_unit_test(test_malformed_rejected),
    cmocka_unit_test(test_https_remote_allowed),
    cmocka_unit_test(test_lookalike_localhost_rejected),
    cmocka_unit_test(test_userinfo_does_not_hide_remote_host),
    cmocka_unit_test(test_vision_rejection_classification),
    cmocka_unit_test(test_legacy_providers_map_to_openai_presets),
    cmocka_unit_test(test_preset_conf_keys_preserve_existing_slots),
    cmocka_unit_test(test_endpoint_locality),
    cmocka_unit_test(test_disabled_assistant_blocks_requests),
    cmocka_unit_test(test_legacy_config_loads_as_preset),
  };

  return cmocka_run_group_tests(tests, _setup, NULL);
}
