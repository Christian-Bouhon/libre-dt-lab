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

static void _enable(void)
{
  dt_assistant_accept_consent();
  dt_assistant_set_enabled(TRUE);
}

static dt_assistant_config_t _config(const char *endpoint, const char *model)
{
  dt_assistant_config_t config = { 0 };
  config.endpoint = g_strdup(endpoint);
  config.model = g_strdup(model);
  config.timeout_s = 600;
  return config;
}

static void test_endpoint_allowed(void **state)
{
  (void)state;
  const char *const allowed[] = {
    "http://localhost:11434/api/chat",
    "http://127.0.0.1:11434/api/chat",
    "http://127.2.3.4:8080/api/chat",
    "http://[::1]:11434/api/chat",
    "https://[::1]/api/chat",
    "http://192.168.2.143:11434/api/chat",
    "http://192.168.2.143:11434/api/chat/",
    "http://10.0.0.5:11434/api/chat",
    "http://172.16.0.1:11434/api/chat",
    "http://172.31.255.254:11434/api/chat",
    "http://[fd00::1]:11434/api/chat",
    "http://127.0.0.1:1234/v1/chat/completions",
    "http://127.0.0.1:1234/v1/chat/completions/",
    "http://192.168.2.143:8000/v1/chat/completions",
    "http://[::1]:8080/v1/chat/completions",
    "http://10.0.0.5:1234/v1/chat/completions",
  };
  for(size_t i = 0; i < G_N_ELEMENTS(allowed); i++)
    assert_true(dt_assistant_endpoint_is_allowed(allowed[i]));
}

static void test_endpoint_rejected(void **state)
{
  (void)state;
  const char *const rejected[] = {
    NULL,
    "",
    "http://",
    "http://[::1",
    "not a URL",
    "http://example.com/api/chat",
    "https://example.com/api/chat",
    "https://api.openai.com/api/chat",
    "https://8.8.8.8/api/chat",
    "http://172.32.0.1:11434/api/chat",
    "http://0.0.0.0:11434/api/chat",
    "http://169.254.1.1:11434/api/chat",
    "http://[fe80::1]:11434/api/chat",
    "http://localhost.example.com/api/chat",
    "http://localhost@example.com/api/chat",
    "http://192.168.2.143:11434/api/tags",
    "http://192.168.2.143:11434/v1/chat",
    "http://192.168.2.143:11434/v1/models",
    "http://192.168.2.143:11434/v1/chat/completions/extra",
    "http://192.168.2.143:11434/api/chat?x=1",
    "http://192.168.2.143:11434/api/chat#frag",
    "http://user:pass@192.168.2.143:11434/api/chat",
    "http://192.168.2.143:0/api/chat",
    "http://192.168.2.143:70000/api/chat",
  };
  for(size_t i = 0; i < G_N_ELEMENTS(rejected); i++)
    assert_false(dt_assistant_endpoint_is_allowed(rejected[i]));
}

static void test_backend_from_endpoint(void **state)
{
  (void)state;
  assert_int_equal(dt_assistant_backend_from_endpoint(
                     "http://127.0.0.1:11434/api/chat"),
                   DT_ASSISTANT_BACKEND_OLLAMA);
  assert_int_equal(dt_assistant_backend_from_endpoint(
                     "http://127.0.0.1:1234/v1/chat/completions"),
                   DT_ASSISTANT_BACKEND_OPENAI);
  assert_int_equal(dt_assistant_backend_from_endpoint(
                     "http://127.0.0.1:1234/v1/chat/completions/"),
                   DT_ASSISTANT_BACKEND_OPENAI);
  assert_int_equal(dt_assistant_backend_from_endpoint(NULL),
                   DT_ASSISTANT_BACKEND_OLLAMA);
}

static void test_model_locality(void **state)
{
  (void)state;
  assert_true(dt_assistant_model_is_local("qwen2.5:7b"));
  assert_true(dt_assistant_model_is_local("llama3.1:8b"));
  assert_true(dt_assistant_model_is_local("gemma3:4b"));
  assert_false(dt_assistant_model_is_local("gpt-oss:120b-cloud"));
  assert_false(dt_assistant_model_is_local("foo:cloud"));
  assert_false(dt_assistant_model_is_local(""));
  assert_false(dt_assistant_model_is_local(NULL));
}

static void test_vision_rejection_classification(void **state)
{
  (void)state;
  assert_true(dt_assistant_error_is_vision_rejected(
    "Ollama returned HTTP 400: this model does not support image input"));
  assert_true(dt_assistant_error_is_vision_rejected(
    "Ollama returned HTTP 400: multimodal content is not supported"));
  assert_true(dt_assistant_error_is_vision_rejected(
    "Ollama returned HTTP 422: This Model Does Not Support Image Input"));
  assert_false(dt_assistant_error_is_vision_rejected(
    "Ollama returned HTTP 413: request entity too large"));
  assert_false(dt_assistant_error_is_vision_rejected(
    "Ollama returned HTTP 401: bad key"));
  assert_false(dt_assistant_error_is_vision_rejected("network error"));
}

static void test_disabled_assistant_blocks_requests(void **state)
{
  (void)state;
  dt_assistant_set_enabled(FALSE);

  dt_assistant_config_t config
    = _config("http://127.0.0.1:11434/api/chat", "qwen2.5:7b");
  char *reason = NULL;
  assert_false(dt_assistant_config_is_ready(&config, &reason));
  assert_non_null(reason);
  assert_true(reason[0] != '\0');
  g_free(reason);
  dt_assistant_config_clear(&config);
}

static void test_config_ready_local(void **state)
{
  (void)state;
  _enable();
  dt_assistant_config_t config
    = _config("http://192.168.2.143:11434/api/chat", "qwen2.5:7b");
  char *reason = NULL;
  assert_true(dt_assistant_config_is_ready(&config, &reason));
  assert_null(reason);
  dt_assistant_config_clear(&config);

  config = _config("http://192.168.2.143:1234/v1/chat/completions",
                   "local-model");
  reason = NULL;
  assert_true(dt_assistant_config_is_ready(&config, &reason));
  assert_null(reason);
  dt_assistant_config_clear(&config);
}

static void test_config_rejects_public_and_cloud(void **state)
{
  (void)state;
  _enable();
  dt_assistant_config_t config
    = _config("https://example.com/api/chat", "qwen2.5:7b");
  char *reason = NULL;
  assert_false(dt_assistant_config_is_ready(&config, &reason));
  assert_non_null(reason);
  g_free(reason);
  dt_assistant_config_clear(&config);

  config = _config("http://127.0.0.1:11434/api/chat", "gpt-oss:120b-cloud");
  reason = NULL;
  assert_false(dt_assistant_config_is_ready(&config, &reason));
  assert_non_null(reason);
  g_free(reason);
  dt_assistant_config_clear(&config);
}

static void test_config_defaults_and_canonical_host(void **state)
{
  (void)state;
  _enable();
  dt_conf_set_string(DT_ASSISTANT_CONF_ENDPOINT,
                     "http://localhost:11434/api/chat");
  dt_conf_set_string(DT_ASSISTANT_CONF_MODEL, "qwen2.5:7b");

  dt_assistant_config_t config = dt_assistant_config_load();
  assert_string_equal(config.endpoint, "http://127.0.0.1:11434/api/chat");
  assert_string_equal(config.model, "qwen2.5:7b");
  dt_assistant_config_clear(&config);
}

static void test_legacy_config_migrates(void **state)
{
  (void)state;
  _enable();
  dt_conf_remove_key(DT_ASSISTANT_CONF_ENDPOINT);
  dt_conf_remove_key(DT_ASSISTANT_CONF_MODEL);
  dt_conf_set_string(DT_ASSISTANT_LEGACY_ENDPOINT,
                     "http://192.168.2.50:11434/api/chat");
  dt_conf_set_string(DT_ASSISTANT_LEGACY_MODEL, "llama3.1:8b");

  dt_assistant_config_t config = dt_assistant_config_load();
  assert_string_equal(config.endpoint, "http://192.168.2.50:11434/api/chat");
  assert_string_equal(config.model, "llama3.1:8b");
  dt_assistant_config_clear(&config);

  assert_string_equal(dt_conf_get_string_const(DT_ASSISTANT_CONF_ENDPOINT),
                      "http://192.168.2.50:11434/api/chat");
  assert_string_equal(dt_conf_get_string_const(DT_ASSISTANT_CONF_MODEL),
                      "llama3.1:8b");
  assert_false(dt_conf_key_exists(DT_ASSISTANT_LEGACY_ENDPOINT));
  assert_false(dt_conf_key_exists(DT_ASSISTANT_LEGACY_MODEL));
}

static void test_legacy_public_endpoint_falls_back(void **state)
{
  (void)state;
  _enable();
  dt_conf_remove_key(DT_ASSISTANT_CONF_ENDPOINT);
  dt_conf_remove_key(DT_ASSISTANT_CONF_MODEL);
  dt_conf_set_string(DT_ASSISTANT_LEGACY_ENDPOINT,
                     "https://api.deepseek.com/chat/completions");
  dt_conf_set_string(DT_ASSISTANT_LEGACY_MODEL, "deepseek-chat");

  dt_assistant_config_t config = dt_assistant_config_load();
  assert_string_equal(config.endpoint,
                      "http://127.0.0.1:11434/api/chat");
  assert_string_equal(config.model, "deepseek-chat");
  dt_assistant_config_clear(&config);
}

static void test_legacy_cloud_model_is_cleared(void **state)
{
  (void)state;
  _enable();
  dt_conf_set_string(DT_ASSISTANT_CONF_ENDPOINT,
                     "http://127.0.0.1:11434/api/chat");
  dt_conf_set_string(DT_ASSISTANT_CONF_MODEL, "gpt-oss:120b-cloud");

  dt_assistant_config_t config = dt_assistant_config_load();
  assert_string_equal(config.model, "");
  dt_assistant_config_clear(&config);
}

int main(int argc, char *argv[])
{
  (void)argc;
  (void)argv;
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_endpoint_allowed),
    cmocka_unit_test(test_endpoint_rejected),
    cmocka_unit_test(test_backend_from_endpoint),
    cmocka_unit_test(test_model_locality),
    cmocka_unit_test(test_vision_rejection_classification),
    cmocka_unit_test(test_disabled_assistant_blocks_requests),
    cmocka_unit_test(test_config_ready_local),
    cmocka_unit_test(test_config_rejects_public_and_cloud),
    cmocka_unit_test(test_config_defaults_and_canonical_host),
    cmocka_unit_test(test_legacy_config_migrates),
    cmocka_unit_test(test_legacy_public_endpoint_falls_back),
    cmocka_unit_test(test_legacy_cloud_model_is_cleared),
  };

  return cmocka_run_group_tests(tests, _setup, NULL);
}
