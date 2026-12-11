add_cmocka_test(test_assistant_endpoint
                SOURCES test_assistant_endpoint.c
                LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_assistant_plan
                SOURCES test_assistant_plan.c
                LINK_LIBRARIES lib_darktable cmocka)
target_compile_definitions(test_assistant_plan PRIVATE
                           DT_ASSISTANT_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/data")

add_cmocka_test(test_assistant_stats
                SOURCES test_assistant_stats.c
                LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_assistant_candidates
                SOURCES test_assistant_candidates.c
                LINK_LIBRARIES lib_darktable cmocka)
target_compile_definitions(test_assistant_candidates PRIVATE
                           DT_ASSISTANT_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/data")

add_cmocka_test(test_assistant_diagnosis
                SOURCES test_assistant_diagnosis.c
                LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_assistant_series
                SOURCES test_assistant_series.c
                LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_assistant_job
                SOURCES test_assistant_job.c
                LINK_LIBRARIES lib_darktable cmocka)

# Windows: libs have to be copied next to the executable
if(WIN32)
    _copy_required_library(test_assistant_endpoint lib_darktable)
    _copy_required_library(test_assistant_plan lib_darktable)
    _copy_required_library(test_assistant_stats lib_darktable)
    _copy_required_library(test_assistant_candidates lib_darktable)
    _copy_required_library(test_assistant_diagnosis lib_darktable)
    _copy_required_library(test_assistant_series lib_darktable)
    _copy_required_library(test_assistant_job lib_darktable)
endif(WIN32)
