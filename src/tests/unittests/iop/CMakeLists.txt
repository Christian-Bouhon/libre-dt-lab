add_cmocka_mock_test(test_filmicrgb
                     SOURCES test_filmicrgb.c ../util/testimg.c
                     LINK_LIBRARIES lib_darktable cmocka
                     MOCKS dt_iop_color_picker_reset)

add_cmocka_test(test_rcd_debias
                SOURCES test_rcd_debias.c
                LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_3dcf
                SOURCES test_3dcf.c
                LINK_LIBRARIES lib_darktable cmocka)

# Windows: libs have to be copied next to the executable
if(WIN32)
    _copy_required_library(test_filmicrgb lib_darktable)
    _copy_required_library(test_3dcf lib_darktable)
endif(WIN32)
