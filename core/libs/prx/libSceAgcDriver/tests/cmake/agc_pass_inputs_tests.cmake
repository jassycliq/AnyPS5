if(BUILD_TESTING)
    add_test_executable(agc_pass_inputs_tests
            tests/PassInputs.cpp
            tools/PassInputs.cpp
            tools/PassInputWriter.cpp)
    target_include_directories(agc_pass_inputs_tests PRIVATE ${LIBS_INCLUDE_DIR} ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
    target_link_libraries(agc_pass_inputs_tests PRIVATE shader_recompiler_agc_driver libc)
    set_target_properties(agc_pass_inputs_tests PROPERTIES CXX_EXTENSIONS OFF)
    configure_windows_unwind(agc_pass_inputs_tests)
    add_test(NAME agc_pass_inputs COMMAND agc_pass_inputs_tests "${CMAKE_CURRENT_BINARY_DIR}/pass inputs")
    set_tests_properties(agc_pass_inputs PROPERTIES TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_pass_inputs PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
