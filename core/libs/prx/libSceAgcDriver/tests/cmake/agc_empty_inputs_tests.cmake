if(BUILD_TESTING)
    add_test_executable(agc_empty_inputs_tests
            tests/EmptyInputs.cpp
            tools/PassRecord.cpp
            Execution/src/FrameCapture.cpp
            Graphics/src/ColorTargetLayout.cpp
            Graphics/src/GuestTextureResource.cpp
            Graphics/src/RuntimeSwitches.cpp
            Graphics/src/TextureFormat.cpp
            Graphics/src/TextureTiling.cpp)
    target_include_directories(agc_empty_inputs_tests PRIVATE ${LIBS_INCLUDE_DIR} ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
    target_link_libraries(agc_empty_inputs_tests PRIVATE shader_recompiler_agc_driver libc libzstd_static)
    set_target_properties(agc_empty_inputs_tests PROPERTIES CXX_EXTENSIONS OFF)
    configure_windows_unwind(agc_empty_inputs_tests)
    add_dependencies(agc_empty_inputs_tests agc_empty_inputs)
    add_test(NAME agc_empty_inputs COMMAND agc_empty_inputs_tests $<TARGET_FILE:agc_empty_inputs> "${CMAKE_CURRENT_BINARY_DIR}/empty inputs")
    set_tests_properties(agc_empty_inputs PROPERTIES TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_empty_inputs PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
