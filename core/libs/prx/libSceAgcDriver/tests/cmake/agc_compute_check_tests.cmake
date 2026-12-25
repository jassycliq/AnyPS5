if(BUILD_TESTING)
    add_test_executable(agc_compute_check_tests
            tests/ComputeCheck.cpp
            tools/PassRecord.cpp
            Execution/src/FrameCapture.cpp
            Graphics/src/ColorTargetLayout.cpp
            Graphics/src/GuestTextureResource.cpp
            Graphics/src/RuntimeSwitches.cpp
            Graphics/src/TextureFormat.cpp
            Graphics/src/TextureTiling.cpp)
    target_include_directories(agc_compute_check_tests PRIVATE ${LIBS_INCLUDE_DIR} ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
    target_link_libraries(agc_compute_check_tests PRIVATE shader_recompiler_agc_driver libc libzstd_static)
    set_target_properties(agc_compute_check_tests PROPERTIES CXX_EXTENSIONS OFF)
    configure_windows_unwind(agc_compute_check_tests)
    add_dependencies(agc_compute_check_tests agc_compute_check)
    add_test(NAME agc_compute_check COMMAND agc_compute_check_tests $<TARGET_FILE:agc_compute_check> "${CMAKE_CURRENT_BINARY_DIR}/compute check")
    set_tests_properties(agc_compute_check PROPERTIES TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_compute_check PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
