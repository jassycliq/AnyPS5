if(BUILD_TESTING)
    add_test_executable(agc_pass_census_tests
            tests/PassCensus.cpp
            tools/PassRecord.cpp
            Execution/src/FrameCapture.cpp
            Graphics/src/ColorTargetLayout.cpp
            Graphics/src/GuestTextureResource.cpp
            Graphics/src/RuntimeSwitches.cpp
            Graphics/src/TextureFormat.cpp
            Graphics/src/TextureTiling.cpp)
    target_include_directories(agc_pass_census_tests PRIVATE ${LIBS_INCLUDE_DIR} ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
    target_link_libraries(agc_pass_census_tests PRIVATE shader_recompiler_agc_driver libc libzstd_static)
    set_target_properties(agc_pass_census_tests PROPERTIES CXX_EXTENSIONS OFF)
    configure_windows_unwind(agc_pass_census_tests)
    add_dependencies(agc_pass_census_tests agc_pass_census)
    add_test(NAME agc_pass_census COMMAND agc_pass_census_tests $<TARGET_FILE:agc_pass_census> "${CMAKE_CURRENT_BINARY_DIR}/pass census")
    set_tests_properties(agc_pass_census PROPERTIES TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_pass_census PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
