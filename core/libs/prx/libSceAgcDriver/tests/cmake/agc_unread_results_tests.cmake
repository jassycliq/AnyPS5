if(BUILD_TESTING)
    add_test_executable(agc_unread_results_tests
            tests/UnreadResults.cpp
            tools/PassRecord.cpp
            Execution/src/FrameCapture.cpp
            Graphics/src/ColorTargetLayout.cpp
            Graphics/src/GuestTextureResource.cpp
            Graphics/src/RuntimeSwitches.cpp
            Graphics/src/TextureFormat.cpp
            Graphics/src/TextureTiling.cpp)
    target_include_directories(agc_unread_results_tests PRIVATE ${LIBS_INCLUDE_DIR} ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
    target_link_libraries(agc_unread_results_tests PRIVATE shader_recompiler_agc_driver libc libzstd_static)
    set_target_properties(agc_unread_results_tests PROPERTIES CXX_EXTENSIONS OFF)
    configure_windows_unwind(agc_unread_results_tests)
    add_dependencies(agc_unread_results_tests agc_unread_results)
    add_test(NAME agc_unread_results COMMAND agc_unread_results_tests $<TARGET_FILE:agc_unread_results> "${CMAKE_CURRENT_BINARY_DIR}/unread results")
    set_tests_properties(agc_unread_results PROPERTIES TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_unread_results PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
