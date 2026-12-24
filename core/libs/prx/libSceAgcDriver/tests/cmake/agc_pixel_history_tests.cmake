if(BUILD_TESTING)
    add_test_executable(agc_pixel_history_tests
            tests/PixelHistory.cpp
            tools/PassRecord.cpp
            Execution/src/FrameCapture.cpp
            Graphics/src/ColorTargetLayout.cpp
            Graphics/src/GuestTextureResource.cpp
            Graphics/src/RuntimeSwitches.cpp
            Graphics/src/TextureFormat.cpp
            Graphics/src/TextureTiling.cpp)
    target_include_directories(agc_pixel_history_tests PRIVATE ${LIBS_INCLUDE_DIR} ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
    target_link_libraries(agc_pixel_history_tests PRIVATE shader_recompiler_agc_driver libc libzstd_static)
    set_target_properties(agc_pixel_history_tests PROPERTIES CXX_EXTENSIONS OFF)
    configure_windows_unwind(agc_pixel_history_tests)
    add_dependencies(agc_pixel_history_tests agc_pixel_history)
    add_test(NAME agc_pixel_history COMMAND agc_pixel_history_tests $<TARGET_FILE:agc_pixel_history> "${CMAKE_CURRENT_BINARY_DIR}/pixel history")
    set_tests_properties(agc_pixel_history PROPERTIES TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_pixel_history PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
