if(BUILD_TESTING)
    add_test_executable(agc_live_compare_tests
            tests/LiveCompare.cpp
            tools/PassRecord.cpp
            tools/SurfaceSummary.cpp
            Execution/src/FrameCapture.cpp
            Graphics/src/ColorTargetLayout.cpp
            Graphics/src/GuestTextureResource.cpp
            Graphics/src/RuntimeSwitches.cpp
            Graphics/src/TextureFormat.cpp
            Graphics/src/TextureTiling.cpp)
    target_include_directories(agc_live_compare_tests PRIVATE ${LIBS_INCLUDE_DIR} ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
    target_link_libraries(agc_live_compare_tests PRIVATE shader_recompiler_agc_driver libc libzstd_static)
    set_target_properties(agc_live_compare_tests PROPERTIES CXX_EXTENSIONS OFF)
    configure_windows_unwind(agc_live_compare_tests)
    add_dependencies(agc_live_compare_tests agc_live_compare)
    add_test(NAME agc_live_compare COMMAND agc_live_compare_tests $<TARGET_FILE:agc_live_compare> "${CMAKE_CURRENT_BINARY_DIR}/live compare")
    set_tests_properties(agc_live_compare PROPERTIES TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_live_compare PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
    if(TEST agc_driver_frame_replay_single_sample_depth)
        add_dependencies(agc_live_compare_tests agc_frame_replay)
        set_tests_properties(agc_driver_frame_replay_single_sample_depth PROPERTIES FIXTURES_SETUP agc_single_sample_depth_capture)
        add_test(NAME agc_live_compare_replays COMMAND agc_live_compare_tests $<TARGET_FILE:agc_live_compare> $<TARGET_FILE:agc_frame_replay>
                "${CMAKE_CURRENT_BINARY_DIR}/frame-replay-single-sample-depth-capture" "${CMAKE_CURRENT_BINARY_DIR}/live compare replays")
        set_tests_properties(agc_live_compare_replays PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" FIXTURES_REQUIRED agc_single_sample_depth_capture SKIP_RETURN_CODE 77 TIMEOUT 60)
        if(WIN32)
            set_tests_properties(agc_live_compare_replays PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        endif()
    endif()
endif()
