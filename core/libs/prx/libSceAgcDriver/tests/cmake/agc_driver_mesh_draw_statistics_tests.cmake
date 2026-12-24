if(BUILD_TESTING)
    add_test(NAME agc_driver_mesh_draw_statistics_mesh_queries COMMAND agc_driver_mesh_draw_statistics_tests --mesh-queries)
    set_tests_properties(agc_driver_mesh_draw_statistics agc_driver_mesh_draw_statistics_mesh_queries PROPERTIES
            ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1" SKIP_RETURN_CODE 77 TIMEOUT 30 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            FAIL_REGULAR_EXPRESSION "SYNC-HAZARD-|VUID-|was not found but was requested by env var VK_INSTANCE_LAYERS")
    if(WIN32)
        set_tests_properties(agc_driver_mesh_draw_statistics_mesh_queries PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
