add_library(shader_reference STATIC EXCLUDE_FROM_ALL
        src/ApproximateMath.cpp
        src/BlockCompression.cpp
        src/ComputeInterpreter.cpp
        src/DataShare.cpp
        src/Division.cpp
        src/ElementFormat.cpp
        src/ImageDescriptor.cpp
        src/ImageReader.cpp
        src/ImageSampler.cpp
        src/ImageUnit.cpp
        src/ImageView.cpp
        src/Instruction.cpp
        src/MemoryUnit.cpp
        src/RayUnit.cpp
        src/ReciprocalUnit.cpp
        src/ScalarUnit.cpp
        src/SurfaceLayout.cpp
        src/SwizzleEquation.cpp
        src/TexelAddressing.cpp
        src/TexelFormat.cpp
        src/TranscendentalUnit.cpp
        src/VectorDecode.cpp
        src/VectorUnit.cpp
)
target_include_directories(shader_reference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(shader_reference PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_test_executable(shader_reference_instruction_tests NO_RUNTIME_DLL_STAGING tests/InstructionTests.cpp)
    add_test_executable(shader_reference_interpreter_tests NO_RUNTIME_DLL_STAGING tests/InterpreterTests.cpp)
    add_test_executable(shader_reference_image_tests NO_RUNTIME_DLL_STAGING tests/ImageTests.cpp)
    add_test_executable(shader_reference_ray_tests NO_RUNTIME_DLL_STAGING tests/RayTests.cpp)
    foreach(executable IN ITEMS shader_reference_instruction_tests shader_reference_interpreter_tests shader_reference_image_tests shader_reference_ray_tests)
        target_link_libraries(${executable} PRIVATE shader_reference)
        set_target_properties(${executable} PROPERTIES CXX_EXTENSIONS OFF)
    endforeach()
    add_test(NAME shader_reference_instructions COMMAND shader_reference_instruction_tests)
    add_test(NAME shader_reference_interpreter COMMAND shader_reference_interpreter_tests)
    add_test(NAME shader_reference_images COMMAND shader_reference_image_tests)
    add_test(NAME shader_reference_rays COMMAND shader_reference_ray_tests)
    set_tests_properties(shader_reference_instructions shader_reference_interpreter shader_reference_images shader_reference_rays PROPERTIES TIMEOUT 30)
endif()
