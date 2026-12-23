add_library(shader_reference STATIC EXCLUDE_FROM_ALL
        src/Instruction.cpp
)
target_include_directories(shader_reference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(shader_reference PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_test_executable(shader_reference_instruction_tests NO_RUNTIME_DLL_STAGING tests/InstructionTests.cpp)
    target_link_libraries(shader_reference_instruction_tests PRIVATE shader_reference)
    set_target_properties(shader_reference_instruction_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME shader_reference_instructions COMMAND shader_reference_instruction_tests)
    set_tests_properties(shader_reference_instructions PROPERTIES TIMEOUT 30)
endif()
