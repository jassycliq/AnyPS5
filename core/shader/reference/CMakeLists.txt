add_library(shader_reference STATIC EXCLUDE_FROM_ALL
        src/ApproximateMath.cpp
        src/ComputeInterpreter.cpp
        src/DataShare.cpp
        src/Division.cpp
        src/ElementFormat.cpp
        src/ImageUnit.cpp
        src/Instruction.cpp
        src/MemoryUnit.cpp
        src/ReciprocalUnit.cpp
        src/ScalarUnit.cpp
        src/TranscendentalUnit.cpp
        src/VectorDecode.cpp
        src/VectorUnit.cpp
)
target_include_directories(shader_reference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(shader_reference PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_test_executable(shader_reference_instruction_tests NO_RUNTIME_DLL_STAGING tests/InstructionTests.cpp)
    add_test_executable(shader_reference_interpreter_tests NO_RUNTIME_DLL_STAGING tests/InterpreterTests.cpp)
    foreach(executable IN ITEMS shader_reference_instruction_tests shader_reference_interpreter_tests)
        target_link_libraries(${executable} PRIVATE shader_reference)
        set_target_properties(${executable} PROPERTIES CXX_EXTENSIONS OFF)
    endforeach()
    add_test(NAME shader_reference_instructions COMMAND shader_reference_instruction_tests)
    add_test(NAME shader_reference_interpreter COMMAND shader_reference_interpreter_tests)
    set_tests_properties(shader_reference_instructions shader_reference_interpreter PROPERTIES TIMEOUT 30)
endif()
