#include "OracleCommand.hpp"
#include "ReferenceOracleDispatch.hpp"

int main(int argc, char** argv) {
    return RunOracleCommand({argv, static_cast<std::size_t>(argc)}, "agc_reference_oracle_runner", RunReferenceOracleKernel);
}
