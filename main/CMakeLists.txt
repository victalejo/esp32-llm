idf_component_register(SRCS "main.c" "llama2.c" "parallel_esp.c" INCLUDE_DIRS ".")
# Round every float operation on its own (no fused multiply-add, which gcc and
# clang place differently), so test/run_host_test.sh computes on the host bit
# for bit what the board computes.
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)
