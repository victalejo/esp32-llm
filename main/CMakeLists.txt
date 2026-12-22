idf_component_register(SRCS "main.c" "llama2.c" "parallel_esp.c" "web.c"
                       INCLUDE_DIRS "."
                       EMBED_TXTFILES "web/index.html")
# Round every float operation on its own (no fused multiply-add, which gcc and
# clang place differently), so test/run_host_test.sh computes on the host bit
# for bit what the board computes.
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)

# Wi-Fi credentials come from the environment when CMake configures, and only
# land in build/ (ignored by git):
#   WIFI_SSID=... WIFI_PASSWORD=... idf.py reconfigure build
# Written as byte arrays so any character in them needs no escaping.
function(c_bytes out str)
    string(HEX "${str}" hex)
    string(REGEX REPLACE "(..)" "0x\\1, " bytes "${hex}")
    set(${out} "{${bytes}0x00}" PARENT_SCOPE)
endfunction()
c_bytes(ssid "$ENV{WIFI_SSID}")
c_bytes(password "$ENV{WIFI_PASSWORD}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/wifi_credentials.h.new"
     "static const char WIFI_SSID_BYTES[] = ${ssid};\nstatic const char WIFI_PASSWORD_BYTES[] = ${password};\n")
# copy only when it changed, so a reconfigure does not rebuild web.c every time
configure_file("${CMAKE_CURRENT_BINARY_DIR}/wifi_credentials.h.new"
               "${CMAKE_CURRENT_BINARY_DIR}/wifi_credentials.h" COPYONLY)
target_include_directories(${COMPONENT_LIB} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
