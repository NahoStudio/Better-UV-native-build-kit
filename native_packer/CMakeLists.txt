cmake_minimum_required(VERSION 3.18)
project(better_uv_pack LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUV_ENABLE_VULKAN "Enable Phase 4 Vulkan Compute GPU backend" OFF)

# Match exact filenames expected by better_uv/pack_native.py
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" BUV_PROC)
set(BUV_IS_ARM FALSE)
if(BUV_PROC MATCHES "arm|aarch64")
    set(BUV_IS_ARM TRUE)
endif()

if(WIN32)
    if(BUV_IS_ARM)
        set(BUV_OUT_NAME "better_uv_pack_win_arm64")
    else()
        set(BUV_OUT_NAME "better_uv_pack_win_x64")
    endif()
elseif(APPLE)
    if(CMAKE_OSX_ARCHITECTURES MATCHES ";" )
        set(BUV_OUT_NAME "better_uv_pack_macos_universal")
    elseif(BUV_IS_ARM OR CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        set(BUV_OUT_NAME "better_uv_pack_macos_arm64")
    else()
        set(BUV_OUT_NAME "better_uv_pack_macos_x64")
    endif()
else()
    if(BUV_IS_ARM)
        set(BUV_OUT_NAME "better_uv_pack_linux_arm64")
    else()
        set(BUV_OUT_NAME "better_uv_pack_linux_x64")
    endif()
endif()

set(BUV_SOURCES
    better_uv_pack_core.cpp
)

add_library(better_uv_pack SHARED ${BUV_SOURCES})

set_target_properties(better_uv_pack PROPERTIES
    PREFIX ""
    OUTPUT_NAME "${BUV_OUT_NAME}"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

target_compile_definitions(better_uv_pack PRIVATE BUV_PACK_EXPORTS)

if(MSVC)
    target_compile_options(better_uv_pack PRIVATE /O2 /Oi /Ot /GL /W3 /EHsc /MD)
    target_link_options(better_uv_pack PRIVATE /LTCG)
else()
    target_compile_options(better_uv_pack PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
    find_package(Threads REQUIRED)
    target_link_libraries(better_uv_pack PRIVATE Threads::Threads)
    if(WIN32)
        # Static link MinGW runtime so the DLL has zero external MinGW dependencies!
        target_link_options(better_uv_pack PRIVATE -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
    endif()
endif()

# Phase 4 Vulkan hook (activated automatically when Phase 4 vulkan backend is added)
if(BUV_ENABLE_VULKAN)
    find_package(Vulkan REQUIRED)
    target_compile_definitions(better_uv_pack PRIVATE BUV_HAS_VULKAN=1)
    target_link_libraries(better_uv_pack PRIVATE Vulkan::Vulkan)
endif()

# Copy built binary directly into ../better_uv/bin/
set(BUV_DEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../better_uv/bin")
add_custom_command(TARGET better_uv_pack POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${BUV_DEST_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:better_uv_pack> "${BUV_DEST_DIR}/"
    COMMENT "Copying $<TARGET_FILE_NAME:better_uv_pack> -> better_uv/bin/"
)
