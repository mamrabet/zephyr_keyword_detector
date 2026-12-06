# 1. Minimum CMake version required
cmake_minimum_required(VERSION 3.20.0)

# 2. Load Zephyr's build system & ARM cross-compiler (MUST come BEFORE project!)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})

# 3. Name your project 
project(keyword_detector LANGUAGES C CXX)

# 4. Tell Zephyr which .c files belong to your app
target_sources(app PRIVATE
    src/main.c
    src/led_ctrl.c
    src/dsp_features.c
    src/inference.cpp
    src/audio_source.c
)

# 5. Include Generated Headers Directly
target_include_directories(app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../ml/artifacts/c_headers
)