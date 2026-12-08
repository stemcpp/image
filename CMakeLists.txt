cmake_minimum_required(VERSION 3.21)
project(stem_image VERSION 1.3.1 LANGUAGES CXX)

option(STEM_IMAGE_WITH_HIGHWAY "Enable Google Highway SIMD acceleration in stem_image" ON)
option(STEM_IMAGE_NO_EXCEPTIONS_RTTI "Compile stem_image without C++ exceptions and RTTI" OFF)
option(STEM_IMAGE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in stem_image" ${PROJECT_IS_TOP_LEVEL})
option(STEM_IMAGE_BUILD_TESTS "Build stem_image unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel" CACHE PATH "Local keel checkout")
    endif()
    if(STEM_IMAGE_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        b2a0535ab512ae6d363905aad000e6f4dc52f352
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_HIGHWAY)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft/build/_deps/highway-src/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/compress/build/_deps/highway-src/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/compress/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg/build/_deps/highway-src/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
    endif()
endif()

if(NOT TARGET keel::fft)
    find_package(keel_fft QUIET CONFIG)
endif()
if(NOT TARGET keel::fft)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../fft" CACHE PATH "Local keel_fft checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft" CACHE PATH "Local keel_fft checkout")
    endif()
    set(KEEL_FFT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(STEM_IMAGE_NO_EXCEPTIONS_RTTI)
        set(KEEL_FFT_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel_fft
        GIT_REPOSITORY https://github.com/keelcpp/fft.git
        GIT_TAG        e35e34a6ea2f180c872f61ea5ae856d0efdbe84a
    )
    FetchContent_MakeAvailable(keel_fft)
endif()

if(STEM_IMAGE_WITH_HIGHWAY)
    if(NOT TARGET hwy)
        find_package(hwy QUIET CONFIG)
        if(TARGET hwy::hwy AND NOT TARGET hwy)
            add_library(hwy ALIAS hwy::hwy)
        endif()
    endif()
    if(NOT TARGET hwy)
        include(FetchContent)
        set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
        set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
        set(_stem_image_saved_warn_deprecated "${CMAKE_WARN_DEPRECATED}")
        set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            highway
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG        1.2.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(highway)
        if(DEFINED _stem_image_saved_warn_deprecated AND NOT "${_stem_image_saved_warn_deprecated}" STREQUAL "")
            set(CMAKE_WARN_DEPRECATED "${_stem_image_saved_warn_deprecated}" CACHE BOOL "" FORCE)
        endif()
    endif()
endif()

set(STEM_IMAGE_SOURCES
    src/color.cpp
    src/quality.cpp
    src/threshold.cpp
    src/demosaic.cpp
    src/texture.cpp
    src/chromadapt.cpp
    src/filter_design.cpp
    src/fibermetric.cpp
    src/locallapfilt.cpp
    src/illum.cpp
    src/geom.cpp
    src/fir2d.cpp
    src/dehaze.cpp
    src/contrast.cpp
    src/morph.cpp
    src/filter.cpp
    src/transform.cpp
    src/region.cpp
    src/features.cpp
    src/segment.cpp
    src/image_batch.cpp
    src/image_batch2.cpp
    src/image_batch3.cpp
    src/image_batch4.cpp
    src/image_batch5.cpp
)
if(STEM_IMAGE_WITH_HIGHWAY)
    list(APPEND STEM_IMAGE_SOURCES src/image_highway.cpp)
else()
    list(APPEND STEM_IMAGE_SOURCES src/image_portable.cpp)
endif()

add_library(stem_image STATIC ${STEM_IMAGE_SOURCES})
add_library(stem::image ALIAS stem_image)

target_link_libraries(stem_image
    PUBLIC keel::keel
    PRIVATE keel::fft
)
if(STEM_IMAGE_WITH_HIGHWAY)
    target_link_libraries(stem_image PRIVATE hwy)
    target_compile_definitions(stem_image PRIVATE STEM_IMAGE_WITH_HIGHWAY=1)
    get_target_property(_stem_image_hwy_inc hwy INTERFACE_INCLUDE_DIRECTORIES)
    if(_stem_image_hwy_inc)
        target_include_directories(stem_image SYSTEM PRIVATE ${_stem_image_hwy_inc})
    endif()
endif()

target_compile_features(stem_image PUBLIC cxx_std_20)
set_target_properties(stem_image PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(stem_image
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MSVC)
    target_compile_options(stem_image PRIVATE /bigobj)
    if(STEM_IMAGE_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(stem_image PUBLIC /EHs-c- /GR-)
        target_compile_definitions(stem_image PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(STEM_IMAGE_NO_EXCEPTIONS_RTTI)
        target_compile_options(stem_image PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(STEM_IMAGE_BUILD_TESTS)
    enable_testing()
endif()

keel_enforce_guidelines(stem_image
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ALLOWED_ANGLE_PREFIXES "keel/" "stem/" "hwy/"
    STANDALONE_HEADERS ${STEM_IMAGE_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${STEM_IMAGE_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS stem_image EXPORT stem_imageTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/stem DESTINATION include)
install(EXPORT stem_imageTargets
    FILE stem_imageTargets.cmake
    NAMESPACE stem::
    DESTINATION lib/cmake/stem_image
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stem_imageConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_imageConfig.cmake"
    INSTALL_DESTINATION lib/cmake/stem_image
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/stem_imageConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/stem_imageConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_imageConfigVersion.cmake"
    DESTINATION lib/cmake/stem_image
)

if(STEM_IMAGE_BUILD_TESTS)
    add_executable(test_image tests/test_image.cpp)
    target_link_libraries(test_image PRIVATE stem::image)
    keel_enforce_guidelines(test_image
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        ALLOWED_ANGLE_PREFIXES "keel/" "stem/" "hwy/"
        WARNINGS ON
        WARNINGS_AS_ERRORS ${STEM_IMAGE_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_image COMMAND test_image)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
