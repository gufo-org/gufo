# hrx-system includes this file at each project() call (-DCMAKE_PROJECT_INCLUDE,
# Windows only), on every configure, so an existing build directory picks it up.
#
# MSVC 14.52's vectorized std::find static_asserts on the C++ importer's element
# types under clang-cl ("unexpected size"); use the scalar algorithms.
if(MSVC)
  add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:_USE_STD_VECTOR_ALGORITHMS=0>)
endif()
