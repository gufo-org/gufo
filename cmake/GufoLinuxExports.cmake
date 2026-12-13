# cmake -DNM=<nm> -DOUTPUT=<file.list> -DARCHIVES=<a.a|b.a> -P <this>
# Writes the gufo executable's --dynamic-list: Gufo's own C++ symbols (with
# the typeinfo, vtables and guards that keep classes and inline statics
# unified) that the archives define. GufoExtensionHost.cmake passes every Gufo
# library gufo links except built-in extensions' own, so a module replacing one
# runs its own copy instead of binding to the executable's (#1997).
string(REPLACE "|" ";" archives "${ARCHIVES}")
# The mangled prefixes of the gufo namespace: functions (with cv/ref
# qualifiers), typeinfo, names, vtables, VTTs, construction vtables, guards,
# local statics, thunks and thread-local wrappers.
set(pattern "^(_ZNK?[RO]?4gufo|_ZT[ISVTCHW]N4gufo|_ZGV(N|ZNK?)4gufo|_ZZNK?4gufo|_ZT[hv][^ ]*N4gufo)")
set(names)
foreach(archive IN LISTS archives)
  execute_process(COMMAND "${NM}" --defined-only --extern-only --format=posix
      --no-sort "${archive}"
    OUTPUT_VARIABLE symbols RESULT_VARIABLE result ERROR_VARIABLE error)
  if(result)
    message(FATAL_ERROR "nm ${archive} failed: ${error}")
  endif()
  string(REPLACE ";" "\;" symbols "${symbols}")
  string(REGEX MATCHALL "[^\n]*4gufo[^\n]*" lines "${symbols}")
  foreach(line IN LISTS lines)
    if(line MATCHES "^([^ ]+) [A-Za-z] ")
      set(name "${CMAKE_MATCH_1}")
      if(name MATCHES "${pattern}")
        list(APPEND names "${name}")
      endif()
    endif()
  endforeach()
endforeach()
list(REMOVE_DUPLICATES names)
list(SORT names)
list(LENGTH names count)
if(count EQUAL 0)
  message(FATAL_ERROR "no Gufo symbols found in the host archives")
endif()
list(JOIN names ";\n  " text)
set(text "{\n  ${text};\n};\n")
file(WRITE "${OUTPUT}" "${text}")
message(STATUS "Exported ${count} Gufo symbols")
