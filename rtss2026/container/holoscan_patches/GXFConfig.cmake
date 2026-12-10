# Compatibility package for the GXF runtime shipped in the Holoscan base
# image.  The portable SDK source contains the build files but not this
# package metadata, while the Holoviz rebuild only needs the installed GXF
# component targets.

set(GXF_FOUND TRUE)
set(GXF_VERSION "5.1.0")
set(GXF_INCLUDE_DIRS
    "/opt/nvidia/holoscan/include;/opt/nvidia/holoscan/include/gxf")
set(GXF_LIBRARY_DIRS "/opt/nvidia/holoscan/lib")

set(_rtss_gxf_components
    app core cuda logger multimedia rmm sample serialization std ucx http)

foreach(_rtss_gxf_component IN LISTS _rtss_gxf_components)
  set(GXF_${_rtss_gxf_component}_FOUND TRUE)
  set(_rtss_gxf_library
      "/opt/nvidia/holoscan/lib/libgxf_${_rtss_gxf_component}.so")
  if(EXISTS "${_rtss_gxf_library}" AND
     NOT TARGET GXF::${_rtss_gxf_component})
    add_library(GXF::${_rtss_gxf_component} SHARED IMPORTED)
    set_target_properties(GXF::${_rtss_gxf_component} PROPERTIES
      IMPORTED_LOCATION "${_rtss_gxf_library}"
      INTERFACE_INCLUDE_DIRECTORIES
        "/opt/nvidia/holoscan/include;/opt/nvidia/holoscan/include/gxf")
  endif()
endforeach()

if(EXISTS "/opt/nvidia/holoscan/bin/gxe" AND NOT TARGET GXF::gxe)
  add_executable(GXF::gxe IMPORTED)
  set_target_properties(GXF::gxe PROPERTIES
    IMPORTED_LOCATION "/opt/nvidia/holoscan/bin/gxe")
endif()
set(GXF_gxe_FOUND TRUE)

unset(_rtss_gxf_library)
unset(_rtss_gxf_component)
unset(_rtss_gxf_components)
