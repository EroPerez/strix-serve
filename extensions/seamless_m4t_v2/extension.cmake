gufo_extension_target(
  NAME gufo_seamless_m4t_v2
  SOURCES src/seamless_m4t_v2.cpp src/speech_encoder.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core)

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
        DESTINATION share/licenses/gufo/extensions/seamless_m4t_v2)
