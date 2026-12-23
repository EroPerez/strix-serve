gufo_extension_target(
  NAME gufo_seamless_expressive
  SOURCES src/seamless_expressive.cpp src/seamless_model.cpp src/speech_encoder.cpp
          src/text_model.cpp src/transformer.cpp src/kernels.cpp
          src/tokenizer.cpp src/gguf_lite.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core)

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
        DESTINATION share/licenses/gufo/extensions/seamless_expressive)
