# Con HIP (el SDK de Gufo lo habilita en el entorno con GPU AMD) se compila
# src/gpu.hip; sin HIP queda src/gpu_stub.cpp y todo corre en la CPU.
set(_seamless_sources
    src/seamless_m4t_v2.cpp src/seamless_model.cpp src/speech_encoder.cpp
    src/text_model.cpp src/transformer.cpp src/kernels.cpp src/tokenizer.cpp
    src/gguf_lite.cpp src/t2u.cpp src/vocoder.cpp)
if(NOT ENGINE_ENABLE_HIP)
  list(APPEND _seamless_sources src/gpu_stub.cpp)
endif()

gufo_extension_target(
  NAME gufo_seamless_m4t_v2
  SOURCES ${_seamless_sources}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core)

if(ENGINE_ENABLE_HIP AND TARGET gufo_seamless_m4t_v2)
  get_filename_component(_seamless_gpu "${GUFO_EXTENSION_BUILD_ROOT}/src/gpu.hip" ABSOLUTE)
  target_sources(gufo_seamless_m4t_v2 PRIVATE "${_seamless_gpu}")
  set_source_files_properties("${_seamless_gpu}" PROPERTIES LANGUAGE HIP)
  target_link_libraries(gufo_seamless_m4t_v2 PRIVATE gufo_ext_hip)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
        DESTINATION share/licenses/gufo/extensions/seamless_m4t_v2)
