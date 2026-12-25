# Autocompletado de zsh para gufo-stack
[ -n "${ZSH_VERSION:-}" ] || return 0
_gufo_stack() {
  # estado y modelos: instalacion nueva (~/.strix-serve) o repo antiguo
  local root="${STRIX_SERVE_HOME:-$HOME/.strix-serve}" dir models
  dir="$root/state"; [[ -d $dir ]] || dir="$HOME/gufo/stack"
  models="${GUFO_MODELS:-}"
  if [[ -z $models ]]; then
    models="$root/engines/gufo/models"
    [[ -d $models ]] || models="$HOME/gufo/models"
  fi
  local -a cmds installed extra
  installed=( $models/*(N/:t) )
  installed=( ${installed:#(blobs|downloads|embeddinggemma*|qwen3-asr|qwen3-tts|qwen3-reranker*|qwen-image*|minimax-h3)} )
  [[ -f $dir/extra ]] && extra=( ${(f)"$(awk 'NF{print $1}' $dir/extra)"} )

  if (( CURRENT == 2 )); then
    cmds=(
      'up:elegir y levantar modelos'
      'down:detener todo'
      'status:ver contenedores y modelos'
      'ps:modelos levantados y puertos'
      'metrics:tok/s, KV y drafter por instancia'
      'logs:ver registros'
      'models:listar modelos'
      'install:descargar un modelo'
      'use:cambiar el modelo principal'
      'add:levantar otro modelo a la vez'
      'remove:detener una instancia adicional'
      'rm:borrar un modelo del disco'
      'gufo:cualquier comando de gufo con GPU'
      'share:publicar por Cloudflare'
      'unshare:cortar el acceso publico'
      'keys:ver usuario y claves de LiteLLM'
      'chat:encender o apagar el chat (Open WebUI)'
      'lan:compartir en la red local (o solo localhost)'
      'autostart:arrancar al iniciar sesion'
      'help:ayuda'
    )
    _describe 'comando' cmds
    return
  fi

  case $words[2] in
    up)      compadd -- ${installed:|words}
             (( CURRENT == 3 )) && compadd -- all ;;
    use|add) (( CURRENT == 3 )) && compadd -- $installed ;;
    rm)      (( CURRENT == 3 )) && compadd -- $installed ;;
    remove)  (( CURRENT == 3 )) && compadd -- $extra ;;
    install) (( CURRENT == 3 )) && compadd -- qwen27-q4 qwen27-q8 qwen4-35b-a3b-q4 qwen4-35b-a3b-q8 \
               inkling-2-mini flash-next-q4 deepseek41 ;;
    share)   (( CURRENT == 3 )) && compadd -- api ;;
    autostart) (( CURRENT == 3 )) && compadd -- on off ;;
    chat)    (( CURRENT == 3 )) && compadd -- on off ;;
    lan)     (( CURRENT == 3 )) && compadd -- on off ;;
    logs)    (( CURRENT == 3 )) && compadd -- gufo litellm webui db tunnel gufo-${^extra//[^A-Za-z0-9]/-} ;;
    models)  compadd -- --registry ;;
    gufo)    compadd -- serve prompt chat bench eval video transcribe speak \
                decide diagnose extension model help ;;
  esac
}
# Autocompletado de zsh para strix-serve (gufo-stack y halogen)
_strix_serve() {
  # estado y modelos: instalacion nueva (~/.strix-serve) o repo antiguo
  local root="${STRIX_SERVE_HOME:-$HOME/.strix-serve}" dir models
  dir="$root/state"; [[ -d $dir ]] || dir="$HOME/gufo/stack"
  models="${GUFO_MODELS:-}"
  if [[ -z $models ]]; then
    models="$root/engines/gufo/models"
    [[ -d $models ]] || models="$HOME/gufo/models"
  fi
  local -a cmds installed extra unidades perfiles
  local -a modalidades=( asr tts embedding rerank image video decision
                         audio-generation frame-postprocess object-generation )
  installed=( $models/*(N/:t) )
  installed=( ${installed:#(blobs|downloads|embeddinggemma*|qwen3-asr|qwen3-tts|qwen3-reranker*|qwen-image*|minimax-h3)} )
  [[ -f $dir/extra ]] && extra=( ${(f)"$(awk 'NF{print $1}' $dir/extra)"} )
  # unidades: <id> para los LLM, <id>-asr o <id>-tts para la voz
  [[ -f $dir/extra ]] && unidades=( ${(f)"$(awk 'NF{print $1 (NF>2 && $3!="llm" ? "-" $3 : "")}' $dir/extra)"} )
  [[ -f $dir/profiles ]] && perfiles=( ${(f)"$(awk 'NF{print $1}' $dir/profiles)"} )

  if (( CURRENT == 2 )); then
    cmds=(
      'up:elegir y levantar modelos (o --halogen)'
      'down:detener todo'
      'status:motor, contenedores, modelos y URL del tunel'
      'ps:modelos levantados y puertos'
      'metrics:tok/s, KV y drafter por instancia'
      'doctor:comprobaciones de la maquina'
      'logs:ver registros'
      'models:listar modelos'
      'install:descargar un modelo'
      'use:cambiar el modelo principal'
      'add:levantar otro modelo a la vez'
      'remove:detener una instancia adicional'
      'rm:borrar un modelo del disco'
      'component:encender o apagar piezas del stack'
      'profile:perfiles de arranque'
      'profiles:perfiles de arranque'
      'update:actualizar Gufo y recompilar sus extensiones'
      'gufo:cualquier comando de gufo con GPU'
      'share:publicar por Cloudflare'
      'unshare:cortar el acceso publico'
      'keys:ver usuario y claves de LiteLLM'
      'chat:encender o apagar el chat (Open WebUI)'
      'lan:compartir en la red local (o solo localhost)'
      'runtime:motor de contenedores (podman o docker)'
      'autostart:arrancar al iniciar sesion'
      'version:mostrar la version del binario'
      'help:ayuda'
    )
    _describe 'comando' cmds
    return
  fi

  case $words[2] in
    up)      compadd -- ${installed:|words}
             (( CURRENT == 3 )) && compadd -- all gufo halogen --halogen --gufo --npu --port \
               --profile --halo-model --ctx -c --chat --no-chat --dry-run --force \
               --${^modalidades} ;;
    use)     (( CURRENT == 3 )) && compadd -- $installed ;;
    add)     (( CURRENT == 3 )) && compadd -- $modalidades $installed
             (( CURRENT == 4 )) && (( $modalidades[(Ie)$words[3]] )) && compadd -- $models/*(N/:t) ;;
    rm)      (( CURRENT == 3 )) && compadd -- $installed ;;
    remove)  (( CURRENT == 3 )) && compadd -- $modalidades $extra
             (( CURRENT == 4 )) && (( $modalidades[(Ie)$words[3]] )) && compadd -- $extra ;;
    install) (( CURRENT == 3 )) && compadd -- hf qwen27-q4 qwen27-q8 qwen4-35b-a3b-q4 qwen4-35b-a3b-q8 \
               inkling-2-mini flash-next-q4 deepseek41 ;;
    profile|profiles) (( CURRENT == 3 )) && compadd -- list add rm $perfiles ;;
    component) (( CURRENT == 3 )) && compadd -- litellm webui db tunnel ;;
    share)   (( CURRENT == 3 )) && compadd -- api ;;
    autostart) (( CURRENT == 3 )) && compadd -- on off ;;
    chat)    (( CURRENT == 3 )) && compadd -- on off ;;
    lan)     (( CURRENT == 3 )) && compadd -- on off ;;
    logs)    (( CURRENT == 3 )) && compadd -- gufo halogen litellm webui db tunnel gufo-${^unidades//[^A-Za-z0-9]/-} ;;
    models)  compadd -- --registry ;;
    runtime) (( CURRENT == 3 )) && compadd -- podman docker ;;
    update)  (( CURRENT == 3 )) && compadd -- --no-restart ;;
    gufo)    compadd -- serve prompt chat bench eval video transcribe speak \
                decide diagnose extension model help ;;
  esac
}
(( $+functions[compdef] )) || { autoload -Uz compinit && compinit }
compdef _gufo_stack gufo-stack
compdef _strix_serve strix-serve
