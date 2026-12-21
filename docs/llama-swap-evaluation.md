# Evaluación de llama-swap para strix-serve

**Fecha:** 21 de diciembre de 2026  
**Estado:** Evaluación completada — no se implementará por conflictos estructurales

## Resumen

Se evaluó la viabilidad de integrar `llama-swap` como gestor dinámico de modelos en `strix-serve` para permitir alternar entre Gufo (coding, caché larga, multimodal) y Halogen (máxima velocidad texto/código) en AMD Strix Halo con 128 GB de memoria unificada.

## Conflictos críticos identificados

### 1. Gestión de procesos GPU (`ensure_gpu_free()`)
- `strix-serve.c` mata procesos con `/dev/kfd` abierto antes de iniciar motores
- `llama-swap` lanzaría contenedores que serían detectados y detenidos inmediatamente
- **Impacto:** Incompatibilidad total sin rediseño completo

### 2. Puertos estáticos vs dinámicos
- `strix-serve` usa puertos fijos: 8080 (principal) + 8081+ (extras)
- `llama-swap` asigna puertos dinámicos desde 5800
- **Impacto:** LiteLLM requeriría reescritura completa de configuración

### 3. Regeneración de configuración LiteLLM
- `litellm_config()` sobrescribe configuración cada `write_units()`
- `llama-swap` requiere apuntar a sus propios endpoints dinámicos
- **Impacto:** Configuración se perdería en cada regeneración de unidades

### 4. Gestión de memoria unificada
- `strix-serve` limita caché a 4 GiB por instancia cuando hay extras
- `llama-swap` no tiene presupuesto de memoria unificada nativo
- **Impacto:** Pérdida de control fino sobre recursos en Strix Halo

### 5. Health checks incompatibles
- `strix-serve` espera `/ready` (Gufo) o `/health` (Halogen)
- `llama-swap` expone `/health` propio con semántica diferente
- **Impacto:** Detección de estado rota sin adaptadores personalizados

### 6. Conflicto de autostart
- Unidades generadas por `strix-serve` tendrían `[Install]` con `WantedBy=default.target`
- `llama-swap` gestiona ciclos de vida propios bajo demanda
- **Impacto:** Doble gestión causes races y estados inconsistentes

## Decisión

**Mantener arquitectura actual de instancias estáticas.**

### Razones
1. **Complejidad excesiva:** Integrar `llama-swap` requeriría reescribir ~60% de `strix-serve.c`
2. **Pérdida de control:** Se perdería gestión fina de memoria unificada crítica en Strix Halo
3. **Beneficio marginal:** El cambio entre Gufo y Halogen ya funciona con `strix-serve switch`
4. **Riesgo de regresiones:** Rediseño completo introduciría bugs en funcionalidad estable

## Alternativa actual

El flujo de trabajo existente soporta el uso de perfiles con el comando `switch`:

```bash
# Ver perfiles disponibles
strix-serve profiles list

# Cambiar entre perfiles (detiene y arranca automáticamente)
strix-serve switch coding-largo    # Gufo con caché 512K
strix-serve switch halo-codigo     # Halogen con 128K ctx

# Ver estado
strix-serve status
```

**Limitaciones conocidas:**
- No hay carga automática bajo demanda (requiere intervención manual)
- Cada motor compite por memoria si están activos simultáneamente
- Sin hot-swapping de modelos dentro del mismo motor

## Referencias

- Perfiles configurados: `~/.strix-serve/state/profiles`
- Configuración Halogen: `~/.strix-serve/engines/halogen/config`
- Release actual: v1.3.2

