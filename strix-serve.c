/*
 * strix-serve: stack local de IA en un solo archivo, con dos motores.
 *
 * Gufo (motor GPU) o Halogen (motor GPU/NPU de Strix Halo) -> LiteLLM
 * (API y claves) -> Open WebUI (chat). Red local y Cloudflare para compartir.
 * Los componentes del stack (litellm, webui, db, tunnel) son opcionales:
 *   strix-serve component <litellm|webui|db|tunnel> <on|off>
 *
 * Continuacion en C de gufo-stack, pensado para sustituirlo: mismos
 * comandos basicos, mismas unidades Quadlet de Podman (rootless) y mismo
 * estado en ficheros planos. Compilado con Cosmopolitan Libc
 * (https://github.com/jart/cosmopolitan) para que sea un unico binario
 * "build-once, run-anywhere": funciona en Linux, Windows y macOS sin
 * dependencias. Solo necesita podman, systemctl y curl en la maquina.
 *
 * Compilar:  make release   (o: cosmocc -O2 -o strix-serve.exe strix-serve.c)
 * Correr:    ./strix-serve.exe help
 */

#ifndef STRIX_SERVE_VERSION
#define STRIX_SERVE_VERSION "desconocida"
#endif

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static const char *HERE, *ENV_FILE, *STATE, *MODELS, *UNITS, *EXTRA, *CTXFILE,
                 *CHATFILE, *LANFILE, *ENGINEFILE, *HALOMODEL, *COMPS,
                 *NPUFILE, *PROFILEFILE, *SERVEDFILE, *PORTFILE;
/* raiz de instalacion (~/.strix-serve) y carpetas por motor */
static const char *ROOT, *GUFO_DIR, *HALO_DIR;
static const char *GUFO_IMG = "ghcr.io/gufo-org/toolboxes/gufo-runtime:latest";
/* --dry-run: destino alternativo de las unidades; NULL = escribir en UNITS */
static const char *DRY = NULL;
static const char *HALOGEN_IMG = "ghcr.io/peonist-ai/halogen-flash-server:0.23.9";
static const char *LITELLM_IMG = "ghcr.io/berriai/litellm:main-stable";
static const char *WEBUI_IMG = "ghcr.io/open-webui/open-webui:main";
static const char *DB_IMG = "docker.io/library/postgres:17-alpine";
static const char *CF_IMG = "docker.io/cloudflare/cloudflared:latest";
/* modelo por defecto de halogen (repo de Hugging Face, se descarga al inicio) */
static const char *HALO_DEFAULT = "peonist-ai/halogen-qwen3.8-flash-next";

/* ------------------------------------------------------------------ utilidades */

static void die(const char *fmt, ...) {
  va_list ap;
  fprintf(stderr, "Error: ");
  va_start(ap, fmt);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
  fputc('\n', stderr);
  exit(1);
}

static void die_usage(const char *cmd, const char *uso) {
  fprintf(stderr, "Error: falta el argumento\nuso: strix-serve %s %s\n", cmd, uso);
  exit(1);
}

/* subcadena sin distinguir mayusculas (como strcasestr, portable) */
static int hassubstr_ci(const char *hay, const char *needle) {
  size_t ln = strlen(needle);
  if (!ln) return 1;
  for (; *hay; hay++)
    if (strncasecmp(hay, needle, ln) == 0) return 1;
  return 0;
}

/* como bash: corta cada linea a 300 columnas (journalctl | cut -c1-300) */
static void cut300(const char *s) {
  const char *nl;
  size_t n;
  while (*s) {
    nl = strchr(s, '\n');
    n = nl ? (size_t)(nl - s) : strlen(s);
    if (n > 300) n = 300;
    fwrite(s, 1, n, stderr);
    if (!nl) break;
    fputc('\n', stderr);
    s = nl + 1;
  }
}

static char *xstrdup(const char *s) {
  char *r = strdup(s);
  if (!r) die("memoria agotada");
  return r;
}

static char *xasprintf(const char *fmt, ...) {
  char *r = NULL;
  va_list ap;
  va_start(ap, fmt);
  if (vasprintf(&r, fmt, ap) < 0) die("memoria agotada");
  va_end(ap);
  return r;
}

/* buffer de texto en crecimiento */
typedef struct { char *s; size_t n, cap; } Buf;

static void buf_add(Buf *b, const char *fmt, ...) {
  va_list ap;
  for (;;) {
    size_t need = b->n + 64;
    char *tmp;
    va_start(ap, fmt);
    need += vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need <= b->cap) break;
    b->cap = need * 2;
    tmp = realloc(b->s, b->cap);
    if (!tmp) die("memoria agotada");
    b->s = tmp;
  }
  va_start(ap, fmt);
  b->n += (size_t)vsnprintf(b->s + b->n, b->cap - b->n, fmt, ap);
  va_end(ap);
}

static void buf_init(Buf *b) { b->s = NULL; b->n = 0; b->cap = 0; }

/* ejecuta un comando; devuelve su codigo de salida (-1 si no pudo) */
static int run(const char *fmt, ...) {
  char cmd[8192];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(cmd, sizeof cmd, fmt, ap);
  va_end(ap);
  int rc = system(cmd);
  if (rc == -1) return -1;
  return WIFEXITED(rc) ? WEXITSTATUS(rc) : 128 + WTERMSIG(rc);
}

/* lee un archivo completo; NULL si no existe */
static char *read_file(const char *path) {
  FILE *f = fopen(path, "rb");
  char *out;
  size_t cap = 4096, n = 0;
  if (!f) return NULL;
  out = malloc(cap);
  if (!out) { fclose(f); die("memoria agotada"); }
  for (;;) {
    size_t got;
    if (n + 4096 > cap) {
      char *tmp = realloc(out, cap *= 2);
      if (!tmp) die("memoria agotada");
      out = tmp;
    }
    got = fread(out + n, 1, cap - n - 1, f);
    n += got;
    if (got == 0) break;
  }
  out[n] = 0;
  fclose(f);
  return out;
}

static void write_file(const char *path, const char *text) {
  FILE *f = fopen(path, "wb");
  if (!f) die("no puedo escribir %s: %s", path, strerror(errno));
  fputs(text, f);
  fclose(f);
}

/* archivos con secretos: privados de lectura (como umask 077) */
static void write_file_priv(const char *path, const char *text) {
  FILE *f = fopen(path, "wb");
  if (!f) die("no puedo escribir %s: %s", path, strerror(errno));
  fputs(text, f);
  fclose(f);
  chmod(path, 0600);
}

static void mkdir_p(const char *path) {
  char *tmp = xstrdup(path), *p;
  struct stat st;
  for (p = tmp + 1; *p; p++) {
    if (*p == '/') {
      *p = 0;
      if (mkdir(tmp, 0755) && errno != EEXIST) die("no puedo crear %s", tmp);
      *p = '/';
    }
  }
  if (mkdir(tmp, 0755) && errno != EEXIST) die("no puedo crear %s", tmp);
  free(tmp);
  (void)st;
}

static int file_exists(const char *path) {
  struct stat st;
  return stat(path, &st) == 0;
}

static int is_dir(const char *path) {
  struct stat st;
  return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static int has_prefix(const char *s, const char *prefix) {
  size_t n = strlen(prefix);
  return strncmp(s, prefix, n) == 0;
}

/* como el grep del script: busca "needle" dentro de "haystack" */
static int contains(const char *haystack, const char *needle) {
  return strstr(haystack, needle) != NULL;
}

static void sleep_s(int segundos) {
  struct timespec ts;
  ts.tv_sec = segundos;
  ts.tv_nsec = 0;
  nanosleep(&ts, NULL);
}

/* ------------------------------------------------------------------ estado */

static char *model(void) { /* modelo activo; por defecto qwen27-q4 */
  char *s = read_file(STATE);
  char *nl;
  if (!s) return xstrdup("qwen27-q4");
  nl = strchr(s, '\n');
  if (nl) *nl = 0;
  return s;
}

/* el chat (Open WebUI) es opcional: se pregunta en `up` y se recuerda en el
 * archivo `chat`. Si no existe, se asume que si (comportamiento anterior). */
static int chat_on(void) {
  char *s = read_file(CHATFILE);
  int on = 1;
  if (s) {
    while (*s == ' ' || *s == '\t') s++;
    on = strncasecmp(s, "off", 3) != 0; /* "off" apaga; el resto enciende */
    free(s);
  }
  return on;
}

static void set_chat(int on) {
  char *p = xasprintf("%s\n", on ? "on" : "off");
  write_file(CHATFILE, p);
  free(p);
}

/* el acceso por la red local es opcional: se guarda en el archivo `lan`.
 * Si no existe, se asume que si (se comparte con los equipos de la red). */
static int lan_on(void) {
  char *s = read_file(LANFILE);
  int on = 1;
  if (s) {
    while (*s == ' ' || *s == '\t') s++;
    on = strncasecmp(s, "off", 3) != 0; /* "off" apaga; el resto enciende */
    free(s);
  }
  return on;
}

static void set_lan(int on) {
  char *p = xasprintf("%s\n", on ? "on" : "off");
  write_file(LANFILE, p);
  free(p);
}

/* a que direccion se publican los puertos: toda la red local o solo localhost */
static const char *bind_host(void) {
  return lan_on() ? "0.0.0.0" : "127.0.0.1";
}

/* en que puerto publica el motor principal (por defecto 8080); se guarda en
 * el archivo `port` y lo usan up/down/status/metrics y las units */
static int bind_port(void) {
  char *s = read_file(PORTFILE), *nl;
  int port = 8080;
  if (s) {
    nl = strchr(s, '\n');
    if (nl) *nl = 0;
    if (*s) port = atoi(s);
    free(s);
  }
  return port > 0 ? port : 8080;
}

static void set_port(int port) {
  char *p = xasprintf("%d\n", port);
  write_file(PORTFILE, p);
  free(p);
}

/* IPv4 principal del host, la que ven los equipos de la red local; NULL si no
 * se puede averiguar. Un socket UDP no envia nada: solo hace que el sistema
 * elija la interfaz de salida y leer su direccion con getsockname(). */
static char *lan_ip(void) {
  int fd = socket(AF_INET, SOCK_DGRAM, 0);
  struct sockaddr_in sa;
  socklen_t len = sizeof sa;
  char *out = NULL;
  if (fd < 0) return NULL;
  memset(&sa, 0, sizeof sa);
  sa.sin_family = AF_INET;
  sa.sin_port = htons(80);
  sa.sin_addr.s_addr = htonl(0x08080808); /* 8.8.8.8; cualquier destino sirve */
  if (connect(fd, (struct sockaddr *)&sa, sizeof sa) == 0 &&
      getsockname(fd, (struct sockaddr *)&sa, &len) == 0) {
    const unsigned char *b = (const unsigned char *)&sa.sin_addr;
    if (b[0] != 0 && b[0] != 127)
      out = xasprintf("%u.%u.%u.%u", b[0], b[1], b[2], b[3]);
  }
  close(fd);
  return out;
}

/* celda "red local" de la tabla de ps; siempre devuelve memoria propia */
static char *lan_cell(char *lip, int port) {
  if (lip) return xasprintf("http://%s:%d/v1", lip, port);
  return xstrdup(lan_on() ? "-" : "apagada");
}

/* lineas con contenido del archivo `path` (como awk 'NF'); cada elem es
 * strdup de la linea entera. *count = numero. NULL si el archivo no existe. */
static char **read_lines(const char *path, int *count) {
  char *content = read_file(path), *p, *line, **out = NULL;
  int n = 0, cap = 0;
  *count = 0;
  if (!content) return NULL;
  p = content;
  while (*p) {
    char *nl = strchr(p, '\n');
    size_t len = nl ? (size_t)(nl - p) : strlen(p);
    int has = 0;
    size_t i;
    for (i = 0; i < len; i++)
      if (!isspace((unsigned char)p[i])) { has = 1; break; }
    if (has) {
      line = xstrdup(p);
      line[len] = 0;
      if (n == cap) {
        cap = cap ? cap * 2 : 8;
        out = realloc(out, (size_t)cap * sizeof *out);
        if (!out) die("memoria agotada");
      }
      out[n++] = line;
    }
    if (!nl) break;
    p = nl + 1;
  }
  free(content);
  *count = n;
  return out;
}

static void free_lines(char **lines, int count) {
  int i;
  for (i = 0; i < count; i++) free(lines[i]);
  free(lines);
}

/* ------------------------------------------------------ motor y componentes */

/* Motor activo: "gufo" (por defecto) o "halogen"; se guarda en `engine`. */
static char *engine(void) {
  char *s = read_file(ENGINEFILE), *nl;
  if (!s) return xstrdup("gufo");
  nl = strchr(s, '\n');
  if (nl) *nl = 0;
  if (!strcmp(s, "halogen") || !strcmp(s, "gufo")) return s;
  free(s);
  return xstrdup("gufo");
}

static int engine_is_halogen(void) {
  char *e = engine();
  int h = !strcmp(e, "halogen");
  free(e);
  return h;
}

static void set_engine(const char *name) {
  char *p = xasprintf("%s\n", name);
  write_file(ENGINEFILE, p);
  free(p);
}

/* NPU XDNA: solo la usa halogen; se guarda en `npu` (1/0) */
static int npu_on(void) {
  char *s = read_file(NPUFILE), *nl;
  int on = 0;
  if (s) {
    nl = strchr(s, '\n');
    if (nl) *nl = 0;
    on = s[0] == '1';
    free(s);
  }
  return on;
}

static void set_npu(int on) {
  char *p = xasprintf("%d\n", on ? 1 : 0);
  write_file(NPUFILE, p);
  free(p);
}

/* modelo de halogen: repo de Hugging Face (se descarga al arrancar) o un
 * fichero .hgn ya presente en el directorio de modelos de halogen */
static char *halo_model(void) {
  char *s = read_file(HALOMODEL), *nl;
  if (!s) return xstrdup(HALO_DEFAULT);
  nl = strchr(s, '\n');
  if (nl) *nl = 0;
  if (!*s) {
    free(s);
    return xstrdup(HALO_DEFAULT);
  }
  return s;
}

static void set_halo_model(const char *m) {
  char *p = xasprintf("%s\n", m);
  write_file(HALOMODEL, p);
  free(p);
}

/* directorio de modelos de halogen: se monta en /models y no puede ser de
 * solo lectura porque el primer arranque descarga los pesos ahi */
static char *halo_dir(void) {
  const char *hm = getenv("HALOGEN_MODELS");
  if (hm && *hm) return xstrdup(hm);
  return xasprintf("%s/models", HALO_DIR);
}

/* nombre con que halogen publica el modelo en /v1/models: lo descubre `up`
 * tras arrancar y lo guarda en `served`; hasta entonces, uno razonable */
static char *halo_served(void) {
  char *s = read_file(SERVEDFILE), *nl;
  if (s) {
    nl = strchr(s, '\n');
    if (nl) *nl = 0;
    if (*s) return s;
    free(s);
  }
  {
    char *m = halo_model();
    const char *base = strrchr(m, '/');
    size_t len;
    char *r;
    base = base ? base + 1 : m;
    r = xasprintf("halogen/%s", base);
    len = strlen(r);
    if (len > 4 && !strcmp(r + len - 4, ".hgn")) r[len - 4] = 0;
    free(m);
    return r;
  }
}

/* nombre que LiteLLM publica para el modelo principal */
static char *api_model(void) {
  if (engine_is_halogen()) return halo_served();
  {
    char *m = model();
    char *r = xasprintf("gufo/%s", m);
    free(m);
    return r;
  }
}

/* URL de "listo" del motor principal, la que comprueba `up` y `reload` */
static char *ready_url(void) {
  int port = bind_port();
  if (engine_is_halogen())
    return xasprintf("http://127.0.0.1:%d/health", port);
  return xasprintf("http://127.0.0.1:%d/ready", port);
}

/* componentes opcionales del stack. Si no existe el archivo `components`,
 * estan todos activos (mismo comportamiento que gufo-stack). */
static const char *const COMPONENTS[] = {"litellm", "webui", "db", "tunnel", NULL};

static int comp_on(const char *name) {
  char **lines;
  int n = 0, i, on = 1;
  lines = read_lines(COMPS, &n);
  if (!lines) return 1;               /* sin archivo: todo activo */
  on = 0;
  for (i = 0; i < n && !on; i++)
    if (!strcmp(lines[i], name)) on = 1;
  free_lines(lines, n);
  return on;
}

/* ¿el modelo de halogen es un fichero local (.hgn, .gguf...) o un repo? */
static int looks_like_file(const char *name) {
  static const char *const suf[] = {".hgn", ".gguf", ".safetensors", ".bin",
                                   ".pt", ".pth", NULL};
  size_t l = strlen(name);
  int i;
  for (i = 0; suf[i]; i++) {
    size_t n = strlen(suf[i]);
    if (l > n && !strcasecmp(name + l - n, suf[i])) return 1;
  }
  return 0;
}

static void set_comp(const char *name, int on) {
  Buf b;
  int i;
  buf_init(&b);
  for (i = 0; COMPONENTS[i]; i++) {
    int cur = comp_on(COMPONENTS[i]);
    if (!strcmp(COMPONENTS[i], name)) cur = on;
    if (cur) buf_add(&b, "%s\n", COMPONENTS[i]);
  }
  {
    char *tmp = xasprintf("%s.tmp", COMPS);
    write_file(tmp, b.s ? b.s : "");
    rename(tmp, COMPS);
    free(tmp);
  }
  free(b.s);
}

static int is_extra(const char *m) {
  char **lines;
  int n = 0, i, found = 0;
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n && !found; i++)
    if (strncmp(lines[i], m, strlen(m)) == 0 &&
        (lines[i][strlen(m)] == 0 || lines[i][strlen(m)] == ' ' ||
         lines[i][strlen(m)] == '\t'))
      found = 1;
  free_lines(lines, n);
  return found;
}

static char *slug(const char *m) { /* id -> nombre de unidad systemd */
  Buf b;
  size_t i;
  buf_init(&b);
  buf_add(&b, "stack-gufo-");
  for (i = 0; m[i]; i++)
    buf_add(&b, "%c", isalnum((unsigned char)m[i]) ? m[i] : '-');
  return b.s ? b.s : xstrdup("stack-gufo-");
}

static void drop_extra(const char *m) {
  char *u = slug(m);
  char *path = xasprintf("%s/%s.container", UNITS, u);
  char **lines;
  int n = 0, i;
  Buf b;
  run("systemctl --user stop %s >/dev/null 2>&1 || true", u);
  unlink(path);
  free(path);
  lines = read_lines(EXTRA, &n);
  if (!lines) { free(u); return; }
  buf_init(&b);
  for (i = 0; i < n; i++) {
    if (strncmp(lines[i], m, strlen(m)) == 0 &&
        (lines[i][strlen(m)] == 0 || lines[i][strlen(m)] == ' ' ||
         lines[i][strlen(m)] == '\t'))
      continue;
    buf_add(&b, "%s\n", lines[i]);
  }
  free_lines(lines, n);
  {
    char *tmp = xasprintf("%s.tmp", EXTRA);
    write_file(tmp, b.s ? b.s : "");
    rename(tmp, EXTRA);
    free(tmp);
  }
  free(u);
}

/* puerto local de una instancia adicional segun su orden (8081, 8082, ...) */
static int port_of(const char *m) {
  char **lines;
  int n = 0, i, port = 0;
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    if (strncmp(lines[i], m, strlen(m)) == 0 &&
        (lines[i][strlen(m)] == 0 || lines[i][strlen(m)] == ' ' ||
         lines[i][strlen(m)] == '\t')) {
      port = bind_port() + i + 1;
      break;
    }
  }
  free_lines(lines, n);
  return port;
}

static char *ctx_of(const char *m) { /* contexto recordado; CONTEXT o 262144 */
  char **lines;
  int n = 0, i;
  char *val = NULL;
  const char *env = getenv("CONTEXT");
  lines = read_lines(CTXFILE, &n);
  for (i = 0; i < n && !val; i++) {
    char *p = lines[i], *sp;
    size_t lm = strlen(m);
    if (strncmp(p, m, lm) == 0 && (p[lm] == 0 || p[lm] == ' ' || p[lm] == '\t')) {
      while (*p == ' ' || *p == '\t') p++;
      sp = p + strlen(m);
      while (*sp == ' ' || *sp == '\t') sp++;
      if (*sp) val = xstrdup(sp);
    }
  }
  free_lines(lines, n);
  if (!val) val = xasprintf("%s", env && *env ? env : "262144");
  return val;
}

static void set_ctx(const char *m, long tokens) {
  char **lines;
  int n = 0, i;
  Buf b;
  lines = read_lines(CTXFILE, &n);
  buf_init(&b);
  for (i = 0; i < n; i++) {
    if (strncmp(lines[i], m, strlen(m)) == 0 &&
        (lines[i][strlen(m)] == 0 || lines[i][strlen(m)] == ' ' ||
         lines[i][strlen(m)] == '\t'))
      continue;
    buf_add(&b, "%s\n", lines[i]);
  }
  free_lines(lines, n);
  buf_add(&b, "%s %ld\n", m, tokens);
  {
    char *tmp = xasprintf("%s.tmp", CTXFILE);
    write_file(tmp, b.s ? b.s : "");
    rename(tmp, CTXFILE);
    free(tmp);
  }
}

static long parse_ctx(const char *s) { /* "131072", "128k", "1m" -> tokens */
  char *end;
  long n;
  if (!*s) die("contexto no valido: '%s' (ejemplos: 32k, 128k, 1m)", s);
  n = strtol(s, &end, 10);
  if (*end == 0) { /* numero plano */ }
  else if ((*end == 'k' || *end == 'K') && end[1] == 0) n *= 1024;
  else if ((*end == 'm' || *end == 'M') && end[1] == 0) n *= 1024 * 1024;
  else if (*end != 0 || end == s)
    die("contexto no valido: '%s' (ejemplos: 32k, 128k, 1m)", s);
  if (n < 1024 || n > 1048576)
    die("contexto fuera de rango (1k a 1m): '%s'", s);
  return n;
}

static void check_ctx(const char *m, long tokens) {
  if (has_prefix(m, "qwen27-") && tokens > 262144)
    die("%s admite como maximo 256k de contexto", m);
}

static char *envval(const char *key) { /* valor de una variable en .env */
  char *content = read_file(ENV_FILE), *p;
  size_t lk = strlen(key);
  char *val = NULL;
  if (!content) return xstrdup("");
  p = content;
  while (*p && !val) {
    char *nl = strchr(p, '\n');
    size_t len = nl ? (size_t)(nl - p) : strlen(p);
    if (len > lk + 1 && strncmp(p, key, lk) == 0 && p[lk] == '=')
      val = xasprintf("%.*s", (int)(len - lk - 1), p + lk + 1);
    if (!nl) break;
    p = nl + 1;
  }
  free(content);
  return val ? val : xstrdup("");
}

/* ------------------------------------------------------------------ gufo y units */

static int gufo_cli(int argc, char **argv) { /* podman run ... gufo <args> */
  Buf b;
  int i, rc;
  buf_init(&b);
  buf_add(&b, "podman run --rm %s--userns=keep-id:uid=1000,gid=1000 "
              "-e GUFO_MODELS_DIR=/models -v '%s:/models:z' '%s' gufo",
          isatty(1) ? "-t " : "", MODELS, GUFO_IMG);
  for (i = 0; i < argc; i++)
    buf_add(&b, " '%s'", argv[i]);
  rc = run("%s", b.s);
  free(b.s);
  return rc;
}

static int is_gufo_model(const char *m) { /* ¿gufo lo registra en installed.json? */
  char *j = read_file(xasprintf("%s/installed.json", MODELS));
  char pat[512], *r;
  int found = 0;
  if (!j) return 0;
  snprintf(pat, sizeof pat, "\"id\":\"%s\"", m);
  r = strstr(j, pat);
  if (r) found = 1;
  free(j);
  return found;
}

static char *state_of(const char *container); /* definicion mas abajo */

/* strix-serve gufo <args...>: cualquier comando de gufo (bench, eval,
 * diagnose, chat, prompt, model clean, extension...) con acceso a la GPU.
 * Los dispositivos son los mismos que usan las units del stack. */
static void cmd_gufo(int argc, char **argv) {
  Buf b;
  int i, rc;
  /* con halogen arriba no hay GPU para un segundo proceso */
  if (engine_is_halogen() && strcmp(state_of("stack-gufo"), "activo") == 0)
    die("halogen esta corriendo y se queda con la GPU; no puede haber un\n"
        "segundo proceso. Paralo con: strix-serve down");
  buf_init(&b);
  buf_add(&b, "podman run --rm -i %s--device /dev/kfd --device /dev/dri "
              "--group-add keep-groups --ulimit memlock=-1:-1 "
              "--userns=keep-id:uid=1000,gid=1000 "
              "-e GUFO_MODELS_DIR=/models -v '%s:/models:z' '%s' gufo",
          isatty(1) ? "-t " : "", MODELS, GUFO_IMG);
  for (i = 0; i < argc; i++)
    buf_add(&b, " '%s'", argv[i]);
  rc = run("%s", b.s);
  free(b.s);
  exit(rc);
}

/* busca un .gguf en el directorio del modelo; mode:
 * 0 = pesos (cualquier .gguf sin dflash ni mmproj), 1 = dflash2, 2 = mmproj.
 * Con archivos divididos (-00001-of-) prefiere la primera parte.
 * Devuelve el basename o NULL. */
static char *find_gguf(const char *dir, int mode) {
  DIR *d = opendir(dir);
  struct dirent *e;
  char *found = NULL, *first_part = NULL;
  if (!d) return NULL;
  while ((e = readdir(d)) != NULL) {
    const char *name = e->d_name;
    size_t l = strlen(name);
    if (l < 5 || strcasecmp(name + l - 5, ".gguf") != 0) continue;
    if (mode == 0) {
      if (hassubstr_ci(name, "dflash") || hassubstr_ci(name, "mmproj")) continue;
      if (hassubstr_ci(name, "00001-of")) {
        first_part = xstrdup(name);
        break; /* la primera parte gana siempre */
      }
    } else if (mode == 1) {
      if (!hassubstr_ci(name, "dflash2")) continue;
    } else {
      if (!hassubstr_ci(name, "mmproj")) continue;
    }
    if (!found) found = xstrdup(name);
  }
  closedir(d);
  if (mode == 0 && first_part) { free(found); return first_part; }
  return found;
}

/* valor de --model: el id si gufo lo registra, o la ruta al gguf si es propio */
static char *weights_of(const char *m) {
  char *dir = xasprintf("%s/%s", MODELS, m);
  char *f;
  if (is_gufo_model(m)) { free(dir); return xstrdup(m); }
  f = find_gguf(dir, 0);
  if (!f) die("no hay ningun .gguf de pesos en %s (modelo propio)", dir);
  {
    char *r = xasprintf("/models/%s/%s", m, f);
    free(f);
    free(dir);
    return r;
  }
}

static long dir_size(const char *path) { /* tamaño total, sin seguir symlinks */
  DIR *d = opendir(path);
  struct dirent *e;
  long total = 0;
  if (!d) return 0;
  while ((e = readdir(d)) != NULL) {
    /* sin saltar "." y ".." esto recursa hasta el infinito */
    if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
    char *child = xasprintf("%s/%s", path, e->d_name);
    struct stat st;
    if (!lstat(child, &st)) {
      if (S_ISDIR(st.st_mode)) total += dir_size(child);
      else if (S_ISREG(st.st_mode)) total += st.st_size;
    }
    free(child);
  }
  closedir(d);
  return total;
}

static char *du_str(const char *path) { /* como du -sh */
  struct stat st;
  double v;
  const char *u;
  int k = 0;
  static const char *units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  /* dir_size solo recorre directorios: un fichero (p. ej. un .hgn) se mide */
  if (!lstat(path, &st) && S_ISREG(st.st_mode)) v = (double)st.st_size;
  else v = (double)dir_size(path);
  while (v >= 1024 && k < 4) { v /= 1024; k++; }
  u = units[k];
  if (k == 0) return xasprintf("%.0f%s", v, u);
  return xasprintf("%.1f%s", v, u);
}

/* modelos de texto ya descargados (carpetas en MODELS, excluyendo las que
 * no son de texto ni los almacenes internos de gufo) */
static char **installed(int *count) {
  DIR *d = opendir(MODELS);
  struct dirent *e;
  char **out = NULL;
  int n = 0, cap = 0;
  static const char *skip_prefixes[] = {
    "blobs", "downloads", "embeddinggemma", "qwen3-asr", "qwen3-tts",
    "qwen3-reranker", "qwen-image", "minimax-h3", NULL};
  if (!d) { *count = 0; return NULL; }
  while ((e = readdir(d)) != NULL) {
    char *child;
    struct stat st;
    int skip = 0, i;
    if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
    child = xasprintf("%s/%s", MODELS, e->d_name);
    for (i = 0; skip_prefixes[i]; i++)
      if (has_prefix(e->d_name, skip_prefixes[i])) { skip = 1; break; }
    if (!skip && !lstat(child, &st) && S_ISDIR(st.st_mode)) {
      if (n == cap) {
        cap = cap ? cap * 2 : 8;
        out = realloc(out, (size_t)cap * sizeof *out);
        if (!out) die("memoria agotada");
      }
      out[n++] = xstrdup(e->d_name);
    }
    free(child);
  }
  closedir(d);
  *count = n;
  return out;
}

static char *random_hex(int bytes) {
  static const char hx[] = "0123456789abcdef";
  unsigned char buf[64];
  char *out;
  int i;
  FILE *f;
  if (bytes > (int)sizeof buf) bytes = (int)sizeof buf;
  f = fopen("/dev/urandom", "rb");
  if (!f || fread(buf, 1, (size_t)bytes, f) != (size_t)bytes) {
    if (f) fclose(f);
    die("no pude leer /dev/urandom");
  }
  fclose(f);
  out = malloc((size_t)bytes * 2 + 1);
  if (!out) die("memoria agotada");
  for (i = 0; i < bytes; i++) {
    out[2 * i] = hx[buf[i] >> 4];
    out[2 * i + 1] = hx[buf[i] & 15];
  }
  out[2 * bytes] = 0;
  return out;
}

static void init_env(void) {
  char *db, *master, *salt, *pw, *secret;
  Buf b;
  if (file_exists(ENV_FILE)) return;
  db = random_hex(16);
  master = xasprintf("sk-%s", random_hex(24));
  salt = xasprintf("sk-%s", random_hex(24));
  pw = random_hex(12);
  secret = random_hex(32);
  buf_init(&b);
  buf_add(&b,
    "# Secretos generados localmente. No compartas este archivo.\n"
    "LITELLM_MASTER_KEY=%s\n"
    "LITELLM_SALT_KEY=%s\n"
    "UI_USERNAME=admin\n"
    "UI_PASSWORD=%s\n"
    "POSTGRES_USER=litellm\n"
    "POSTGRES_DB=litellm\n"
    "POSTGRES_PASSWORD=%s\n"
    "DATABASE_URL=postgresql://litellm:%s@stack-db:5432/litellm\n"
    "STORE_MODEL_IN_DB=True\n"
    "OPENAI_API_BASE_URL=http://stack-litellm:4000/v1\n"
    "OPENAI_API_KEY=%s\n"
    "ENABLE_OLLAMA_API=False\n"
    "WEBUI_SECRET_KEY=%s\n"
    "DEFAULT_USER_ROLE=pending\n"
    "# Opcional: token de un tunel con nombre (dominio propio) creado en Cloudflare\n"
    "TUNNEL_TOKEN=\n",
    master, salt, pw, db, db, master, secret);
  write_file_priv(ENV_FILE, b.s);
}

/* ------------------------------------------------------------------ units quadlet */

/* ruta de la unidad; con --dry-run se escribe en un fichero aparte */
static char *unit_path(const char *unit) {
  if (DRY) return xstrdup(DRY);
  return xasprintf("%s/%s.container", UNITS, unit);
}

/* configuracion propia de un motor: el archivo `config` de su carpeta, con
 * lineas KEY=VALUE (# para comentarios). Se inyecta como Environment= en la
 * unidad, y va despues de lo que fija strix-serve, asi manda el usuario. */
static void engine_config(Buf *b, const char *engine) {
  char *path = xasprintf("%s/engines/%s/config", ROOT, engine);
  char **lines;
  int n = 0, i;
  lines = read_lines(path, &n);
  for (i = 0; i < n; i++) {
    char *p = lines[i];
    while (*p == ' ' || *p == '\t') p++;
    if (!*p || *p == '#' || !strchr(p, '=')) continue;
    buf_add(b, "Environment=%s\n", p);
  }
  free_lines(lines, n);
  free(path);
}

/* Opciones del generador: el entorno de la CLI prevalece sobre config.
 * La ultima definicion en config prevalece sobre las anteriores. */
static char *engine_option(const char *engine, const char *key) {
  const char *env = getenv(key);
  char *path, *value = NULL;
  char **lines;
  size_t len = strlen(key);
  int n = 0, i;
  if (env && *env) return xstrdup(env);
  path = xasprintf("%s/engines/%s/config", ROOT, engine);
  lines = read_lines(path, &n);
  for (i = 0; i < n; i++) {
    char *p = lines[i];
    while (*p == ' ' || *p == '\t') p++;
    if (!strncmp(p, key, len) && p[len] == '=') {
      free(value);
      value = xstrdup(p + len + 1);
    }
  }
  free_lines(lines, n);
  free(path);
  return value;
}

/* genera la unidad de una instancia de Gufo; names es NULL-terminado */
static void gufo_unit(const char *m, const char *unit, int port, long ctx,
                      const char *const *names) {
  char *dir = xasprintf("%s/%s", MODELS, m);
  char *w = weights_of(m);
  char *draft = NULL, *mm = NULL, *ap;
  char *crb = engine_option("gufo", "CACHE_RAM_BYTES");
  char *nodraft = engine_option("gufo", "NO_DRAFT");
  char *path = unit_path(unit);
  Buf b, args;
  int i, n = 0, has_extras = 0, has_auto;
  if (!is_dir(dir)) die("el modelo '%s' no existe en %s", m, MODELS);
  while (names && names[n]) n++;
  if (n == 0) die("gufo_unit sin nombres");
  {
    char **lines;
    int cnt = 0;
    lines = read_lines(EXTRA, &cnt);
    free_lines(lines, cnt);
    has_extras = cnt > 0;
  }
  buf_init(&args);
  buf_add(&args, "gufo serve --host 0.0.0.0 --port 8080 llm --model %s --context %ld", w, ctx);
  for (i = 0; i < n; i++)
    buf_add(&args, " --served-model-name %s", names[i]);
  /* con varias instancias, limitar la cache en RAM de cada una */
  if (has_extras) buf_add(&args, " --cache-ram-bytes %s",
                          crb && *crb ? crb : "4294967296");
  if (!nodraft || !*nodraft) {
    draft = find_gguf(dir, 1);
    if (draft)
      buf_add(&args, " --speculative dflash2 --dflash-model /models/%s/%s", m, draft);
  }
  mm = find_gguf(dir, 2);
  if (mm)
    buf_add(&args, " --mmproj /models/%s/%s", m, mm);
  buf_init(&b);
  buf_add(&b,
    "[Unit]\n"
    "Description=Gufo (%s)\n"
    "[Container]\n"
    "ContainerName=%s\n"
    "Image=%s\n"
    "Network=stack.network\n"
    "PublishPort=%s:%d:8080\n"
    "UserNS=keep-id:uid=1000,gid=1000\n"
    "AddDevice=/dev/kfd\n"
    "AddDevice=/dev/dri\n"
    "GroupAdd=keep-groups\n"
    "Ulimit=memlock=-1:-1\n"
    "Environment=GUFO_MODELS_DIR=/models\n"
    "Volume=%s:/models:z\n"
    "Exec=%s\n",
    m, unit, GUFO_IMG, bind_host(), port, MODELS, args.s);
  engine_config(&b, "gufo");
  buf_add(&b, "[Service]\nRestart=on-failure\nRestartSec=10\n"
              "TimeoutStartSec=600\n");
  ap = xasprintf("%s/autostart", HERE);
  has_auto = file_exists(ap);
  free(ap);
  if (has_auto) buf_add(&b, "[Install]\nWantedBy=default.target\n");
  write_file(path, b.s);
  free(path);
  free(dir);
  free(w);
  free(draft);
  free(mm);
  free(crb);
  free(nodraft);
  free(args.s);
  free(b.s);
}

/* genera la unidad del motor Halogen (la instancia principal). El servidor
 * escucha siempre en 8731 dentro del contenedor y en el host se publica en el
 * puerto del stack, para que LiteLLM y el resto funcionen igual que con Gufo.
 * Los pesos se montan en /models (el primer arranque los descarga ahi). */
static void halogen_unit(long ctx_force) {
  char *dir = halo_dir();
  char *m = halo_model();
  char *path = unit_path("stack-gufo");
  char *cp = NULL;
  long ctx = ctx_force > 0 ? ctx_force : atol(ctx_of("halogen"));
  int port = bind_port();
  int has_auto;
  Buf b;
  const char *npus = getenv("HALOGEN_NPU_MODELS");
  mkdir_p(dir);
  buf_init(&b);
  buf_add(&b,
    "[Unit]\n"
    "Description=Halogen (%s)\n"
    "[Container]\n"
    "ContainerName=stack-gufo\n"
    "Image=%s\n"
    "Network=stack.network\n"
    /* /health responde cuando el servidor de la API esta listo; python3 esta
     * en la imagen, curl puede que no */
    "HealthCmd=python3 -c 'import urllib.request as u;"
    "u.urlopen(\"http://127.0.0.1:8731/health\", timeout=5)'\n"
    "PublishPort=%s:%d:8731\n"
    "UserNS=keep-id:uid=1000,gid=1000\n"
    "AddDevice=/dev/kfd\n"
    "AddDevice=/dev/dri\n"
    "GroupAdd=keep-groups\n"
    "Ulimit=memlock=-1:-1\n"
    /* --ipc=host: en Fedora con SELinux es lo que permite mapear /dev/kfd */
    "PodmanArgs=--ipc=host\n"
    "Volume=%s:/models:z\n"
    /* Con keep-id HOME puede ser / y Xet no puede crear /.cache. */
    "Environment=HF_HOME=/models/.cache/huggingface\n"
    "Environment=HALOGEN_CTX=%ld\n",
    m, HALOGEN_IMG, bind_host(), port, dir, ctx);
  if (looks_like_file(m)) {
    cp = has_prefix(m, "/") ? xstrdup(m) : xasprintf("/models/%s", m);
    buf_add(&b, "Environment=HALOGEN_CHECKPOINT=%s\n", cp);
  } else {
    buf_add(&b, "Environment=HALOGEN_DOWNLOAD=%s\n", m);
  }
  if (npu_on()) {
    buf_add(&b, "AddDevice=/dev/accel/accel0\n");
    buf_add(&b, "Environment=HALOGEN_NPU_MODELS=%s\n",
            npus && *npus ? npus
                          : "decider-0.8b,qwen3-embedding-0.6b,"
                            "qwen3-reranker-0.6b,qwen3guard-gen-0.6b,qwen3.5-2b");
  }
  engine_config(&b, "halogen");
  buf_add(&b,
    "[Service]\n"
    "Restart=on-failure\n"
    "RestartSec=10\n"
    /* la primera vez descarga ~118 GiB de pesos */
    "TimeoutStartSec=3600\n");
  {
    char *ap = xasprintf("%s/autostart", HERE);
    has_auto = file_exists(ap);
    free(ap);
  }
  if (has_auto) buf_add(&b, "[Install]\nWantedBy=default.target\n");
  write_file(path, b.s);
  free(path);
  free(dir);
  free(m);
  free(cp);
  free(b.s);
}

static void litellm_entry(Buf *b, const char *public_name, const char *contenedor,
                          int cport) {
  buf_add(b,
    "  - model_name: %s\n"
    "    litellm_params:\n"
    "      model: openai/%s\n"
    "      api_base: http://%s:%d/v1\n"
    "      api_key: none\n",
    public_name, public_name, contenedor, cport);
}

static void litellm_config(void) {
  char *m = model();
  char **lines;
  int n = 0, i;
  Buf b;
  int halogen = engine_is_halogen();
  buf_init(&b);
  buf_add(&b,
    "# Generado por strix-serve: un modelo por cada instancia levantada.\n"
    "# Modelos externos (OpenAI, etc.) se agregan desde la UI de LiteLLM.\n"
    "model_list:\n");
  if (halogen) {
    char *pub = halo_served();
    /* el servidor de halogen escucha en 8731 dentro del contenedor */
    litellm_entry(&b, pub, "stack-gufo", 8731);
    free(pub);
  } else {
    char *pub = xasprintf("gufo/%s", m);
    litellm_entry(&b, pub, "stack-gufo", 8080);
    free(pub);
  }
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    char *line = lines[i], *sp = strchr(line, ' '), *id;
    char *pub;
    if (sp) *sp = 0;
    id = line;
    pub = xasprintf("gufo/%s", id);
    litellm_entry(&b, pub, slug(id), 8080);
    free(pub);
  }
  free_lines(lines, n);
  
  /* Agregar pass-through endpoints para Gufo (solo si no es Halogen) */
  if (!halogen) {
    buf_add(&b, "\n# Pass-through endpoints para modalidades de Gufo\n");
    buf_add(&b, "general_settings:\n");
    buf_add(&b, "  master_key: os.environ/LITELLM_MASTER_KEY\n");
    buf_add(&b, "  pass_through_endpoints:\n");
    buf_add(&b, "    - path: \"/v1/images/*\"\n");
    buf_add(&b, "      target: \"http://stack-gufo:8080\"\n");
    buf_add(&b, "      forward_headers: true\n");
    buf_add(&b, "    - path: \"/v1/audio/speech\"\n");
    buf_add(&b, "      target: \"http://stack-gufo:8080\"\n");
    buf_add(&b, "      forward_headers: true\n");
    buf_add(&b, "    - path: \"/v1/audio/transcriptions\"\n");
    buf_add(&b, "      target: \"http://stack-gufo:8080\"\n");
    buf_add(&b, "      forward_headers: true\n");
    buf_add(&b, "    - path: \"/v1/systemone\"\n");
    buf_add(&b, "      target: \"http://stack-gufo:8080\"\n");
    buf_add(&b, "      forward_headers: true\n");
    buf_add(&b, "    - path: \"/v1/embeddings\"\n");
    buf_add(&b, "      target: \"http://stack-gufo:8080\"\n");
    buf_add(&b, "      forward_headers: true\n");
    buf_add(&b, "    - path: \"/v1/rerank\"\n");
    buf_add(&b, "      target: \"http://stack-gufo:8080\"\n");
    buf_add(&b, "      forward_headers: true\n");
  } else {
    buf_add(&b, "general_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n");
  }
  
  {
    char *p = xasprintf("%s/litellm.yaml", HERE);
    write_file(p, b.s);
    free(p);
  }
  free(m);
  free(b.s);
}

static void filter_env2(const char *outfile, const char *const *prefixes,
                        const char *const *skip) {
  char *content = read_file(ENV_FILE), *p;
  Buf b;
  int i;
  if (!content) die("falta %s", ENV_FILE);
  buf_init(&b);
  p = content;
  while (*p) {
    char *nl = strchr(p, '\n');
    size_t len = nl ? (size_t)(nl - p) : strlen(p);
    int keep = 0, drop = 0;
    for (i = 0; prefixes[i] && !keep; i++)
      if (has_prefix(p, prefixes[i])) keep = 1;
    for (i = 0; skip && skip[i] && !drop; i++)
      if (has_prefix(p, skip[i])) drop = 1;
    if (keep && !drop) buf_add(&b, "%.*s\n", (int)len, p);
    if (!nl) break;
    p = nl + 1;
  }
  free(content);
  write_file_priv(outfile, b.s);
  free(b.s);
}

static void filter_env(const char *outfile, const char *const *prefixes) {
  filter_env2(outfile, prefixes, NULL);
}

static void write_units(void) {
  static const char *db_pfx[] = {"POSTGRES_", NULL};
  static const char *ll_pfx[] = {"LITELLM_", "UI_", "DATABASE_URL=", "STORE_MODEL", NULL};
  static const char *web_pfx[] = {"OPENAI_", "ENABLE_OLLAMA", "WEBUI_", "DEFAULT_USER", NULL};
  char *db_env = xasprintf("%s/db.env", HERE);
  char *ll_env = xasprintf("%s/litellm.env", HERE);
  char *web_env = xasprintf("%s/webui.env", HERE);
  char *path, *ap;
  Buf b;
  int has_auto;
  mkdir_p(UNITS);
  mkdir_p(MODELS);
  /* cada servicio recibe solo sus variables (Open WebUI no ve la base de LiteLLM) */
  filter_env(db_env, db_pfx);
  filter_env(web_env, web_pfx);
  if (comp_on("litellm")) litellm_config();
  path = xasprintf("%s/stack.network", UNITS);
  write_file(path, "[Network]\nNetworkName=stack\n");
  free(path);
  if (comp_on("db")) {
    path = xasprintf("%s/stack-db.container", UNITS);
    buf_init(&b);
    buf_add(&b,
      "[Container]\n"
      "ContainerName=stack-db\n"
      "Image=%s\n"
      "Network=stack.network\n"
      "EnvironmentFile=%s\n"
      "Volume=stack-db:/var/lib/postgresql/data\n"
      "[Service]\n"
      "Restart=on-failure\n",
      DB_IMG, db_env);
    write_file(path, b.s);
    free(b.s);
    free(path);
  } else {
    /* base de datos apagada: quitar la unidad para que no arranque */
    char *dp = xasprintf("%s/stack-db.container", UNITS);
    unlink(dp);
    free(dp);
  }
  ap = xasprintf("%s/autostart", HERE);
  has_auto = file_exists(ap);
  free(ap);
  if (comp_on("litellm")) {
    static const char *ll_skip[] = {"DATABASE_URL=", "STORE_MODEL", NULL};
    /* sin base de datos, LiteLLM arranca sin sesiones ni claves guardadas */
    if (comp_on("db")) filter_env(ll_env, ll_pfx);
    else filter_env2(ll_env, ll_pfx, ll_skip);
    path = xasprintf("%s/stack-litellm.container", UNITS);
    buf_init(&b);
    buf_add(&b,
      "%s"
      "[Container]\n"
      "ContainerName=stack-litellm\n"
      "Image=%s\n"
      "Network=stack.network\n"
      "EnvironmentFile=%s\n"
      "Volume=%s/litellm.yaml:/app/config.yaml:ro,z\n"
      "PublishPort=%s:4000:4000\n"
      "Exec=--config /app/config.yaml --port 4000\n"
      "[Service]\n"
      "Restart=on-failure\n"
      "RestartSec=10\n"
      "TimeoutStartSec=900\n%s",
      comp_on("db") ? "[Unit]\nRequires=stack-db.service\nAfter=stack-db.service\n"
                    : "",
      LITELLM_IMG, ll_env, HERE, bind_host(),
      has_auto ? "[Install]\nWantedBy=default.target" : "");
    write_file(path, b.s);
    free(b.s);
    free(path);
  } else {
    char *lp = xasprintf("%s/stack-litellm.container", UNITS);
    unlink(lp);
    free(lp);
  }
  if (comp_on("webui") && comp_on("litellm") && chat_on()) {
    path = xasprintf("%s/stack-webui.container", UNITS);
    buf_init(&b);
    buf_add(&b,
      "[Container]\n"
      "ContainerName=stack-webui\n"
      "Image=%s\n"
      "Network=stack.network\n"
      "EnvironmentFile=%s\n"
      "Volume=stack-webui:/app/backend/data\n"
      "PublishPort=%s:3000:8080\n"
      "[Service]\n"
      "Restart=on-failure\n"
      "TimeoutStartSec=900\n%s",
      WEBUI_IMG, web_env, bind_host(),
      has_auto ? "\n[Install]\nWantedBy=default.target" : "");
    write_file(path, b.s);
    free(b.s);
    free(path);
  } else {
    /* con el chat apagado, quitar la unidad: tampoco arranca con autostart */
    char *wp = xasprintf("%s/stack-webui.container", UNITS);
    unlink(wp);
    free(wp);
  }
  if (engine_is_halogen()) {
    halogen_unit(0);
  } else {
    char *m = model();
    char *ctx = ctx_of(m);
    char *g1 = xasprintf("gufo/%s", m);
    const char *gn[3];
    gn[0] = g1;
    gn[1] = "local";
    gn[2] = NULL;
    gufo_unit(m, "stack-gufo", bind_port(), atol(ctx), gn);
    free(g1);
    free(ctx);
    free(m);
  }
  {
    char **lines;
    int n = 0, i;
    lines = read_lines(EXTRA, &n);
    for (i = 0; i < n; i++) {
      char *line = lines[i], *sp = strchr(line, ' '), *id, *g;
      long c = 0;
      const char *en[2];
      if (sp) { *sp = 0; c = atol(sp + 1); }
      id = line;
      g = xasprintf("gufo/%s", id);
      en[0] = g;
      en[1] = NULL;
      gufo_unit(id, slug(id), port_of(id), c, en);
      free(g);
    }
    free_lines(lines, n);
  }
  if (run("systemctl --user daemon-reload"))
    die("no se pudo recargar systemd de usuario");
  free(db_env);
  free(ll_env);
  free(web_env);
}

static int wait_url(const char *url, int segundos) {
  int i;
  char cmd[1024];
  snprintf(cmd, sizeof cmd, "curl -sf -m 3 '%s' >/dev/null 2>&1", url);
  for (i = 0; i < segundos; i += 3) {
    if (run("%s", cmd) == 0) return 1;
    sleep_s(3);
  }
  return 0;
}

static char *state_of(const char *container) { /* activo | detenido */
  char *cmd = xasprintf(
    "podman ps --format '{{.Names}}' 2>/dev/null | grep -qx '%s'", container);
  int rc = run("%s", cmd);
  free(cmd);
  return xstrdup(rc == 0 ? "activo" : "detenido");
}

static void list_running(void) {
  int halogen = engine_is_halogen();
  int port = bind_port();
  char *m = halogen ? halo_served() : model();
  char *ctx = halogen ? ctx_of("halogen") : ctx_of(m);
  char *lip = lan_on() ? lan_ip() : NULL;
  char **lines;
  int n = 0, i;
  printf("%-28s %-9s %-9s %-24s %s\n", "MODELO", "ESTADO", "CONTEXTO",
         "LOCAL", "RED LOCAL");
  printf("%-28s %-9s %-9s %-24s %s\n", m, state_of("stack-gufo"), ctx,
         xasprintf("http://127.0.0.1:%d/v1", port), lan_cell(lip, port));
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n && !halogen; i++) {
    char *line = lines[i], *sp = strchr(line, ' '), *id, *u, *directo;
    if (sp) *sp = 0;
    id = line;
    u = slug(id);
    directo = xasprintf("http://127.0.0.1:%d/v1", port_of(id));
    printf("%-28s %-9s %-9s %-24s %s\n", xasprintf("gufo/%s", id), state_of(u),
           sp ? sp + 1 : "", directo, lan_cell(lip, port_of(id)));
    free(u);
    free(directo);
  }
  free_lines(lines, n);
  free(lip);
  free(m);
  free(ctx);
}

/* cuerpo de /v1/models de LiteLLM; NULL si no responde */
static char *litellm_models(void) {
  char *key = envval("LITELLM_MASTER_KEY");
  char *cmd = xasprintf(
    "curl -sf -m 15 -H 'Authorization: Bearer %s' http://127.0.0.1:4000/v1/models",
    key);
  FILE *f = popen(cmd, "r");
  Buf got;
  free(key);
  free(cmd);
  if (!f) return NULL;
  buf_init(&got);
  {
    char chunk[512];
    size_t r;
    while ((r = fread(chunk, 1, sizeof chunk, f)) > 0)
      buf_add(&got, "%.*s", (int)r, chunk);
  }
  pclose(f);
  if (!got.s || got.n == 0) {
    free(got.s);
    return NULL;
  }
  return got.s;
}

static void check_linked(void) {
  char *name = api_model(); /* gufo/<id>, o el nombre servido por halogen */
  char **lines;
  int n = 0, i, intento;
  char *got = NULL;
  /* LiteLLM responde liveliness antes de tener la lista de modelos: reintentar */
  for (intento = 0; intento < 10 && !got; intento++) {
    got = litellm_models();
    if (!got) sleep_s(3);
  }
  if (!got) {
    printf("  Aviso: LiteLLM no responde en el 4000 (¿arrancando?).\n");
    free(name);
    return;
  }
  {
    char *pat = xasprintf("\"%s\"", name);
    if (contains(got, pat)) printf("  enlazado en LiteLLM: %s\n", name);
    else printf("  FALTA en LiteLLM: %s\n", name);
    free(pat);
  }
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    char *line = lines[i], *sp = strchr(line, ' '), *id, *pat;
    if (sp) *sp = 0;
    id = line;
    pat = xasprintf("\"gufo/%s\"", id);
    if (contains(got, pat)) printf("  enlazado en LiteLLM: gufo/%s\n", id);
    else printf("  FALTA en LiteLLM: gufo/%s\n", id);
    free(pat);
  }
  free_lines(lines, n);
  free(got);
  free(name);
}

/* ---- metrics: tok/s, DFLASH y KV desde el /metrics de cada instancia ---- */

static int metric_get(const char *buf, const char *name, double *out) {
  size_t nl = strlen(name);
  const char *p = buf;
  while ((p = strstr(p, name)) != NULL) {
    /* coincidencia exacta: inicio de linea y seguido de espacio */
    if ((p == buf || p[-1] == '\n') && p[nl] == ' ') {
      *out = strtod(p + nl + 1, NULL);
      return 1;
    }
    p += nl;
  }
  return 0;
}

static char *fetch_metrics(int port) {
  char *cmd = xasprintf("curl -sf -m 5 'http://127.0.0.1:%d/metrics' 2>/dev/null", port);
  FILE *f = popen(cmd, "r");
  Buf got;
  char *s = NULL;
  if (f) {
    buf_init(&got);
    {
      char chunk[512];
      size_t r;
      while ((r = fread(chunk, 1, sizeof chunk, f)) > 0)
        buf_add(&got, "%.*s", (int)r, chunk);
    }
    pclose(f);
    if (got.s && got.n > 0) s = got.s;
    else free(got.s);
  }
  free(cmd);
  return s;
}

static void metrics_row(const char *label, const char *container, int port) {
  char *m;
  double gen = 0, avg = 0, prompt = 0, kv = 0, acc = 0, draft = 0, req = 0;
  int has_gen, has_avg = 0, has_prompt, has_kv, has_dflash = 0;
  if (strcmp(state_of(container), "detenido") == 0) {
    printf("%-26s %s\n", label, "detenido");
    return;
  }
  m = fetch_metrics(port);
  if (!m) {
    printf("%-26s %s\n", label, "activo, sin /metrics");
    return;
  }
  has_gen = metric_get(m, "llamacpp:predicted_tokens_seconds", &gen);
  has_prompt = metric_get(m, "llamacpp:prompt_tokens_seconds", &prompt);
  has_kv = metric_get(m, "llamacpp:kv_cache_usage_ratio", &kv);
  metric_get(m, "llamacpp:requests_processing", &req);
  {
    double tot = 0, secs = 0;
    if (metric_get(m, "llamacpp:tokens_predicted_total", &tot) &&
        metric_get(m, "llamacpp:tokens_predicted_seconds_total", &secs) && secs > 0) {
      avg = tot / secs;
      has_avg = 1;
    }
  }
  if (metric_get(m, "llamacpp:spec_decode_num_draft_tokens_total", &draft) &&
      draft > 0 &&
      metric_get(m, "llamacpp:spec_decode_num_accepted_tokens_total", &acc))
    has_dflash = 1;
  printf("%-26s ", label);
  if (has_gen) printf("%7.1f ", gen); else printf("%8s ", "-");
  if (has_avg) printf("%7.1f ", avg); else printf("%8s ", "-");
  if (has_prompt) printf("%9.1f ", prompt); else printf("%10s ", "-");
  if (has_dflash) printf("%6.1f%% ", acc / draft * 100.0); else printf("%7s ", "-");
  if (has_kv) printf("%5.1f%% ", kv * 100.0); else printf("%6s ", "-");
  printf("%3.0f\n", req);
  free(m);
}

static void cmd_metrics(void) {
  int halogen = engine_is_halogen();
  char *m = halogen ? halo_served() : model();
  char **lines;
  int n = 0, i;
  printf("%-26s %7s %7s %9s %7s %6s %4s\n",
         "MODELO", "GEN", "MEDIA", "PROMPT", "DRAFT", "KV", "PET");
  metrics_row(m, "stack-gufo", bind_port());
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    char *line = lines[i], *sp = strchr(line, ' '), *id, *u, *label;
    if (sp) *sp = 0;
    id = line;
    u = slug(id);
    label = xasprintf("gufo/%s", id);
    metrics_row(label, u, port_of(id));
    free(u);
    free(label);
  }
  free_lines(lines, n);
  free(m);
  printf("GEN/MEDIA/PROMPT en tokens/s (MEDIA desde el arranque); "
         "DRAFT = aceptacion del drafter (DFlash2/lookup); PET = peticiones en curso.\n");
}

/* ------------------------------------------------------------------ comandos */

typedef struct { char *id; long ctx; int set; } Sel;

/* ----------------------------------------------------------- opciones de up */

/* definidas mas abajo (seccion doctor); las usa `up` para avisar de memoria */
static long long dir_bytes(const char *path);
static void warn_mem(long long need);

typedef struct {
  long ctx;        /* -c / --ctx */
  int has_ctx;
  int halogen;     /* --halogen */
  int gufo;        /* --gufo */
  int npu;         /* --npu */
  int has_npu;     /* NPU indicada por CLI o perfil */
  int port;        /* --port N */
  int force;       /* --force / --yes */
  int dry;         /* --dry-run: solo imprime lo que haria */
  int chat;        /* --chat / --no-chat: 1 si, 0 no, -1 preguntar */
  char *halo;      /* modelo de halogen (--halo-model) */
  char *profile;   /* --profile */
} UpOpts;

static void usage_up(void) {
  puts(
    "Uso: strix-serve up [modelo...] [-c contexto] [opciones]\n"
    "     strix-serve up --halogen [repo_o_fichero] [opciones]\n"
    "     strix-serve up gufo|halogen [modelo] [opciones]\n"
    "\n"
    "  gufo, halogen     cambia de motor y repite el ultimo modelo que uso\n"
    "  -c, --ctx <t>     contexto (32k, 128k, 262144)\n"
    "  --halogen         motor halogen (Qwen3.8-Flash-Next y derivados)\n"
    "  --gufo            motor gufo (el que trae gufo-stack)\n"
    "  --halo-model <m>  repo de Hugging Face o .hgn de halogen\n"
    "  --npu             modelos pequenos en la NPU (solo halogen)\n"
    "  --port <n>        puerto de la API (8080 por defecto)\n"
    "  --profile <n>     perfil de `strix-serve profiles`\n"
    "  --chat/--no-chat  levanta o no el chat (Open WebUI)\n"
    "  --dry-run         imprime la unidad del motor y no arranca nada\n"
    "  --force, --yes    no pregunta: libera la GPU si hace falta\n"
    "\n"
    "Sin modelo y con el motor en halogen, `up` repite halogen.\n");
}

/* un perfil del archivo `profiles`, una linea:
 *   nombre motor modelo ctx npu puerto    ("-" para lo que no lleve) */
static void apply_profile(UpOpts *o) {
  char **lines;
  int n = 0, i;
  if (!o->profile) return;
  lines = read_lines(PROFILEFILE, &n);
  if (!lines) die("no hay perfiles en %s (mira strix-serve profiles)", PROFILEFILE);
  for (i = 0; i < n; i++) {
    char *line = xstrdup(lines[i]);
    char *name = strtok(line, " \t");
    char *eng = strtok(NULL, " \t");
    char *mod = strtok(NULL, " \t");
    char *ctxs = strtok(NULL, " \t");
    char *npus = strtok(NULL, " \t");
    char *ports = strtok(NULL, " \t");
    int found = name && !strcmp(name, o->profile);
    if (found) {
      if (!o->halogen && !o->gufo && eng) {
        if (!strcmp(eng, "halogen")) o->halogen = 1;
        else if (!strcmp(eng, "gufo")) o->gufo = 1;
      }
      if (!o->halo && mod && strcmp(mod, "-")) o->halo = xstrdup(mod);
      if (!o->has_ctx && ctxs && strcmp(ctxs, "-")) {
        o->ctx = parse_ctx(ctxs);
        o->has_ctx = 1;
      }
      if (!o->has_npu && npus && strcmp(npus, "-")) {
        o->npu = npus[0] == '1';
        o->has_npu = 1;
      }
      if (!o->port && ports && strcmp(ports, "-")) o->port = atoi(ports);
    }
    free(line);
    if (found) {
      free_lines(lines, n);
      return;
    }
  }
  free_lines(lines, n);
  die("perfil '%s' no esta en %s (mira strix-serve profiles)", o->profile,
      PROFILEFILE);
}

/* systemctl para las units del stack, una a una: si se pasan varias en el
 * mismo comando y alguna no existe, systemd aborta la cola entera y no para
 * ni una (Failed to enqueue jobs) */
static void systemctl_units(const char *verb, int with_engine, int want_chat) {
  if (comp_on("db"))
    run("systemctl --user %s stack-db >/dev/null 2>&1 || true", verb);
  if (with_engine)
    run("systemctl --user %s stack-gufo >/dev/null 2>&1 || true", verb);
  if (comp_on("litellm"))
    run("systemctl --user %s stack-litellm >/dev/null 2>&1 || true", verb);
  if (want_chat && comp_on("webui") && comp_on("litellm"))
    run("systemctl --user %s stack-webui >/dev/null 2>&1 || true", verb);
}

/* reinicia el stack completo, o solo los componentes (sin motor) */
static void restart_stack(int with_engine, int want_chat) {
  systemctl_units("restart", with_engine, want_chat);
}

/* espera a los componentes que faltan por responder */
static void wait_components(int want_chat) {
  if (comp_on("litellm")) {
    if (!wait_url("http://127.0.0.1:4000/health/liveliness", 600))
      die("LiteLLM no arranco: strix-serve logs litellm");
  }
  if (want_chat && comp_on("webui") && comp_on("litellm")) {
    if (!wait_url("http://127.0.0.1:3000/health", 900))
      die("Open WebUI no arranco: strix-serve logs webui");
  }
  if (comp_on("litellm")) check_linked();
}

/* unidades de instancia de otro lanzamiento (gufo-stack, otra sesion): se
 * detienen para que no peleen por la GPU. Solo las que no estan en `extra`,
 * que son las nuestras y ya las suelta `up`. */
static void stop_foreign_units(void) {
  DIR *d;
  struct dirent *e;
  if (!is_dir(UNITS)) return;
  d = opendir(UNITS);
  if (!d) return;
  while ((e = readdir(d))) {
    char *name = e->d_name;
    size_t l = strlen(name);
    char *id;
    if (!has_prefix(name, "stack-gufo-")) continue;
    if (l < 21 || strcmp(name + l - 10, ".container") != 0) continue;
    id = xasprintf("%.*s", (int)(l - 21), name + 11);
    if (id[0] && !is_extra(id)) {
      char *u = slug(id);
      printf("Deteniendo instancia ajena: %s\n", id);
      run("systemctl --user stop %s >/dev/null 2>&1 || true", u);
      free(u);
    }
    free(id);
  }
  closedir(d);
}

/* procesos con /dev/kfd abierto: es el dispositivo de computo de AMD, el que
 * usan los motores de inferencia. Un nodo /dev/dri/renderD* NO vale: lo abre
 * el compositor de GNOME, Chrome y media X11 para dibujar, y no es ocupante
 * de GPU en este sentido. */
typedef struct { pid_t pid; char comm[32]; } Holder;

static int gpu_holders(Holder *out, int max) {
  DIR *d = opendir("/proc");
  struct dirent *e;
  int n = 0;
  if (!d) return 0;
  while ((e = readdir(d)) && n < max) {
    char fdd[64], link[256], cpath[96];
    DIR *fd;
    struct dirent *f;
    pid_t pid;
    if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
    pid = (pid_t)atoi(e->d_name);
    if (pid <= 0 || pid == getpid()) continue;
    snprintf(fdd, sizeof fdd, "/proc/%s/fd", e->d_name);
    fd = opendir(fdd);
    if (!fd) continue;
    while ((f = readdir(fd)) && n < max) {
      char path[128];
      ssize_t r;
      if (f->d_name[0] == '.') continue;
      snprintf(path, sizeof path, "/proc/%s/fd/%s", e->d_name, f->d_name);
      r = readlink(path, link, sizeof link - 1);
      if (r < 0) continue;
      link[r] = 0;
      if (!has_prefix(link, "/dev/kfd")) continue;
      out[n].pid = pid;
      out[n].comm[0] = 0;
      snprintf(cpath, sizeof cpath, "/proc/%s/comm", e->d_name);
      {
        FILE *cf = fopen(cpath, "r");
        if (cf) {
          if (!fgets(out[n].comm, sizeof out[n].comm, cf)) out[n].comm[0] = 0;
          fclose(cf);
        }
      }
      n++;
      break;
    }
    closedir(fd);
  }
  closedir(d);
  return n;
}

/* deja la GPU libre: para lo que quede (lo nuestro ya se para solo) y, si
 * sigue ocupada, pide confirmacion en terminal o exige --force/--yes */
static void ensure_gpu_free(int force) {
  Holder h[32];
  int n = 0, i, t;
  for (t = 0; t < 10; t++) { /* hasta ~20 s: que se solten solas */
    n = gpu_holders(h, 32);
    if (!n) return;
    sleep_s(2);
  }
  printf("La GPU la siguen ocupando:\n");
  for (i = 0; i < n; i++) printf("  - pid %d %s\n", (int)h[i].pid, h[i].comm);
  if (!force) {
    char a[64];
    if (!isatty(0))
      die("sin terminal no puedo confirmar: relanza con --force (o --yes)");
    printf("Detenerlos? (Enter = si, n = no): ");
    fflush(stdout);
    if (!fgets(a, sizeof a, stdin)) die("cancelado: la GPU sigue ocupada");
    {
      size_t l = strlen(a);
      while (l && (a[l - 1] == '\n' || a[l - 1] == '\r')) a[--l] = 0;
      if (*a && (a[0] == 'n' || a[0] == 'N')) {
        /* no se toca nada mas: se deja el stack como estaba */
        run("systemctl --user start stack-gufo >/dev/null 2>&1 || true");
        die("cancelado: la GPU sigue ocupada (he vuelto a levantar lo de antes)");
      }
    }
  }
  for (i = 0; i < n; i++) kill(h[i].pid, SIGTERM);
  for (t = 0; t < 15; t++) {
    n = gpu_holders(h, 32);
    if (!n) {
      printf("GPU libre.\n");
      return;
    }
    sleep_s(2);
  }
  for (i = 0; i < n; i++) kill(h[i].pid, SIGKILL);
  sleep_s(3);
  n = gpu_holders(h, 32);
  if (n) die("la GPU sigue ocupada por %d proceso(s)", n);
  printf("GPU libre.\n");
}

/* el nombre con que halogen publica el modelo en /v1/models; se guarda en
 * `served` para que LiteLLM apunte al nombre real */
static int discover_served(void) {
  char *url = xasprintf("http://127.0.0.1:%d/v1/models", bind_port());
  char cmd[1024], chunk[512];
  FILE *f;
  Buf b;
  size_t r;
  char *p, *ini, *fin;
  int ok = 0;
  snprintf(cmd, sizeof cmd, "curl -sf -m 15 '%s'", url);
  f = popen(cmd, "r");
  free(url);
  if (!f) return 0;
  buf_init(&b);
  while ((r = fread(chunk, 1, sizeof chunk, f)) > 0)
    buf_add(&b, "%.*s", (int)r, chunk);
  pclose(f);
  p = b.s ? strstr(b.s, "\"id\":\"") : NULL;
  ini = p ? p + 6 : NULL;
  fin = ini ? strchr(ini, '"') : NULL;
  if (ini && fin && fin > ini) {
    char *name = xasprintf("%.*s", (int)(fin - ini), ini);
    char *tmp = xasprintf("%s.tmp", SERVEDFILE);
    write_file(tmp, name);
    rename(tmp, SERVEDFILE);
    free(tmp);
    printf("halogen sirve el modelo como: %s\n", name);
    free(name);
    ok = 1;
  }
  free(b.s);
  return ok;
}

/* pinta lo que `up` haria sin tocar nada: la unidad del motor */
static void print_dry(const char *what, const char *model_id, long ctx) {
  char *path = xasprintf("%s/.unit", HERE);
  char *txt;
  DRY = path;
  if (!strcmp(what, "halogen")) {
    halogen_unit(ctx);
  } else {
    char *m = model_id ? xstrdup(model_id) : model();
    char *c = ctx > 0 ? xasprintf("%ld", ctx) : ctx_of(m);
    char *g1 = xasprintf("gufo/%s", m);
    const char *gn[3];
    gn[0] = g1;
    gn[1] = "local";
    gn[2] = NULL;
    gufo_unit(m, "stack-gufo", bind_port(), atol(c), gn);
    free(g1);
    free(c);
    free(m);
  }
  DRY = NULL;
  txt = read_file(path);
  if (txt) {
    printf("# %s\n%s", what, txt);
    free(txt);
  }
  unlink(path);
  free(path);
}

/* ------------------------------------------------------------- up: halogen */

static void restart_engine(void) {
  if (run("systemctl --user restart stack-gufo")) {
    run("journalctl --user -u stack-gufo.service -n 15 --no-pager >&2");
    die("fallo stack-gufo; revisa Quadlet: %s/stack-gufo.container", UNITS);
  }
}

static void start_halogen(const char *url) {
  char *dir = halo_dir();
  time_t start, next;
  fflush(stdout);
  if (run("podman image exists '%s'", HALOGEN_IMG)) {
    fprintf(stderr, "Descargando imagen %s...\n", HALOGEN_IMG);
    if (run("podman pull '%s'", HALOGEN_IMG))
      die("fallo la descarga de la imagen %s", HALOGEN_IMG);
  }
  restart_engine();
  fprintf(stderr, "Esperando a Halogen. Logs en vivo: strix-serve logs halogen\n");
  start = next = time(NULL);
  while (time(NULL) - start < 3600) {
    if (run("systemctl --user is-active --quiet stack-gufo")) {
      run("journalctl --user -u stack-gufo.service -n 25 --no-pager >&2");
      die("Halogen se detuvo durante el arranque: strix-serve logs halogen");
    }
    if (!run("curl -sf -m 3 '%s' >/dev/null 2>&1", url)) {
      free(dir);
      return;
    }
    if (time(NULL) >= next) {
      fprintf(stderr, "Halogen: %lds esperando | total en %s: %.2f GiB\n",
              (long)(time(NULL) - start), dir, dir_size(dir) / 1073741824.0);
      next = time(NULL) + 10;
    }
    sleep_s(3);
  }
  die("Halogen no respondio en una hora: strix-serve logs halogen");
}

static void cmd_up_halogen(UpOpts *o, int argc, char **argv) {
  char *url, *m;
  long ctx;

  if (argc > 1)
    die("con --halogen solo cabe un modelo: strix-serve up --halogen [repo_o_fichero]");
  if (argc == 1) {
    free(o->halo);
    o->halo = xstrdup(argv[0]);
  }
  if (!o->dry) { /* --dry-run no deja huella */
    if (o->halo) set_halo_model(o->halo);
    if (o->has_ctx) set_ctx("halogen", o->ctx);
    if (o->port) set_port(o->port);
    if (o->has_npu) set_npu(o->npu);
    set_engine("halogen");
  }

  if (o->dry) {
    print_dry("halogen", NULL, o->has_ctx ? o->ctx : 0);
    return;
  }

  m = halo_model();
  ctx = atol(ctx_of("halogen"));
  url = ready_url();
  printf("Motor: halogen (%s)\n", m);

  /* las instancias extra de gufo no pueden convivir con halogen */
  {
    char **lines;
    int n = 0, i;
    lines = read_lines(EXTRA, &n);
    for (i = 0; i < n; i++) {
      char *sp = strchr(lines[i], ' ');
      if (sp) *sp = 0;
      drop_extra(lines[i]);
    }
    free_lines(lines, n);
  }
  init_env();
  stop_foreign_units();
  /* nuestra propia instancia se para ahora: `up` la vuelve a levantar */
  run("systemctl --user stop stack-gufo >/dev/null 2>&1 || true");
  ensure_gpu_free(o->force);
  {
    char *m = halo_model();
    if (looks_like_file(m)) {
      const char *base = strrchr(m, '/');
      char *cand = has_prefix(m, "/") ? xstrdup(m)
                                      : xasprintf("%s/%s", halo_dir(), base ? base + 1 : m);
      struct stat st;
      warn_mem(stat(cand, &st) == 0 ? st.st_size : (118LL << 30));
      free(cand);
    } else {
      warn_mem(118LL << 30); /* Flash-Next: ~118 GiB de pesos */
    }
    free(m);
  }
  write_units();
  printf("Levantando halogen (ctx %ld%s)...\n", ctx,
         npu_on() ? ", con NPU" : "");
  start_halogen(url);
  free(url);
  if (!discover_served())
    printf("Aviso: no pude leer /v1/models; LiteLLM usara un nombre supuesto.\n");
  write_units(); /* con el nombre servido real en la config de LiteLLM */
  restart_stack(0, chat_on());
  wait_components(chat_on());
  printf("Listo.\n");
  list_running();
  printf("API halogen http://127.0.0.1:%d/v1 | LiteLLM http://127.0.0.1:4000/ui\n",
         bind_port());
  free(m);
}

/* ---------------------------------------------------------------- up: gufo */

static void cmd_up_gufo(UpOpts *o, int argc, char **argv) {
  char **list;
  int nlist = 0, i, j, ask = 0, failed = 0, want_chat = 1;
  long c = o->ctx;
  Sel *sel = NULL;
  int nsel = 0;
  char ans[4096];
  char *m;

  list = installed(&nlist);
  if (nlist == 0) {
    fprintf(stderr,
      "No tienes ningun modelo instalado. Anade primero alguno:\n"
      "  strix-serve models                        # ver disponibles\n"
      "  strix-serve install qwen4-35b-a3b-q4      # descargar uno\n");
    exit(1);
  }
  if (argc == 0) { /* menu interactivo */
    m = model();
    ask = 1;
    printf("Modelos instalados:\n");
    for (i = 0; i < nlist; i++) {
      const char *mark = "";
      if (strcmp(list[i], m) == 0) mark = "(principal la ultima vez)";
      else if (is_extra(list[i])) mark = "(levantado la ultima vez)";
      printf("  %d) %-24s %6s %s\n", i + 1, list[i],
             du_str(xasprintf("%s/%s", MODELS, list[i])), mark);
    }
    printf("  a) todos\n");
    printf("Escribe los numeros separados por espacio (el primero sera el principal),\n");
    printf("'a' para todos, o Enter para cancelar: ");
    fflush(stdout);
    if (!fgets(ans, sizeof ans, stdin)) ans[0] = 0;
    free(m);
    {
      size_t l = strlen(ans);
      while (l && (ans[l - 1] == '\n' || ans[l - 1] == '\r')) ans[--l] = 0;
    }
    if (!*ans) {
      printf("\nCancelado, no se cambio nada.\n");
      exit(0);
    }
    if (!strcasecmp(ans, "a") || !strcasecmp(ans, "all") || !strcasecmp(ans, "todos")) {
      sel = calloc((size_t)nlist, sizeof *sel);
      for (i = 0; i < nlist; i++) sel[i].id = xstrdup(list[i]);
      nsel = nlist;
    } else {
    /* separar por comas o espacios */
    for (i = 0; ans[i]; i++)
      if (ans[i] == ',') ans[i] = ' ';
    {
      char *tok = strtok(ans, " \t");
      while (tok) {
        if (nsel == nlist * 2) break;
        sel = realloc(sel, (size_t)(nsel + 1) * sizeof *sel);
        sel[nsel].id = NULL;
        sel[nsel].ctx = 0;
        sel[nsel].set = 0;
        /* numero o nombre */
        if (tok[0] >= '0' && tok[0] <= '9' && strspn(tok, "0123456789") == strlen(tok)) {
          int num = atoi(tok);
          if (num < 1 || num > nlist) die("numero fuera de la lista: %s", tok);
          sel[nsel].id = xstrdup(list[num - 1]);
        } else {
          sel[nsel].id = xstrdup(tok);
        }
        nsel++;
        tok = strtok(NULL, " \t");
      }
    }
    if (nsel == 0) {
      printf("\nCancelado, no se cambio nada.\n");
      exit(0);
    }
    }
  } else if (argc == 1 &&
             (strcmp(argv[0], "a") == 0 || strcmp(argv[0], "all") == 0 ||
              strcmp(argv[0], "todos") == 0)) {
    sel = calloc((size_t)nlist, sizeof *sel);
    for (i = 0; i < nlist; i++) sel[i].id = xstrdup(list[i]);
    nsel = nlist;
  } else {
    for (i = 0; i < argc; i++) {
      char *tok = xstrdup(argv[i]), *colon = strchr(tok, ':');
      char *own = NULL;
      if (colon) {
        *colon = 0;
        own = xasprintf("%ld", parse_ctx(colon + 1));
      }
      if (tok[0] >= '0' && tok[0] <= '9' && strspn(tok, "0123456789") == strlen(tok)) {
        int num = atoi(tok);
        char *tmp;
        if (num < 1 || num > nlist) die("numero fuera de la lista: %s", tok);
        tmp = xstrdup(list[num - 1]);
        free(tok);
        tok = tmp;
      }
      if (!is_dir(xasprintf("%s/%s", MODELS, tok)) ) {
        char *p = xasprintf("%s/%s", MODELS, tok);
        int ok = is_dir(p);
        free(p);
        if (!ok) die("'%s' no esta instalado. Prueba: strix-serve install %s", tok, tok);
      }
      {
        int dup = 0;
        for (j = 0; j < nsel; j++)
          if (strcmp(sel[j].id, tok) == 0) dup = 1;
        if (!dup) {
          sel = realloc(sel, (size_t)(nsel + 1) * sizeof *sel);
          sel[nsel].id = tok;
          sel[nsel].ctx = 0;
          sel[nsel].set = 0;
          nsel++;
        } else free(tok);
      }
      if (own) {
        for (j = 0; j < nsel; j++)
          if (strcmp(sel[j].id, tok) == 0) { sel[j].ctx = atol(own); sel[j].set = 1; }
        free(own);
      }
    }
  }
  if (nsel == 0) die("no elegi ningun modelo");
  /* contexto de cada uno */
  for (i = 0; i < nsel; i++) {
    if (sel[i].set) continue;
    if (c) { sel[i].ctx = c; sel[i].set = 1; continue; }
    sel[i].ctx = atol(ctx_of(sel[i].id));
    sel[i].set = 1;
    if (ask) {
      printf("Contexto de %s [%ldk] (ej. 32k, 128k, 1m; Enter = dejarlo): ",
             sel[i].id, sel[i].ctx / 1024);
      fflush(stdout);
      if (fgets(ans, sizeof ans, stdin)) {
        size_t l = strlen(ans);
        while (l && (ans[l - 1] == '\n' || ans[l - 1] == '\r')) ans[--l] = 0;
        if (*ans) sel[i].ctx = parse_ctx(ans);
      }
    }
  }
  for (i = 0; i < nsel; i++) check_ctx(sel[i].id, sel[i].ctx);

  if (o->dry) { /* solo imprime lo que haria; no toca nada */
    print_dry("gufo", sel[0].id, sel[0].ctx);
    return;
  }

  /* el chat (Open WebUI) es opcional: --chat/--no-chat lo fijan, el menu
   * pregunta y lo recuerda; sin menu se respeta lo guardado en `chat` */
  if (o->chat >= 0) {
    want_chat = o->chat;
    set_chat(want_chat);
  } else if (ask) {
    int cur = chat_on();
    printf("Levantar el chat (Open WebUI)? (Enter = %s, n = no): ",
           cur ? "si" : "no");
    fflush(stdout);
    if (fgets(ans, sizeof ans, stdin)) {
      size_t l = strlen(ans);
      while (l && (ans[l - 1] == '\n' || ans[l - 1] == '\r')) ans[--l] = 0;
      if (!*ans) want_chat = cur;
      else want_chat = !(ans[0] == 'n' || ans[0] == 'N');
    }
    set_chat(want_chat);
  } else {
    want_chat = chat_on();
  }
  if (!want_chat) {
    /* si quedo corriendo de una sesion anterior, pararlo y deshabilitarlo */
    run("systemctl --user stop stack-webui >/dev/null 2>&1 || true");
    run("systemctl --user disable stack-webui >/dev/null 2>&1 || true");
  }

  init_env();
  /* soltar las instancias anteriores */  {
    char **lines;
    int n = 0;
    lines = read_lines(EXTRA, &n);
    for (i = 0; i < n; i++) {
      char *sp = strchr(lines[i], ' ');
      if (sp) *sp = 0;
      drop_extra(lines[i]);
    }
    free_lines(lines, n);
  }
  /* instancias ajenas (gufo-stack) fuera y GPU libre antes de arrancar */
  stop_foreign_units();
  run("systemctl --user stop stack-gufo >/dev/null 2>&1 || true");
  ensure_gpu_free(o->force);
  {
    long long need = 0;
    char *dir = xasprintf("%s/%s", MODELS, sel[0].id);
    if (is_dir(dir)) need = dir_bytes(dir);
    free(dir);
    warn_mem(need);
  }
  write_file(STATE, "");
  {
    char *p = xasprintf("%s\n", sel[0].id);
    write_file(STATE, p);
    free(p);
  }
  for (i = 0; i < nsel; i++) set_ctx(sel[i].id, sel[i].ctx);
  for (i = 1; i < nsel; i++) {
    char *p = xasprintf("%s %ld\n", sel[i].id, sel[i].ctx);
    FILE *f = fopen(EXTRA, "a");
    if (!f) die("no puedo escribir %s", EXTRA);
    fputs(p, f);
    fclose(f);
    free(p);
  }
  /* el motor queda fijado como gufo (y la NPU, apagada) */
  set_engine("gufo");
  set_npu(0);
  if (o->port) set_port(o->port);
  write_units();
  {
    Buf b;
    buf_init(&b);
    for (i = 0; i < nsel; i++) buf_add(&b, "%s%s", i ? " " : "", sel[i].id);
    printf("Levantando: %s (la primera vez tarda varios minutos)...\n", b.s);
    free(b.s);
  }
  restart_stack(1, want_chat);
  {
    char *url = ready_url();
    int ok = wait_url(url, 600);
    free(url);
    if (!ok) die("Gufo no arranco: strix-serve logs gufo");
  }
  /* de uno en uno, para saber cual no cabe */
  for (i = 1; i < nsel; i++) {
    char *u = slug(sel[i].id);
    int port = port_of(sel[i].id);
    char url[64];
    printf("Cargando %s...\n", sel[i].id);
    run("systemctl --user restart %s || true", u);
    snprintf(url, sizeof url, "http://127.0.0.1:%d/ready", port);
    if (!wait_url(url, 600)) {
      fprintf(stderr, "No cargo %s (memoria?); sigo sin el.\n", sel[i].id);
      drop_extra(sel[i].id);
      failed = 1;
    }
    free(u);
  }
  if (failed) {
    char **lines;
    int n = 0;
    write_units();
    if (comp_on("litellm")) run("systemctl --user restart stack-litellm");
    lines = read_lines(EXTRA, &n);
    for (i = 0; i < n; i++) {
      char *sp = strchr(lines[i], ' '), *u;
      if (sp) *sp = 0;
      u = slug(lines[i]);
      run("systemctl --user restart %s", u);
      free(u);
    }
    free_lines(lines, n);
  }
  wait_components(want_chat);
  printf("Listo.\n");
  list_running();
  if (want_chat)
    printf("Chat http://127.0.0.1:3000 | LiteLLM http://127.0.0.1:4000/ui (claves: strix-serve keys)\n");
  else
    printf("LiteLLM http://127.0.0.1:4000/ui (claves: strix-serve keys); "
           "chat apagado (strix-serve chat on)\n");
  {
    char *lip = lan_on() ? lan_ip() : NULL;
    if (lip) {
      if (want_chat)
        printf("Red local: chat http://%s:3000 | LiteLLM http://%s:4000/ui\n",
               lip, lip);
      else
        printf("Red local: LiteLLM http://%s:4000/ui\n", lip);
      free(lip);
    }
  }
  for (i = 0; i < nsel; i++) free(sel[i].id);
  free(sel);
}

/* up [modelo...] [-c contexto] [--profile ...]; el motor por defecto es
 * gufo y --halogen (o un perfil que lo diga) cambia a halogen */
/* el principal de la ultima vez y sus instancias extra, si siguen instalados */
static char **last_gufo_models(int *n) {
  char **lines, **out, *m = model();
  int nl = 0, i;
  lines = read_lines(EXTRA, &nl);
  out = calloc((size_t)nl + 2, sizeof *out);
  *n = 0;
  if (*m && is_dir(xasprintf("%s/%s", MODELS, m))) out[(*n)++] = xstrdup(m);
  for (i = 0; *n && i < nl; i++) {
    char *sp = strchr(lines[i], ' ');
    if (sp) *sp = 0;
    if (*lines[i] && is_dir(xasprintf("%s/%s", MODELS, lines[i])))
      out[(*n)++] = xstrdup(lines[i]);
  }
  free_lines(lines, nl);
  free(m);
  return out;
}

/* forward declarations */
static void cmd_down(void);
static void cmd_up(int argc, char **argv);
static void cmd_gufo_modality(int argc, char **argv);

static void cmd_switch(int argc, char **argv) {
  if (argc < 1) die("uso: strix-serve switch <perfil>");
  cmd_down();
  {
    char *up_argv[3];
    up_argv[0] = (char *)"--profile";
    up_argv[1] = argv[0];
    up_argv[2] = NULL;
    cmd_up(2, up_argv);
  }
}

static void cmd_up(int argc, char **argv) {
  UpOpts o;
  int i, gufo_argc, restore = 0;
  char *uno[1];
  char **gufo_argv;
  char **pos = calloc((size_t)argc + 1, sizeof *pos);
  int npos = 0;

  memset(&o, 0, sizeof o);
  o.chat = -1;
  /* las opciones van en cualquier posicion; lo que no es opcion es un modelo */
  for (i = 0; i < argc; i++) {
    const char *a = argv[i];
    if (!strcmp(a, "-c") || !strcmp(a, "--ctx")) {
      if (i + 1 >= argc) die("falta el contexto despues de %s", a);
      o.ctx = parse_ctx(argv[++i]);
      o.has_ctx = 1;
    } else if (!strcmp(a, "--halogen")) o.halogen = 1;
    else if (!strcmp(a, "--gufo")) o.gufo = 1;
    else if (!strcmp(a, "--npu")) { o.npu = 1; o.has_npu = 1; }
    else if (!strcmp(a, "--dry-run")) o.dry = 1;
    else if (!strcmp(a, "--force") || !strcmp(a, "-y") || !strcmp(a, "--yes"))
      o.force = 1;
    else if (!strcmp(a, "--chat")) o.chat = 1;
    else if (!strcmp(a, "--no-chat")) o.chat = 0;
    else if (!strcmp(a, "--port")) {
      if (i + 1 >= argc) die("falta el puerto despues de --port");
      o.port = atoi(argv[++i]);
      if (o.port <= 0 || o.port > 65535) die("puerto invalido: %s", argv[i]);
    } else if (!strcmp(a, "--halo-model") || !strcmp(a, "--model")) {
      if (i + 1 >= argc) die("falta el modelo despues de %s", a);
      free(o.halo);
      o.halo = xstrdup(argv[++i]);
    } else if (!strcmp(a, "--profile")) {
      if (i + 1 >= argc) die("falta el nombre despues de --profile");
      free(o.profile);
      o.profile = xstrdup(argv[++i]);
    } else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
      usage_up();
      exit(0);
    } else if (has_prefix(a, "-") && strlen(a) > 1) {
      die("opcion desconocida: %s (mira strix-serve help)", a);
    } else {
      pos[npos++] = xstrdup(a);
    }
  }
  /* `up gufo` / `up halogen`: cambia de motor y repite su ultimo modelo */
  if (npos && (!strcmp(pos[0], "gufo") || !strcmp(pos[0], "halogen"))) {
    int h = !strcmp(pos[0], "halogen");
    if (h ? o.gufo : o.halogen) die("has pedido dos motores distintos");
    if (h) o.halogen = 1;
    else o.gufo = restore = 1;
    free(pos[0]);
    memmove(pos, pos + 1, (size_t)--npos * sizeof *pos);
  }
  apply_profile(&o);
  /* un perfil puede traer el modelo: si no se dio ninguno, ese es */
  gufo_argc = npos;
  gufo_argv = pos;
  if (gufo_argc == 0 && o.halo && !o.halogen) {
    uno[0] = o.halo;
    gufo_argv = uno;
    gufo_argc = 1;
  }
  /* sin modelo anterior instalado queda el menu */
  if (gufo_argc == 0 && restore) gufo_argv = last_gufo_models(&gufo_argc);
  if (o.halogen || (!o.gufo && gufo_argc == 0 && engine_is_halogen()))
    cmd_up_halogen(&o, npos, pos);
  else
    cmd_up_gufo(&o, gufo_argc, gufo_argv);
  free(pos);
}

static void cmd_use(const char *m) {
  char *old, *path;
  if (!m || !*m) die_usage("use", "use <id>");
  if (engine_is_halogen())
    die("'use' cambia el modelo de gufo; ahora el motor es halogen.\n"
        "Vuelve a gufo con: strix-serve up --gufo %s", m);
  path = xasprintf("%s/%s", MODELS, m);
  if (!is_dir(path)) die("'%s' no esta instalado. Prueba: strix-serve install %s", m, m);
  free(path);
  old = model();
  if (is_extra(m)) drop_extra(m);
  {
    char *p = xasprintf("%s\n", m);
    write_file(STATE, p);
    free(p);
  }
  write_units();
  restart_stack(1, 1);
  printf("Cargando %s...\n", m);
  {
    char *url = ready_url();
    int ok = wait_url(url, 600);
    free(url);
    if (!ok) {
      char *p;
      fprintf(stderr, "No cargo; vuelvo a %s. Detalle: strix-serve logs gufo\n", old);
      p = xasprintf("%s\n", old);
      write_file(STATE, p);
      free(p);
      write_units();
      restart_stack(1, 1);
      exit(1);
    }
  }
  printf("Activo: %s\n", m);
  free(old);
}

static void reload(void) { /* regenera y reinicia solo lo que cambio */
  char *before = read_file(xasprintf("%s/stack-gufo.container", UNITS));
  char *after;
  char *url;
  write_units();
  after = read_file(xasprintf("%s/stack-gufo.container", UNITS));
  if ((before == NULL) != (after == NULL) ||
      (before && after && strcmp(before, after) != 0)) {
    restart_engine();
    url = ready_url();
    if (!wait_url(url, 600)) {
      free(url);
      die("el motor principal no arranco: strix-serve logs gufo");
    }
    free(url);
    if (engine_is_halogen()) discover_served();
  }
  if (comp_on("litellm")) {
    run("systemctl --user restart stack-litellm");
    if (!wait_url("http://127.0.0.1:4000/health/liveliness", 600))
      die("LiteLLM no arranco: strix-serve logs litellm");
  }
  free(before);
  free(after);
}

static void cmd_add(const char *m, const char *ctxarg) {
  char *ctx, *path, *u;
  int port;
  char url[64];
  if (!m || !*m) die_usage("add", "add <id> [contexto]");
  if (engine_is_halogen())
    die("con halogen solo hay un motor en la GPU; no se pueden levantar\n"
        "instancias extra. Vuelve a gufo con: strix-serve up --gufo");
  path = xasprintf("%s/%s", MODELS, m);
  if (!is_dir(path)) die("'%s' no esta instalado. Prueba: strix-serve install %s", m, m);
  free(path);
  if (strcmp(m, model()) == 0) die("'%s' ya es el modelo principal", m);
  if (is_extra(m)) die("'%s' ya esta levantado", m);
  if (ctxarg && *ctxarg) ctx = xasprintf("%ld", parse_ctx(ctxarg));
  else ctx = ctx_of(m);
  check_ctx(m, atol(ctx));
  set_ctx(m, atol(ctx));
  {
    char *p = xasprintf("%s %s\n", m, ctx);
    FILE *f = fopen(EXTRA, "a");
    if (!f) die("no puedo escribir %s", EXTRA);
    fputs(p, f);
    fclose(f);
    free(p);
  }
  reload();
  u = slug(m);
  port = port_of(m);
  printf("Cargando %s en una instancia nueva...\n", m);
  run("systemctl --user restart %s || true", u);
  snprintf(url, sizeof url, "http://127.0.0.1:%d/ready", port);
  if (!wait_url(url, 600)) {
    fprintf(stderr, "No cargo (memoria?). Ultimas lineas:\n");
    {
      char *jc = xasprintf("journalctl --user -u %s --no-pager -n 15 2>/dev/null | cut -c1-300 >&2", u);
      int rc = run("%s", jc);
      (void)rc;
      free(jc);
    }
    drop_extra(m);
    reload();
    exit(1);
  }
  printf("Activo: %s  (en LiteLLM/chat como 'gufo/%s'; directo en http://127.0.0.1:%d/v1)\n",
         m, m, port);
  free(ctx);
  free(u);
}

static void cmd_remove(const char *m) {
  char **lines;
  int n = 0, i;
  if (!m || !*m) die_usage("remove", "remove <id>");
  if (!is_extra(m)) die("'%s' no es una instancia adicional (ver: strix-serve ps)", m);
  drop_extra(m);
  reload();
  /* los puertos se reasignan: reiniciar las que quedan */
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    char *sp = strchr(lines[i], ' '), *u;
    if (sp) *sp = 0;
    u = slug(lines[i]);
    run("systemctl --user restart %s", u);
    free(u);
  }
  free_lines(lines, n);
  printf("Detenido: %s\n", m);
}

/* ---------------------------------------------------------------- gufo modalities */

static const char *GUFO_MODALITIES[] = {
  "llm", "embedding", "rerank", "asr", "tts", "image", "video", "decision", NULL
};

static void cmd_gufo_modality(int argc, char **argv) {
  if (argc < 1) {
    printf("Uso: strix-serve modalities <list|start|stop|status> [modalidad] [modelo]\n\n");
    printf("Modalidades disponibles:\n");
    printf("  llm         - Chat completions, responses, messages\n");
    printf("  embedding   - Embeddings (/v1/embeddings)\n");
    printf("  rerank      - Reranking (/v1/rerank)\n");
    printf("  asr         - Speech recognition (/v1/audio/transcriptions)\n");
    printf("  tts         - Text-to-speech (/v1/audio/speech)\n");
    printf("  image       - Image generation (/v1/images/generations)\n");
    printf("  video       - Video generation (/v1/videos)\n");
    printf("  decision    - Decision models (/v1/systemone)\n\n");
    printf("Ejemplos:\n");
    printf("  strix-serve modalities list\n");
    printf("  strix-serve modalities start image qwen-image-2.1\n");
    printf("  strix-serve modalities stop tts\n");
    printf("  strix-serve modalities status\n");
    return;
  }
  
  const char *action = argv[0];
  
  if (!strcmp(action, "list")) {
    printf("Modalidades de Gufo:\n");
    for (int i = 0; GUFO_MODALITIES[i]; i++) {
      printf("  %s\n", GUFO_MODALITIES[i]);
    }
    return;
  }
  
  if (!strcmp(action, "start")) {
    if (argc < 2) die_usage("modalities start", "<modalidad> [modelo]");
    const char *modality = argv[1];
    const char *model_name = argc > 2 ? argv[2] : NULL;
    
    /* Verificar que la modalidad sea válida */
    int valid = 0;
    for (int i = 0; GUFO_MODALITIES[i]; i++) {
      if (!strcmp(modality, GUFO_MODALITIES[i])) {
        valid = 1;
        break;
      }
    }
    if (!valid) die("modalidad desconocida: %s (usa: strix-serve modalities list)", modality);
    
    /* Solo funciona con Gufo */
    if (engine_is_halogen()) {
      die("Las modalidades de Gufo solo funcionan con el motor Gufo.\n"
          "Cambia a Gufo con: strix-serve up --gufo");
    }
    
    printf("Iniciando modalidad '%s'...\n", modality);
    if (model_name) {
      printf("Modelo: %s\n", model_name);
    }
    
    /* TODO: Implementar inicio real de la modalidad */
    printf("Funcionalidad en desarrollo. Por ahora usa directamente:\n");
    printf("  gufo serve %s --model <modelo> --port <puerto>\n", modality);
    return;
  }
  
  if (!strcmp(action, "stop")) {
    if (argc < 2) die_usage("modalities stop", "<modalidad>");
    const char *modality = argv[1];
    printf("Deteniendo modalidad '%s'...\n", modality);
    /* TODO: Implementar parada real */
    return;
  }
  
  if (!strcmp(action, "status")) {
    printf("Estado de las modalidades:\n");
    /* TODO: Implementar estado real */
    printf("  (funcionalidad en desarrollo)\n");
    return;
  }
  
  die("acción desconocida: %s (usa: list, start, stop, status)", action);
}

/* saca la URL trycloudflare de una linea de registro; NULL si no la tiene.
 * (evita filtrar con grep: se recorre el texto y se valida el dominio) */
static char *extract_tunnel_url(const char *line) {
  const char *p = line;
  while ((p = strstr(p, "https://")) != NULL) {
    const char *start = p;
    p += 8;
    while (isalnum((unsigned char)*p) || *p == '-') p++;
    if (strncasecmp(p, ".trycloudflare.com", 18) == 0) {
      size_t len = (size_t)((p + 18) - start);
      char *url = malloc(len + 1);
      if (!url) die("memoria agotada");
      memcpy(url, start, len);
      url[len] = 0;
      return url;
    }
  }
  return NULL;
}

static void cmd_share(const char *what) {
  const char *name = "stack-webui";
  int inner = 8080;
  char *token;
  int api = what && strcmp(what, "api") == 0;
  if (!comp_on("tunnel"))
    die("el tunel esta apagado: strix-serve component tunnel on");
  if (!api && (!chat_on() || !comp_on("webui"))) {
    /* con el chat apagado, `share` sin destino publica la API por defecto */
    printf("El chat esta apagado; publico la API (LiteLLM) en su lugar.\n");
    api = 1;
  }
  if (api && !comp_on("litellm"))
    die("LiteLLM esta apagado: strix-serve component litellm on");
  if (api) {
    name = "stack-litellm";
    inner = 4000;
  } else {
    char *cmd = xasprintf("curl -sf -m 5 http://127.0.0.1:3000/api/config");
    FILE *f = popen(cmd, "r");
    Buf cfg;
    if (!f) die("el chat no esta arriba: strix-serve up");
    buf_init(&cfg);
    {
      char chunk[512];
      size_t r;
      while ((r = fread(chunk, 1, sizeof chunk, f)) > 0)
        buf_add(&cfg, "%.*s", (int)r, chunk);
    }
    pclose(f);
    free(cmd);
    if (cfg.s && contains(cfg.s, "\"onboarding\":true"))
      die("primero abre http://127.0.0.1:3000 y crea tu cuenta de administrador. "
          "Si compartes antes, un extrano podria quedarse con ella.");
    free(cfg.s);
  }
  run("podman rm -f stack-tunnel >/dev/null 2>&1 || true");
  token = envval("TUNNEL_TOKEN");
  if (*token) {
    run("TUNNEL_TOKEN='%s' podman run -d --name stack-tunnel --network stack "
        "-e TUNNEL_TOKEN '%s' tunnel --no-autoupdate run >/dev/null", token, CF_IMG);
    printf("Tunel con nombre activo. El destino (http://%s:%d) se configura en el panel de Cloudflare.\n",
           name, inner);
    free(token);
    return;
  }
  free(token);
  {
    char *cmd = xasprintf(
      "podman run -d --name stack-tunnel --network stack '%s' "
      "tunnel --no-autoupdate --url http://%s:%d >/dev/null", CF_IMG, name, inner);
    run("%s", cmd);
    free(cmd);
  }
  {
    char *url = NULL;
    int i;
    for (i = 0; i < 30 && !url; i++) {
      FILE *f = popen("podman logs stack-tunnel 2>&1", "r");
      char buf[512];
      if (f) {
        while (!url && fgets(buf, sizeof buf, f))
          url = extract_tunnel_url(buf);
        pclose(f);
      }
      if (!url) sleep_s(2);
    }
    if (!url) die("no llego la URL: podman logs stack-tunnel");
    printf("Publico en Internet: %s\n", url);
    printf("Para cortarlo: strix-serve unshare\n");
    free(url);
  }
}

static void cmd_down(void) {
  char **lines;
  int n = 0, i;
  run("podman rm -f stack-tunnel >/dev/null 2>&1 || true");
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    char *sp = strchr(lines[i], ' '), *u;
    if (sp) *sp = 0;
    u = slug(lines[i]);
    run("systemctl --user stop %s >/dev/null 2>&1 || true", u);
    free(u);
  }
  free_lines(lines, n);
  systemctl_units("stop", 1, 1);
  printf("Detenido.\n");
  list_running();
}

/* URL del tunel activo, leida de sus registros sin ejecutar el texto ni
 * esperar a que aparezca una URL nueva. Solo acepta trycloudflare.com. */
static char *current_tunnel_url(void) {
  FILE *f;
  char buf[512];
  char *url = NULL;
  if (!comp_on("tunnel")) return NULL;
  if (run("podman inspect -f '{{.State.Running}}' stack-tunnel 2>/dev/null | grep -qx true"))
    return NULL;
  f = popen("podman logs --tail 100 stack-tunnel 2>&1", "r");
  if (!f) return NULL;
  while (!url && fgets(buf, sizeof buf, f)) url = extract_tunnel_url(buf);
  pclose(f);
  return url;
}

static void cmd_status(void) {
  char *e = engine();
  char *tunnel_url;
  int halogen = engine_is_halogen();
  printf("Motor: %s%s | puerto %d | API http://127.0.0.1:%d/v1\n", e,
         halogen && npu_on() ? " (con NPU)" : "", bind_port(), bind_port());
  if (halogen) {
    char *m = halo_model();
    printf("Modelo halogen: %s (ctx %ld) | pesos en %s\n", m,
           atol(ctx_of("halogen")), halo_dir());
    free(m);
  }
  printf("Componentes: litellm %s | chat %s | db %s | tunnel %s\n",
         comp_on("litellm") ? "on" : "off",
         comp_on("webui") && chat_on() ? "on" : "off",
         comp_on("db") ? "on" : "off",
         comp_on("tunnel") ? "on" : "off");
  tunnel_url = current_tunnel_url();
  if (tunnel_url) printf("URL del tunel: %s\n", tunnel_url);
  else if (comp_on("tunnel"))
    printf("URL del tunel: no disponible (buscala con: strix-serve logs tunnel)\n");
  free(tunnel_url);
  free(e);
  run("podman ps --filter name=stack- --format 'table {{.Names}}\\t{{.Status}}\\t{{.Ports}}'");
  printf("\n");
  list_running();
}

static void cmd_logs(const char *which) {
  if (which && !strcmp(which, "halogen")) {
    if (run("journalctl --user -u stack-gufo.service -n 100 -f --no-pager"))
      die("no se pudo consultar el diario de stack-gufo");
    return;
  }
  /* el contenedor del motor se llama stack-gufo con los dos motores */
  char *name = !which || !*which
                   ? xstrdup("stack-gufo")
                   : xasprintf("stack-%s", which);
  run("podman logs -f --tail 100 '%s'", name);
  free(name);
}

static void list_halogen_models(void);
static void cmd_models_custom(int with_halogen);
static void cmd_models(int argc, char **argv);

static void cmd_models(int argc, char **argv) {
  /* como el script: gufo model list [args...]; `models halogen` lista solo
   * los checkpoints de halogen y `models gufo` omite esa seccion */
  int only = 0; /* 0 = ambos, 1 = solo gufo, 2 = solo halogen */
  char **args;
  int i, rc;
  if (argc > 0 && !strcmp(argv[0], "gufo")) only = 1;
  else if (argc > 0 && !strcmp(argv[0], "halogen")) only = 2;
  if (only == 2) { list_halogen_models(); return; }
  if (only == 1) { argc--; argv++; }
  args = calloc((size_t)argc + 3, sizeof *args);
  args[0] = (char *)"model";
  args[1] = (char *)"list";
  for (i = 0; i < argc; i++) args[i + 2] = argv[i];
  rc = gufo_cli(argc + 2, args);
  free(args);
  if (rc != 0) exit(rc);
  cmd_models_custom(only != 1);
}

/* halogen guarda sus checkpoints (.hgn y otros formatos) en su propio
 * directorio, que puede ser distinto del de gufo */
static void list_halogen_models(void) {
  static const char *suffixes[] = {
    ".hgn", ".gguf", ".safetensors", ".bin", ".pt", ".pth", NULL};
  char *hd = halo_dir();
  DIR *hdir = opendir(hd);
  struct dirent *e;
  printf("\nModelos de halogen (%s/):\n", hd);
  if (hdir) {
    while ((e = readdir(hdir)) != NULL) {
      char *child;
      struct stat st;
      const char *dot;
      int k, match = 0;
      if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
      child = xasprintf("%s/%s", hd, e->d_name);
      dot = strrchr(e->d_name, '.');
      for (k = 0; dot && suffixes[k]; k++)
        if (!strcasecmp(dot, suffixes[k])) { match = 1; break; }
      if (match && !lstat(child, &st) && S_ISREG(st.st_mode))
        printf("  %s  (%s)\n", e->d_name, du_str(child));
      free(child);
    }
    closedir(hdir);
  }
  free(hd);
}

static void cmd_models_custom(int with_halogen) {
  DIR *dir = opendir(MODELS);
  struct dirent *e;
  printf("\nModelos propios (descargados a mano en %s/<id>/):\n", MODELS);
  if (dir) {
    while ((e = readdir(dir)) != NULL) {
      static const char *skip_prefixes[] = {
        "blobs", "downloads", "embeddinggemma", "qwen3-asr", "qwen3-tts",
        "qwen3-reranker", "qwen-image", "minimax-h3", NULL};
      char *child;
      struct stat st;
      int skip = 0, k;
      if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
      child = xasprintf("%s/%s", MODELS, e->d_name);
      for (k = 0; skip_prefixes[k]; k++)
        if (has_prefix(e->d_name, skip_prefixes[k])) { skip = 1; break; }
      if (!skip && !lstat(child, &st) && S_ISDIR(st.st_mode) && !is_gufo_model(e->d_name))
        printf("  %s  (%s)\n", e->d_name, du_str(child));
      free(child);
    }
    closedir(dir);
  }
  if (with_halogen) list_halogen_models();
}

/* install: con gufo descarga del registro; con halogen prepara el modelo
 * (copia el checkpoint a su directorio o registra el repo para que el propio
 * servidor lo descargue en el primer up). Por defecto usa el motor activo;
 * --gufo/--halogen lo fuerzan. */
static void cmd_install(int argc, char **argv) {
  const char *args[3];
  const char *id = NULL;
  int halogen = engine_is_halogen(), i, rc;
  for (i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--halogen")) halogen = 1;
    else if (!strcmp(argv[i], "--gufo")) halogen = 0;
    else if (!id) id = argv[i];
    else die_usage("install", "install [--gufo|--halogen] <id>");
  }
  if (!id || !*id) die_usage("install", "install [--gufo|--halogen] <id>");
  if (halogen) {
    char *hd = halo_dir();
    const char *base = strrchr(id, '/');
    const char *name = base ? base + 1 : id;
    if (looks_like_file(id)) {
      char *dst = xasprintf("%s/%s", hd, name);
      if (!strchr(id, '/')) {
        /* solo un nombre: tiene que estar ya en el directorio de halogen */
        if (!file_exists(dst))
          die("no encuentro el checkpoint '%s' en %s", id, hd);
      } else if (strcmp(id, dst) != 0) {
        if (!file_exists(id))
          die("no encuentro el checkpoint '%s'", id);
        mkdir_p(hd);
        if (run("cp -f '%s' '%s'", id, dst) != 0)
          die("no puedo copiar %s a %s", id, dst);
        printf("Checkpoint copiado: %s\n", dst);
      }
      set_halo_model(name);
      printf("Activalo con: strix-serve up --halogen %s\n", name);
      free(dst);
    } else {
      /* repo de Hugging Face: los pesos los baja el servidor de halogen */
      set_halo_model(id);
      printf("Modelo de halogen: %s\n", id);
      printf("Los pesos se descargan en el primer arranque (~118 GiB):\n"
             "  strix-serve up --halogen\n");
    }
    free(hd);
    return;
  }
  args[0] = "model";
  args[1] = "install";
  args[2] = id;
  rc = gufo_cli(3, (char **)args);
  if (rc == 0) printf("Activalo con: strix-serve use %s\n", id);
  exit(rc);
}

void ss_rmtree(const char *path);

static void cmd_rm(const char *m) {
  char *path;
  if (!m || !*m) die_usage("rm", "rm <id>");
  {
    /* checkpoint de halogen: por motor activo o porque esta en su directorio */
    char *hd = halo_dir();
    char *cand = xasprintf("%s/%s", hd, m);
    struct stat st;
    if (engine_is_halogen() ||
        (!lstat(cand, &st) && S_ISREG(st.st_mode))) {
      char *act = halo_model();
      if (!strcmp(m, act)) die("es el modelo activo de halogen");
      if (!file_exists(cand)) die("'%s' no existe en %s", m, hd);
      unlink(cand);
      printf("Borrado: %s\n", cand);
      free(act);
      free(cand);
      free(hd);
      return;
    }
    free(cand);
    free(hd);
  }
  if (strcmp(m, model()) == 0) die("es el modelo activo");
  if (is_extra(m)) die("esta levantado: strix-serve remove %s", m);
  if (is_gufo_model(m)) {
    const char *args[3];
    args[0] = "model";
    args[1] = "remove";
    args[2] = m;
    exit(gufo_cli(3, (char **)args));
  }
  path = xasprintf("%s/%s", MODELS, m);
  if (!is_dir(path)) die("'%s' no existe", m);
  ss_rmtree(path);
  printf("Borrado: %s\n", m);
}

void ss_rmtree(const char *path) {
  DIR *d = opendir(path);
  struct dirent *e;
  if (!d) return;
  while ((e = readdir(d)) != NULL) {
    char *child;
    struct stat st;
    if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
    child = xasprintf("%s/%s", path, e->d_name);
    if (!lstat(child, &st)) {
      if (S_ISDIR(st.st_mode)) ss_rmtree(child);
      else unlink(child);
    }
    free(child);
  }
  closedir(d);
  rmdir(path);
}

static void cmd_keys(void) {
  char *content = read_file(ENV_FILE), *p;
  static const char *want[] = {"UI_USERNAME=", "UI_PASSWORD=", "LITELLM_MASTER_KEY=", NULL};
  int i;
  if (!content) die("falta %s", ENV_FILE);
  p = content;
  while (*p) {
    char *nl = strchr(p, '\n');
    size_t len = nl ? (size_t)(nl - p) : strlen(p);
    for (i = 0; want[i]; i++)
      if (has_prefix(p, want[i])) {
        printf("%.*s\n", (int)len, p);
        break;
      }
    if (!nl) break;
    p = nl + 1;
  }
  free(content);
}

static void cmd_autostart(const char *what) {
  char *path = xasprintf("%s/autostart", HERE);
  if (!what || !*what) die_usage("autostart", "autostart on|off");
  if (strcmp(what, "on") == 0) {
    FILE *f = fopen(path, "a");
    if (!f) die("no puedo crear %s", path);
    fclose(f);
  } else if (strcmp(what, "off") == 0) {
    unlink(path);
  } else {
    die("uso: strix-serve autostart on|off");
  }
  write_units();
  printf("Autoarranque: %s\n", what);
  free(path);
}

/* enciende o apaga el chat (Open WebUI) sin pasar por el menu de `up` */
static void cmd_chat(const char *what) {
  int on;
  if (!what || !*what) die_usage("chat", "chat on|off");
  if (strcmp(what, "on") == 0) on = 1;
  else if (strcmp(what, "off") == 0) on = 0;
  else die("uso: strix-serve chat on|off");
  if (!on) {
    run("systemctl --user stop stack-webui >/dev/null 2>&1 || true");
    run("systemctl --user disable stack-webui >/dev/null 2>&1 || true");
  }
  set_chat(on);
  write_units();
  if (on) {
    if (!comp_on("webui"))
      printf("El componente webui esta apagado: strix-serve component webui on\n");
    if (strcmp(state_of("stack-litellm"), "activo") == 0) {
      run("systemctl --user restart stack-webui");
      if (!wait_url("http://127.0.0.1:3000/health", 900))
        die("Open WebUI no arranco: strix-serve logs webui");
      printf("Chat activo: http://127.0.0.1:3000\n");
    } else {
      printf("Chat activado; se levantara con el proximo up.\n");
    }
  } else {
    printf("Chat desactivado: no se levanta con up ni con autostart.\n");
  }
}

/* enciende o apaga la publicacion en la red local (los puertos pasan de
 * 127.0.0.1 a 0.0.0.0 y viceversa). El enlace de los puertos se fija al
 * crear los contenedores, asi que reinicia los que esten corriendo. */
static void cmd_lan(const char *what) {
  char **lines;
  int n = 0, i, on, running = 0;
  if (!what || !*what) die_usage("lan", "on|off");
  if (!strcmp(what, "on")) on = 1;
  else if (!strcmp(what, "off")) on = 0;
  else die("uso: strix-serve lan on|off");
  set_lan(on);
  write_units();
  if (strcmp(state_of("stack-gufo"), "activo") == 0) {
    char *url;
    printf("Reiniciando stack-gufo (vuelve a cargar el modelo)...\n");
    restart_engine();
    url = ready_url();
    if (!wait_url(url, 600)) {
      free(url);
      die("el motor no arranco: strix-serve logs gufo");
    }
    free(url);
    running = 1;
  }
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    char *sp = strchr(lines[i], ' '), *id, *u;
    if (sp) *sp = 0;
    id = lines[i];
    u = slug(id);
    if (strcmp(state_of(u), "activo") == 0) {
      char url[64];
      printf("Reiniciando %s...\n", id);
      run("systemctl --user restart %s", u);
      snprintf(url, sizeof url, "http://127.0.0.1:%d/ready", port_of(id));
      if (!wait_url(url, 600))
        fprintf(stderr, "No volvio a arrancar %s; detalle: strix-serve logs %s\n",
                id, u);
      running = 1;
    }
    free(u);
  }
  free_lines(lines, n);
  if (strcmp(state_of("stack-litellm"), "activo") == 0) {
    printf("Reiniciando stack-litellm...\n");
    run("systemctl --user restart stack-litellm");
    if (!wait_url("http://127.0.0.1:4000/health/liveliness", 600))
      die("LiteLLM no arranco: strix-serve logs litellm");
    running = 1;
  }
  if (chat_on() && strcmp(state_of("stack-webui"), "activo") == 0) {
    printf("Reiniciando stack-webui...\n");
    run("systemctl --user restart stack-webui");
    if (!wait_url("http://127.0.0.1:3000/health", 900))
      die("Open WebUI no arranco: strix-serve logs webui");
    running = 1;
  }
  if (!running) {
    printf("No habia nada corriendo; se aplica en el proximo up.\n");
    return;
  }
  if (run("systemctl is-active --quiet firewalld") == 0)
    printf("Ojo: firewalld esta activo. Si desde otros equipos no conecta, "
           "abre los puertos:\n"
           "  sudo firewall-cmd --permanent --add-port=3000/tcp "
           "--add-port=4000/tcp --add-port=%d-%d/tcp\n"
           "  sudo firewall-cmd --reload\n",
           bind_port(), bind_port() + 19);
  if (on) {
    char *lip = lan_ip();
    if (!lip)
      printf("Red local activada, pero no encuentro la IP del host (strix-serve ps).\n");
    else if (chat_on())
      printf("Red local: chat http://%s:3000 | LiteLLM http://%s:4000/ui | "
             "modelos http://%s:%d/v1\n", lip, lip, lip, bind_port());
    else
      printf("Red local: LiteLLM http://%s:4000/ui | modelos http://%s:%d/v1\n",
             lip, lip, bind_port());
    free(lip);
  } else {
    printf("Los puertos vuelven a escuchar solo en 127.0.0.1.\n");
  }
}

/* ------------------------------------------------- componentes y perfiles */

static void cmd_component(int argc, char **argv) {
  int i, on, known;
  if (argc == 0) {
    printf("Componentes del stack:\n");
    for (i = 0; COMPONENTS[i]; i++)
      printf("  %-8s %s\n", COMPONENTS[i], comp_on(COMPONENTS[i]) ? "on" : "off");
    printf("  chat     %s (strix-serve chat on|off)\n", chat_on() ? "on" : "off");
    printf("  lan      %s (strix-serve lan on|off)\n", lan_on() ? "on" : "off");
    printf("Para encender/apagar: strix-serve component <nombre> <on|off>\n");
    return;
  }
  if (argc != 2)
    die("uso: strix-serve component <litellm|webui|db|tunnel> <on|off>");
  known = 0;
  for (i = 0; COMPONENTS[i]; i++)
    if (!strcmp(COMPONENTS[i], argv[0])) known = 1;
  if (!known) die("componente desconocido: %s (son litellm, webui, db, tunnel)", argv[0]);
  if (!strcmp(argv[1], "on")) on = 1;
  else if (!strcmp(argv[1], "off")) on = 0;
  else die("uso: strix-serve component <nombre> <on|off>");
  set_comp(argv[0], on);
  printf("%s: %s\n", argv[0], on ? "on" : "off");
  if (!on) {
    char *u = xasprintf("stack-%s", argv[0]);
    run("systemctl --user stop %s >/dev/null 2>&1 || true", u);
    run("systemctl --user disable %s >/dev/null 2>&1 || true", u);
    free(u);
  }
  write_units(); /* genera o quita las unidades y recarga systemd */
  if (!strcmp(argv[0], "webui") && on && !chat_on())
    printf("El chat esta apagado: enciendolo con strix-serve chat on.\n");
  if (!strcmp(argv[0], "webui") && on && !comp_on("litellm"))
    printf("Aviso: el chat necesita LiteLLM (component litellm on).\n");
  printf("Arrancalo con: strix-serve up (o systemctl --user start stack-%s)\n",
         argv[0]);
}

static void cmd_profiles(int argc, char **argv) {
  char **lines;
  int n = 0, i;
  Buf b;
  char *tmp;
  if (argc == 0 || !strcmp(argv[0], "list")) {
    lines = read_lines(PROFILEFILE, &n);
    if (!lines) {
      printf("No hay perfiles en %s.\n", PROFILEFILE);
      printf("Ejemplos:\n");
      printf("  strix-serve profiles add rapido gufo qwen4-35b-a3b-q4 32768\n");
      printf("  strix-serve profiles add flash halogen "
             "peonist-ai/halogen-qwen3.8-flash-next 262144\n");
      return;
    }
    printf("%-16s %-9s %-44s %-8s %-4s %s\n", "PERFIL", "MOTOR", "MODELO",
           "CTX", "NPU", "PUERTO");
    for (i = 0; i < n; i++) {
      char *line = xstrdup(lines[i]);
      char *name = strtok(line, " \t"), *eng = strtok(NULL, " \t");
      char *mod = strtok(NULL, " \t"), *ctx = strtok(NULL, " \t");
      char *npu = strtok(NULL, " \t"), *port = strtok(NULL, " \t");
      printf("%-16s %-9s %-44s %-8s %-4s %s\n",
             name ? name : "-", eng ? eng : "-", mod ? mod : "-",
             ctx ? ctx : "-", npu ? npu : "0", port ? port : "-");
      free(line);
    }
    free_lines(lines, n);
    printf("Uso: strix-serve up --profile <nombre>\n");
    return;
  }
  if (!strcmp(argv[0], "add")) {
    char *line;
    if (argc < 4)
      die("uso: strix-serve profiles add <nombre> <gufo|halogen> <modelo> "
          "[ctx] [npu] [puerto]");
    if (strcmp(argv[2], "gufo") && strcmp(argv[2], "halogen"))
      die("el motor debe ser gufo o halogen");
    line = xasprintf("%s %s %s %s %s %s\n", argv[1], argv[2], argv[3],
                     argc > 4 ? argv[4] : "-", argc > 5 ? argv[5] : "0",
                     argc > 6 ? argv[6] : "-");
    lines = read_lines(PROFILEFILE, &n);
    buf_init(&b);
    for (i = 0; i < n; i++) {
      size_t ln = strlen(argv[1]);
      if (strncmp(lines[i], argv[1], ln) == 0 &&
          (lines[i][ln] == 0 || lines[i][ln] == ' ' || lines[i][ln] == '\t'))
        continue; /* el nombre se sustituye */
      buf_add(&b, "%s\n", lines[i]);
    }
    free_lines(lines, n);
    buf_add(&b, "%s", line);
    tmp = xasprintf("%s.tmp", PROFILEFILE);
    write_file(tmp, b.s);
    rename(tmp, PROFILEFILE);
    free(tmp);
    free(line);
    free(b.s);
    printf("Perfil '%s' guardado en %s\n", argv[1], PROFILEFILE);
    return;
  }
  if (!strcmp(argv[0], "rm") || !strcmp(argv[0], "remove")) {
    if (argc != 2) die("uso: strix-serve profiles rm <nombre>");
    lines = read_lines(PROFILEFILE, &n);
    buf_init(&b);
    for (i = 0; i < n; i++) {
      size_t ln = strlen(argv[1]);
      if (strncmp(lines[i], argv[1], ln) == 0 &&
          (lines[i][ln] == 0 || lines[i][ln] == ' ' || lines[i][ln] == '\t'))
        continue;
      buf_add(&b, "%s\n", lines[i]);
    }
    free_lines(lines, n);
    tmp = xasprintf("%s.tmp", PROFILEFILE);
    write_file(tmp, b.s ? b.s : "");
    rename(tmp, PROFILEFILE);
    free(tmp);
    free(b.s);
    printf("Perfil '%s' borrado.\n", argv[1]);
    return;
  }
  die("uso: strix-serve profiles [list|add|rm]");
}

/* ------------------------------------------------------------------ doctor */

/* entero desde un fichero del sistema (0 si no se puede leer) */
static long long sysfs_ll(const char *path) {
  char *s = read_file(path);
  long long v = 0;
  if (!s) return 0;
  sscanf(s, "%lld", &v);
  free(s);
  return v;
}

static long long mem_available_kb(void) {
  char *s = read_file("/proc/meminfo"), *p;
  long long v = 0;
  if (!s) return 0;
  p = strstr(s, "MemAvailable:");
  if (p) sscanf(p + 13, "%lld", &v);
  free(s);
  return v;
}

/* carpeta del primer renderD* (card1 en Strix Halo) */
static void find_dri(char *out, size_t n) {
  DIR *d = opendir("/sys/class/drm");
  struct dirent *e;
  out[0] = 0;
  if (!d) return;
  while ((e = readdir(d))) {
    if (has_prefix(e->d_name, "renderD")) {
      snprintf(out, n, "/sys/class/drm/%s/device", e->d_name);
      break;
    }
  }
  closedir(d);
}

static int port_busy(int port) {
  struct sockaddr_in sa;
  int fd = socket(AF_INET, SOCK_STREAM, 0), yes = 1, busy;
  if (fd < 0) return 0;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
  memset(&sa, 0, sizeof sa);
  sa.sin_family = AF_INET;
  sa.sin_addr.s_addr = htonl(INADDR_ANY);
  sa.sin_port = htons((unsigned short)port);
  busy = bind(fd, (struct sockaddr *)&sa, sizeof sa) != 0;
  close(fd);
  return busy;
}

static long long dir_bytes(const char *path) {
  char cmd[4096];
  FILE *f;
  long long bytes = 0;
  snprintf(cmd, sizeof cmd, "du -sb '%s' 2>/dev/null", path);
  f = popen(cmd, "r");
  if (!f) return 0;
  if (fscanf(f, "%lld", &bytes) != 1) bytes = 0;
  pclose(f);
  return bytes;
}

static void chk(const char *tag, const char *fmt, ...) {
  va_list ap;
  printf("[%s] ", tag);
  va_start(ap, fmt);
  vprintf(fmt, ap);
  va_end(ap);
  putchar('\n');
}

/* cuanta memoria podra usar el modelo: RAM disponible + carve-out de VRAM */
static long long mem_capacity(void) {
  long long avail_kb = mem_available_kb(), vram = 0;
  char dri[512], p[512];
  find_dri(dri, sizeof dri);
  if (dri[0]) {
    snprintf(p, sizeof p, "%s/mem_info_vram_total", dri);
    vram = sysfs_ll(p);
  }
  return (avail_kb * 1024LL) + vram;
}

/* aviso (no fatal) si el modelo no cabe por lo que se ve */
static void warn_mem(long long need) {
  long long cap = mem_capacity();
  if (need <= 0 || cap <= 0) return;
  if (cap < need)
    chk("aviso",
        "el modelo ocupa ~%lld GiB y la memoria visible es ~%lld GiB; puede no caber",
        need >> 30, cap >> 30);
}

static void cmd_doctor(int argc, char **argv) {
  int i, errors = 0, halogen = engine_is_halogen(), npu = 0, explicit_gufo = 0;
  char dri[512], p[512], chunk[256];
  long long gtt_total = 0, gtt_used = 0, vram = 0, pages = 0, need = 0;
  char *cmdline;
  Buf groups;
  FILE *f;
  size_t r;

  for (i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--npu")) npu = 1;
    else if (!strcmp(argv[i], "--halogen")) halogen = 1;
    else if (!strcmp(argv[i], "--gufo")) { halogen = 0; explicit_gufo = 1; }
    else die("uso: strix-serve doctor [--npu] [--gufo|--halogen]");
  }
  /* la NPU es cosa de halogen: --npu sin --gufo revisa halogen */
  if (npu && !explicit_gufo) halogen = 1;
  if (halogen && npu_on()) npu = 1;

  printf("doctor de strix-serve: motor %s%s, puerto %d\n",
         halogen ? "halogen" : "gufo", npu ? " + NPU" : "", bind_port());

  if (access("/dev/kfd", R_OK | W_OK) == 0)
    chk("ok", "/dev/kfd accesible");
  else {
    chk("error", "/dev/kfd no accesible; ¿grupo render/video? ¿Strix Halo?");
    errors++;
  }

  buf_init(&groups);
  f = popen("id -nG 2>/dev/null", "r");
  if (f) {
    while ((r = fread(chunk, 1, sizeof chunk, f)) > 0)
      buf_add(&groups, "%.*s", (int)r, chunk);
    pclose(f);
  }
  if (groups.s && (contains(groups.s, "render") || contains(groups.s, "video")))
    chk("ok", "perteneces a los grupos de la GPU");
  else {
    chk("error", "no perteneces a render/video: "
                 "sudo usermod -aG render,video $USER (y vuelve a iniciar sesion)");
    errors++;
  }
  free(groups.s);

  find_dri(dri, sizeof dri);
  if (dri[0]) {
    snprintf(p, sizeof p, "%s/mem_info_gtt_total", dri);
    gtt_total = sysfs_ll(p);
    snprintf(p, sizeof p, "%s/mem_info_gtt_used", dri);
    gtt_used = sysfs_ll(p);
    snprintf(p, sizeof p, "%s/mem_info_vram_total", dri);
    vram = sysfs_ll(p);
    chk("ok", "GPU %s | GTT %lld MiB usados de %lld MiB | carve-out VRAM %lld GiB",
        dri, gtt_used >> 20, gtt_total >> 20, vram >> 30);
    if (gtt_total && gtt_used * 2 > gtt_total)
      chk("aviso", "el GTT esta a mas de la mitad; puede que quede memoria "
                   "retendida de un motor anterior (un reinicio la libera)");
  } else {
    chk("error", "no hay /dev/dri/renderD*");
    errors++;
  }

  {
    long long avail = mem_available_kb();
    if (avail)
      chk("ok", "RAM disponible ~%lld GiB", avail >> 20);
    else
      chk("aviso", "no leo MemAvailable");
  }

  cmdline = read_file("/proc/cmdline");
  if (cmdline) {
    char *t = strstr(cmdline, "ttm.pages_limit=");
    if (t && sscanf(t, "ttm.pages_limit=%lld", &pages) == 1)
      chk("ok", "limite TTM: %lld paginas (%.0f GiB)", pages,
          (double)pages * 4096 / (1024.0 * 1024 * 1024));
    else
      chk("aviso", "sin ttm.pages_limit en el cmdline (el limite es ~la mitad de la RAM)");
    if (strstr(cmdline, "iommu=off")) {
      chk("error", "iommu=off en el cmdline: la NPU no funciona");
      errors++;
    }
    free(cmdline);
  }

  /* modelo: tamaño y si cabe */
  if (halogen) {
    char *m = halo_model();
    struct stat st;
    if (looks_like_file(m)) {
      const char *base = strrchr(m, '/');
      char *cand = has_prefix(m, "/")
                       ? xstrdup(m)
                       : xasprintf("%s/%s", halo_dir(), base ? base + 1 : m);
      if (stat(cand, &st) == 0) {
        need = st.st_size;
        chk("ok", "checkpoint %s: %lld GiB", cand, need >> 30);
      } else {
        chk("aviso", "no encuentro '%s'; halogen lo descargara en %s", m,
            halo_dir());
        need = 118LL << 30;
      }
      free(cand);
    } else {
      chk("aviso", "halogen descargara ~118 GiB de %s en %s", m, halo_dir());
      need = 118LL << 30;
    }
    free(m);
  } else {
    char *m = model();
    char *dir = xasprintf("%s/%s", MODELS, m);
    if (is_dir(dir)) {
      need = dir_bytes(dir);
      if (need) chk("ok", "modelo %s: %lld GiB en %s", m, need >> 30, dir);
    } else {
      chk("error", "el modelo '%s' no esta en %s", m, MODELS);
      errors++;
    }
    free(dir);
    free(m);
  }
  if (need > 0) {
    long long cap = mem_capacity();
    if (halogen) {
      chk("aviso", "checkpoint/pesos estimados ~%lld GiB; RAM disponible ~%lld GiB, "
                   "carve-out VRAM ~%lld GiB. La suma no garantiza RAM fijable "
                   "ni espacio para KV; consulta el preflight de Halogen",
          need >> 30, mem_available_kb() >> 20, vram >> 30);
    } else if (cap >= need)
      chk("ok", "cabe: el modelo ocupa ~%lld GiB y la memoria visible es ~%lld GiB",
          need >> 30, cap >> 30);
    else {
      chk("error", "el modelo (~%lld GiB) no cabe en la memoria visible (~%lld GiB)",
          need >> 30, cap >> 30);
      errors++;
    }
  }

  if (npu) {
    if (access("/dev/accel/accel0", R_OK | W_OK) == 0)
      chk("ok", "/dev/accel/accel0 accesible");
    else {
      chk("error", "no hay /dev/accel/accel0 (¿modulo amdxdna? ¿firmware de la NPU?)");
      errors++;
    }
    {
      char *mods = read_file("/proc/modules");
      if (mods && contains(mods, "amdxdna"))
        chk("ok", "modulo amdxdna cargado");
      else {
        chk("error", "modulo amdxdna no cargado: sudo modprobe amdxdna");
        errors++;
      }
      free(mods);
    }
    if (run("systemctl is-active --quiet halogen-fabric-clock") == 0)
      chk("ok", "reloj de fabrica sostenido (halogen-fabric-clock)");
    else
      chk("aviso", "halogen rechazara la NPU si el reloj de fabrica no esta "
                   "sostenido: instala la unidad de deploy/host/ del repo o "
                   "ejecuta como root con -v /sys:/host/sys");
  }

  if (run("command -v podman >/dev/null 2>&1") == 0)
    chk("ok", "podman disponible");
  else {
    chk("error", "podman no esta en el PATH");
    errors++;
  }

  if (port_busy(bind_port())) {
    if (strcmp(state_of("stack-gufo"), "activo") == 0)
      chk("aviso", "el puerto %d lo ocupa stack-gufo (up lo reiniciara)",
          bind_port());
    else {
      chk("error", "el puerto %d esta ocupado; usa strix-serve up --port <otro>",
          bind_port());
      errors++;
    }
  } else {
    chk("ok", "puerto %d libre", bind_port());
  }

  {
    char *enf = read_file("/sys/fs/selinux/enforce");
    if (enf && *enf == '1') {
      Buf out;
      buf_init(&out);
      f = popen("getsebool container_use_devices 2>/dev/null", "r");
      if (f) {
        while ((r = fread(chunk, 1, sizeof chunk, f)) > 0)
          buf_add(&out, "%.*s", (int)r, chunk);
        pclose(f);
      }
      if (out.s && (contains(out.s, "-->  on") || contains(out.s, "--> on")))
        chk("ok", "SELinux con container_use_devices on");
      else {
        chk("error", "SELinux bloquea los dispositivos: "
                     "sudo setsebool -P container_use_devices true");
        errors++;
      }
      free(out.s);
    } else {
      chk("ok", "SELinux desactivado");
    }
    free(enf);
  }

  {
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
      if (rl.rlim_cur == RLIM_INFINITY)
        chk("ok", "memlock sin limite");
      else
        chk("aviso", "memlock limitado a %llu; los modelos grandes lo necesitan ilimitado",
            (unsigned long long)rl.rlim_cur);
    }
  }

  if (comp_on("litellm")) {
    char *body = NULL;
    int t;
    for (t = 0; t < 3 && !body; t++) {
      body = litellm_models();
      if (!body) sleep_s(2);
    }
    if (!body) {
      chk("aviso", "LiteLLM no responde en el 4000 (esta apagado o arrancando)");
    } else {
      char *pat = xasprintf("\"%s\"", api_model());
      int linked = contains(body, pat);
      chk(linked ? "ok" : "aviso",
          linked ? "LiteLLM enlazado con %s"
                 : "LiteLLM no lista %s (strix-serve up lo vuelve a enlazar)",
          api_model());
      free(pat);
      free(body);
    }
  }

  printf("\n%s\n", errors ? "hay problemas: revisa las lineas [error]"
                          : "todo en orden");
  if (errors) exit(1);
}

static void usage(void) {
  puts(
"strix-serve                     elegir modelos, contexto y chat (o: up all | <id>[:128k]...)\n"
"strix-serve up -c 64k <id>...   mismo contexto para todos\n"
"strix-serve up gufo|halogen     cambiar de motor con su ultimo modelo\n"
"strix-serve switch <perfil>     detener y arrancar con un perfil guardado\n"
"strix-serve up --halogen [repo_o_hgn]\n"
"                                usar halogen (Qwen3.8-Flash-Next en Strix Halo)\n"
"  opciones de up: --profile <n> --port <n> --npu --chat/--no-chat\n"
"                  --dry-run (imprime la unidad y no arranca nada)\n"
"                  --force|--yes (sin preguntar si hay que liberar la GPU)\n"
"strix-serve doctor [--npu]      comprobaciones: GPU, NPU, memoria, puerto\n"
"strix-serve component <n> <on|off>\n"
"                                litellm | webui | db | tunnel (stack opcional)\n"
"strix-serve profiles [list|add|rm]\n"
"                                perfiles de arranque (nombre motor modelo ...)\n"
"strix-serve modalities [list|start|stop|status] [modalidad] [modelo]\n"
"                                modalidades de gufo (llm, embedding, rerank, asr, tts, image, video, decision)\n"
"strix-serve chat on|off         encender/apagar el chat (Open WebUI)\n"
"strix-serve lan on|off          publicar en la red local o solo en localhost\n"
"strix-serve down | status | logs [gufo|halogen|litellm|webui|db|tunnel]\n"
"strix-serve status              muestra tambien la URL del tunel activo\n"
"strix-serve models [gufo|halogen] listar modelos (oficiales, propios y de halogen)\n"
"strix-serve install [--gufo|--halogen] <id>\n"
"                                descargar (gufo) o preparar (halogen) un modelo\n"
"strix-serve use <id>            cambiar el modelo principal (solo gufo)\n"
"strix-serve rm <id>             borrar un modelo de gufo o checkpoint de halogen\n"
"# Modelo propio (no viene de gufo model install):\n"
"#   copia su .gguf a ~/.strix-serve/engines/gufo/models/<id>/ y usalo con use|add <id>\n"
"strix-serve add <id> [contexto] levantar otro modelo a la vez\n"
"strix-serve remove <id>         detener una instancia adicional\n"
"strix-serve ps                  modelos elegidos y su estado\n"
"strix-serve metrics             tok/s, KV y drafter por instancia\n"
"strix-serve gufo <comando>      cualquier comando de gufo con GPU\n"
"#                                 (bench, eval, diagnose, chat, prompt,\n"
"#                                 transcribe, speak, decide, video,\n"
"#                                 extension, model clean...)\n"
"strix-serve share [api] | unshare  publicar / cortar (Cloudflare)\n"
"strix-serve keys                ver usuario y claves de LiteLLM\n"
"strix-serve autostart on|off    arrancar al iniciar sesion\n"
"strix-serve version             mostrar la version del binario\n"
"\n"
"Motores: gufo (GGUF, ghcr.io/gufo-org/toolboxes/gufo-runtime) por defecto, o\n"
"halogen (peonist-ai/halogen-flash-server, Qwen3.8-Flash-Next y derivados .hgn).\n"
"Los dos comparten la GPU: solo puede haber uno a la vez. `up` sin modelo repite\n"
"el motor que estaba; `up <modelo>` vuelve a gufo.\n"
"\n"
"Binario Cosmopolitan (build-once, run-anywhere): el mismo archivo corre en\n"
"Linux, Windows y macOS. Fuente: strix-serve.c; compilar con cosmocc.");
}

int main(int argc, char **argv) {
  const char *cmd = argc > 1 ? argv[1] : "help";
  const char *home = getenv("HOME"), *env;
  char *gmodels, *hmodels;

  if (!strcmp(cmd, "version") || !strcmp(cmd, "--version") || !strcmp(cmd, "-V")) {
    printf("strix-serve %s\n", STRIX_SERVE_VERSION);
    return 0;
  }
  if (!home) die("HOME no esta definido");
  /* Todo vive en una carpeta del home: STRIX_SERVE_HOME o ~/.strix-serve.
   * Ahi dentro: bin/ (el binario), state/ (estado y secretos) y
   * engines/<gufo|halogen>/ (modelos y configuracion de cada motor). */
  env = getenv("STRIX_SERVE_HOME");
  if (!env || !*env) env = getenv("STRIX_SERVE_DIR"); /* nombre anterior */
  ROOT = env && *env ? xstrdup(env) : xasprintf("%s/.strix-serve", home);
  GUFO_DIR = xasprintf("%s/engines/gufo", ROOT);
  HALO_DIR = xasprintf("%s/engines/halogen", ROOT);
  HERE = xasprintf("%s/state", ROOT);
  gmodels = xasprintf("%s/models", GUFO_DIR);
  hmodels = xasprintf("%s/models", HALO_DIR);
  mkdir_p(ROOT);
  mkdir_p(HERE);
  mkdir_p(GUFO_DIR);
  mkdir_p(HALO_DIR);
  mkdir_p(gmodels);
  mkdir_p(hmodels);

  ENV_FILE = xasprintf("%s/.env", HERE);
  STATE = xasprintf("%s/model", HERE);
  EXTRA = xasprintf("%s/extra", HERE);
  CTXFILE = xasprintf("%s/contexts", HERE);
  CHATFILE = xasprintf("%s/chat", HERE);
  LANFILE = xasprintf("%s/lan", HERE);
  ENGINEFILE = xasprintf("%s/engine", HERE);
  HALOMODEL = xasprintf("%s/halo-model", HERE);
  COMPS = xasprintf("%s/components", HERE);
  NPUFILE = xasprintf("%s/npu", HERE);
  PROFILEFILE = xasprintf("%s/profiles", HERE);
  SERVEDFILE = xasprintf("%s/served", HERE);
  PORTFILE = xasprintf("%s/port", HERE);
  {
    const char *gm = getenv("GUFO_MODELS");
    MODELS = gm && *gm ? xstrdup(gm) : gmodels;
    UNITS = xasprintf("%s/.config/containers/systemd", home);
  }

  if (!strcmp(cmd, "up")) cmd_up(argc - 2, argv + 2);
  else if (!strcmp(cmd, "switch")) cmd_switch(argc - 2, argv + 2);
  else if (!strcmp(cmd, "down")) cmd_down();
  else if (!strcmp(cmd, "status")) cmd_status();
  else if (!strcmp(cmd, "ps")) list_running();
  else if (!strcmp(cmd, "metrics")) cmd_metrics();
  else if (!strcmp(cmd, "doctor")) cmd_doctor(argc - 2, argv + 2);
  else if (!strcmp(cmd, "component") || !strcmp(cmd, "components"))
    cmd_component(argc - 2, argv + 2);
  else if (!strcmp(cmd, "profile") || !strcmp(cmd, "profiles"))
    cmd_profiles(argc - 2, argv + 2);
  else if (!strcmp(cmd, "gufo") || !strcmp(cmd, "modalities"))
    cmd_gufo_modality(argc - 2, argv + 2);
  else if (!strcmp(cmd, "gufo")) cmd_gufo(argc - 2, argv + 2);
  else if (!strcmp(cmd, "add")) cmd_add(argc > 2 ? argv[2] : NULL, argc > 3 ? argv[3] : NULL);
  else if (!strcmp(cmd, "remove")) cmd_remove(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "logs")) cmd_logs(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "models")) { cmd_models(argc - 2, argv + 2); }
  else if (!strcmp(cmd, "install")) cmd_install(argc - 2, argv + 2);
  else if (!strcmp(cmd, "use")) cmd_use(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "rm")) cmd_rm(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "share")) cmd_share(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "unshare")) {
    run("podman rm -f stack-tunnel >/dev/null 2>&1 || true");
    printf("Ya no es publico.\n");
  } else if (!strcmp(cmd, "keys")) cmd_keys();
  else if (!strcmp(cmd, "autostart")) cmd_autostart(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "chat")) cmd_chat(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "lan")) cmd_lan(argc > 2 ? argv[2] : NULL);
  else usage();
  return 0;
}
