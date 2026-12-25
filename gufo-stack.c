/*
 * gufo-stack: stack local de IA en un solo archivo.
 *
 * Gufo (motor, GPU) -> LiteLLM (API y claves) -> Open WebUI (chat) + red local
 * y Cloudflare para compartir.
 * Puerto en C del script `stack` (bash), compilado con Cosmopolitan Libc
 * (https://github.com/jart/cosmopolitan) para que sea un unico binario
 * "build-once, run-anywhere": funciona en Linux, Windows y macOS sin
 * dependencias. Solo necesita podman, systemctl y curl en la maquina.
 *
 * Compilar:  make release   (o: cosmocc -O2 -o gufo-stack.exe gufo-stack.c)
 * Correr:    ./gufo-stack.exe help
 */

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static const char *EXTDIR; /* extensiones de gufo instaladas */
static const char *HERE, *ENV_FILE, *STATE, *MODELS, *UNITS, *EXTRA, *CTXFILE,
                 *CHATFILE, *LANFILE;
static const char *GUFO_IMG = "ghcr.io/gufo-org/toolboxes/gufo-runtime:latest";
static const char *LITELLM_IMG = "ghcr.io/berriai/litellm:main-stable";
static const char *WEBUI_IMG = "ghcr.io/open-webui/open-webui:main";
static const char *DB_IMG = "docker.io/library/postgres:17-alpine";
static const char *CF_IMG = "docker.io/cloudflare/cloudflared:latest";
static const char *current_modality = NULL; /* modalidad actual para gufo serve */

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
  fprintf(stderr, "Error: falta el argumento\nuso: gufo-stack %s %s\n", cmd, uso);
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

/* `s` como una sola palabra de sh, con sus comillas. Todo lo que venga de fuera
 * (argumentos, rutas, entorno) entra en una orden solo a traves de esto. No se
 * libera: el proceso dura lo que la orden. */
static char *shq(const char *s) {
  char *out = malloc(4 * strlen(s) + 3), *p = out;
  if (!out) die("memoria agotada");
  *p++ = '\'';
  for (; *s; s++) {
    if (*s == '\'') {
      memcpy(p, "'\\''", 4);
      p += 4;
    } else {
      *p++ = *s;
    }
  }
  *p++ = '\'';
  *p = 0;
  return out;
}

/* ejecuta un comando; devuelve su codigo de salida (-1 si no pudo) */
static int run(const char *fmt, ...) {
  char *cmd = NULL;
  va_list ap;
  va_start(ap, fmt);
  /* sin tope: una orden cortada a medias haria otra cosa */
  if (vasprintf(&cmd, fmt, ap) < 0) die("memoria agotada");
  va_end(ap);
  int rc = system(cmd);
  free(cmd);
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
      port = 8080 + i + 1;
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
              "-e GUFO_MODELS_DIR=/models -e GUFO_EXTENSIONS_DIR=/extensions "
              "-v %s -v %s %s gufo",
          isatty(1) ? "-t " : "", shq(xasprintf("%s:/models:z", MODELS)),
          shq(xasprintf("%s:/extensions:z", EXTDIR)), shq(GUFO_IMG));
  for (i = 0; i < argc; i++)
    buf_add(&b, " %s", shq(argv[i]));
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

/* gufo-stack gufo <args...>: cualquier comando de gufo (bench, eval,
 * diagnose, chat, prompt, model clean, extension...) con acceso a la GPU.
 * Los dispositivos son los mismos que usan las units del stack. */
static void cmd_gufo(int argc, char **argv) {
  Buf b;
  int i, rc;
  buf_init(&b);
  buf_add(&b, "podman run --rm -i %s--device /dev/kfd --device /dev/dri "
              "--group-add keep-groups --ulimit memlock=-1:-1 "
              "--userns=keep-id:uid=1000,gid=1000 "
              "-e GUFO_MODELS_DIR=/models -e GUFO_EXTENSIONS_DIR=/extensions "
              "-v %s -v %s",
          isatty(1) ? "-t " : "", shq(xasprintf("%s:/models:z", MODELS)),
          shq(xasprintf("%s:/extensions:z", EXTDIR)));
  /* `extension install <carpeta>`: la carpeta local se monta dentro del
   * contenedor y se pasa la ruta de dentro (el contenedor no ve el host). */
  if (argc >= 3 && !strcmp(argv[0], "extension") && !strcmp(argv[1], "install")) {
    char *real = realpath(argv[2], NULL);
    struct stat st;
    if (real && !stat(real, &st) && S_ISDIR(st.st_mode)) {
      const char *base = strrchr(real, '/');
      base = base ? base + 1 : real;
      buf_add(&b, " -v %s",
              shq(xasprintf("%s:/ext-src/%s:z", real, base)));
      argv[2] = xasprintf("/ext-src/%s", base);
    }
    free(real);
  }
  buf_add(&b, " %s gufo", shq(GUFO_IMG));
  for (i = 0; i < argc; i++)
    buf_add(&b, " %s", shq(argv[i]));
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
  double v = (double)dir_size(path);
  const char *u;
  int k = 0;
  static const char *units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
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
    char *child = xasprintf("%s/%s", MODELS, e->d_name);
    struct stat st;
    int skip = 0, i;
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

/* genera la unidad de una instancia de Gufo; names es NULL-terminado */
static void gufo_unit(const char *m, const char *unit, int port, long ctx,
                      const char *const *names) {
  char *dir = xasprintf("%s/%s", MODELS, m);
  char *w = weights_of(m);
  char *draft = NULL, *mm = NULL, *ap;
  const char *crb = getenv("CACHE_RAM_BYTES");
  const char *nodraft = getenv("NO_DRAFT");
  char *path = xasprintf("%s/%s.container", UNITS, unit);
  Buf b, args;
  int i, n = 0, has_extras = 0, has_auto;
  if (!is_dir(dir)) die("el modelo '%s' no existe en %s", m, MODELS);
  while (names && names[n]) n++;
  if (n == 0) die("gufo_unit sin nombres");
  if (!crb || !*crb) crb = "4294967296";
  {
    char **lines;
    int cnt = 0;
    lines = read_lines(EXTRA, &cnt);
    free_lines(lines, cnt);
    has_extras = cnt > 0;
  }
  buf_init(&args);
  buf_add(&args, "gufo serve --host 0.0.0.0 --port 8080 %s --model %s --context %ld", 
          current_modality ? current_modality : "llm", w, ctx);
  for (i = 0; i < n; i++)
    buf_add(&args, " --served-model-name %s", names[i]);
  /* con varias instancias, limitar la cache en RAM de cada una */
  if (has_extras) buf_add(&args, " --cache-ram-bytes %s", crb);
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
    "Environment=GUFO_EXTENSIONS_DIR=/extensions\n"
    "Volume=%s:/models:z\n"
    "Volume=%s:/extensions:z\n"
    "Exec=%s\n"
    "[Service]\n"
    "Restart=on-failure\n"
    "RestartSec=10\n"
    "TimeoutStartSec=600\n",
    m, unit, GUFO_IMG, bind_host(), port, MODELS, EXTDIR, args.s);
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
  free(args.s);
  free(b.s);
}

static void litellm_entry(Buf *b, const char *nombre, const char *contenedor) {
  buf_add(b,
    "  - model_name: gufo/%s\n"
    "    litellm_params:\n"
    "      model: openai/gufo/%s\n"
    "      api_base: http://%s:8080/v1\n"
    "      api_key: none\n",
    nombre, nombre, contenedor);
}

static void litellm_config(void) {
  char *m = model();
  char **lines;
  int n = 0, i;
  Buf b;
  buf_init(&b);
  buf_add(&b,
    "# Generado por gufo-stack: un modelo gufo/<id> por cada instancia levantada.\n"
    "# Modelos externos (OpenAI, etc.) se agregan desde la UI de LiteLLM.\n"
    "model_list:\n");
  litellm_entry(&b, m, "stack-gufo");
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    char *line = lines[i], *sp = strchr(line, ' '), *id;
    if (sp) *sp = 0;
    id = line;
    litellm_entry(&b, id, slug(id));
  }
  free_lines(lines, n);
  buf_add(&b, "general_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n");
  {
    char *p = xasprintf("%s/litellm.yaml", HERE);
    write_file(p, b.s);
    free(p);
  }
  free(m);
  free(b.s);
}

static void filter_env(const char *outfile, const char *const *prefixes) {
  char *content = read_file(ENV_FILE), *p;
  Buf b;
  int i;
  if (!content) die("falta %s", ENV_FILE);
  buf_init(&b);
  p = content;
  while (*p) {
    char *nl = strchr(p, '\n');
    size_t len = nl ? (size_t)(nl - p) : strlen(p);
    int keep = 0;
    for (i = 0; prefixes[i] && !keep; i++)
      if (has_prefix(p, prefixes[i])) keep = 1;
    if (keep) buf_add(&b, "%.*s\n", (int)len, p);
    if (!nl) break;
    p = nl + 1;
  }
  free(content);
  write_file_priv(outfile, b.s);
  free(b.s);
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
  mkdir_p(EXTDIR);
  /* cada servicio recibe solo sus variables (Open WebUI no ve la base de LiteLLM) */
  filter_env(db_env, db_pfx);
  filter_env(ll_env, ll_pfx);
  filter_env(web_env, web_pfx);
  litellm_config();
  path = xasprintf("%s/stack.network", UNITS);
  write_file(path, "[Network]\nNetworkName=stack\n");
  free(path);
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
  ap = xasprintf("%s/autostart", HERE);
  has_auto = file_exists(ap);
  free(ap);
  path = xasprintf("%s/stack-litellm.container", UNITS);
  buf_init(&b);
  buf_add(&b,
    "[Unit]\n"
    "Requires=stack-db.service\n"
    "After=stack-db.service\n"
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
    LITELLM_IMG, ll_env, HERE, bind_host(),
    has_auto ? "[Install]\nWantedBy=default.target" : "");
  write_file(path, b.s);
  free(b.s);
  free(path);
  if (chat_on()) {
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
  {
    char *m = model();
    char *ctx = ctx_of(m);
    char *g1 = xasprintf("gufo/%s", m);
    const char *gn[3];
    gn[0] = g1;
    gn[1] = "local";
    gn[2] = NULL;
    gufo_unit(m, "stack-gufo", 8080, atol(ctx), gn);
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
  run("systemctl --user daemon-reload");
  free(db_env);
  free(ll_env);
  free(web_env);
}

static int wait_url(const char *url, int segundos) {
  int i;
  char cmd[1024];
  snprintf(cmd, sizeof cmd, "curl -sf -m 3 %s >/dev/null 2>&1", shq(url));
  for (i = 0; i < segundos; i += 3) {
    if (run("%s", cmd) == 0) return 1;
    sleep_s(3);
  }
  return 0;
}

static char *state_of(const char *container) { /* activo | detenido */
  char *cmd = xasprintf(
    "podman ps --format '{{.Names}}' 2>/dev/null | grep -qx %s",
    shq(container));
  int rc = run("%s", cmd);
  free(cmd);
  return xstrdup(rc == 0 ? "activo" : "detenido");
}

static void list_running(void) {
  char *m = model();
  char *ctx = ctx_of(m);
  char *lip = lan_on() ? lan_ip() : NULL;
  char **lines;
  int n = 0, i;
  printf("%-28s %-9s %-9s %-24s %s\n", "MODELO", "ESTADO", "CONTEXTO",
         "LOCAL", "RED LOCAL");
  printf("%-28s %-9s %-9s %-24s %s\n", m, state_of("stack-gufo"), ctx,
         "http://127.0.0.1:8080/v1", lan_cell(lip, 8080));
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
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

static void check_linked(void) {
  char *key = envval("LITELLM_MASTER_KEY");
  char *m = model();
  char **lines;
  int n = 0, i;
  char *cmd = xasprintf(
    "curl -sf -m 15 -H %s http://127.0.0.1:4000/v1/models",
    shq(xasprintf("Authorization: Bearer %s", key)));
  FILE *f = popen(cmd, "r");
  Buf got;
  if (!f) die("no pude consultar LiteLLM");
  buf_init(&got);
  {
    char chunk[512];
    size_t r;
    while ((r = fread(chunk, 1, sizeof chunk, f)) > 0)
      buf_add(&got, "%.*s", (int)r, chunk);
  }
  pclose(f);
  free(cmd);
  if (!got.s || got.n == 0) die("no pude consultar LiteLLM");
  {
    char *pat = xasprintf("\"gufo/%s\"", m);
    if (contains(got.s, pat)) printf("  enlazado en LiteLLM: gufo/%s\n", m);
    else printf("  FALTA en LiteLLM: gufo/%s\n", m);
    free(pat);
  }
  lines = read_lines(EXTRA, &n);
  for (i = 0; i < n; i++) {
    char *line = lines[i], *sp = strchr(line, ' '), *id, *pat;
    if (sp) *sp = 0;
    id = line;
    pat = xasprintf("\"gufo/%s\"", id);
    if (contains(got.s, pat)) printf("  enlazado en LiteLLM: gufo/%s\n", id);
    else printf("  FALTA en LiteLLM: gufo/%s\n", id);
    free(pat);
  }
  free_lines(lines, n);
  free(got.s);
  free(key);
  free(m);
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
  char *m = model();
  char **lines;
  int n = 0, i;
  printf("%-26s %7s %7s %9s %7s %6s %4s\n",
         "MODELO", "GEN", "MEDIA", "PROMPT", "DRAFT", "KV", "PET");
  metrics_row(m, "stack-gufo", 8080);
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

static void cmd_up(int argc, char **argv) {
  char **list;
  int nlist = 0, i, j, ask = 0, failed = 0, start = 0, want_chat = 1;
  long c = 0;
  Sel *sel = NULL;
  int nsel = 0;
  char ans[4096];
  char *m;
  const char *modality = NULL;

  /* Parsear opciones de modalidad al inicio */
  for (i = 0; i < argc; i++) {
    const char *a = argv[i];
    if (!strcmp(a, "--llm") || !strcmp(a, "--image") || 
        !strcmp(a, "--audio") || !strcmp(a, "--video") ||
        !strcmp(a, "--embedding") || !strcmp(a, "--rerank") ||
        !strcmp(a, "--decision") || !strcmp(a, "--tts") ||
        !strcmp(a, "--asr")) {
      modality = a + 2; /* saltar "--" */
      /* Remover esta opción de los argumentos */
      memmove(argv + i, argv + i + 1, (size_t)(argc - i - 1) * sizeof *argv);
      argc--;
      i--;
    }
  }

  if (argc >= 1 && strcmp(argv[0], "-c") == 0) {
    if (argc < 2) die("falta el contexto despues de -c");
    c = parse_ctx(argv[1]);
    start = 2;
  }
  list = installed(&nlist);
  if (nlist == 0) {
    fprintf(stderr,
      "No tienes ningun modelo instalado. Anade primero alguno:\n"
      "  gufo-stack models                        # ver disponibles\n"
      "  gufo-stack install qwen4-35b-a3b-q4      # descargar uno\n");
    exit(1);
  }
  if (start >= argc) { /* menu interactivo */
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
  } else if (argc - start == 1 &&
             (strcmp(argv[start], "a") == 0 || strcmp(argv[start], "all") == 0 ||
              strcmp(argv[start], "todos") == 0)) {
    sel = calloc((size_t)nlist, sizeof *sel);
    for (i = 0; i < nlist; i++) sel[i].id = xstrdup(list[i]);
    nsel = nlist;
  } else {
    for (i = start; i < argc; i++) {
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
        if (!ok) die("'%s' no esta instalado. Prueba: gufo-stack install %s", tok, tok);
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

  /* el chat (Open WebUI) es opcional: el menu pregunta y lo recuerda;
   * sin menu (up all, up <id>...) se respeta lo guardado en `chat` */
  if (ask) {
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
  
  /* Establecer la modalidad actual antes de generar las unidades */
  current_modality = modality;
  write_units();
  current_modality = NULL; /* limpiar después de usar */
  {
    Buf b;
    buf_init(&b);
    for (i = 0; i < nsel; i++) buf_add(&b, "%s%s", i ? " " : "", sel[i].id);
    printf("Levantando: %s (la primera vez tarda varios minutos)...\n", b.s);
    free(b.s);
  }
  {
    /* si la unit del chat no existe, systemd aborta la cola entera: fuera */
    char *wu = xasprintf("%s/stack-webui.container", UNITS);
    int has_web = file_exists(wu);
    free(wu);
    run("systemctl --user restart stack-db stack-gufo stack-litellm%s",
        (want_chat && has_web) ? " stack-webui" : "");
  }
  if (!wait_url("http://127.0.0.1:8080/ready", 600))
    die("Gufo no arranco: gufo-stack logs gufo");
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
    run("systemctl --user restart stack-litellm");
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
  if (!wait_url("http://127.0.0.1:4000/health/liveliness", 600))
    die("LiteLLM no arranco: gufo-stack logs litellm");
  if (want_chat && !wait_url("http://127.0.0.1:3000/health", 900))
    die("Open WebUI no arranco: gufo-stack logs webui");
  check_linked();
  printf("Listo.\n");
  list_running();
  if (want_chat)
    printf("Chat http://127.0.0.1:3000 | LiteLLM http://127.0.0.1:4000/ui (claves: gufo-stack keys)\n");
  else
    printf("LiteLLM http://127.0.0.1:4000/ui (claves: gufo-stack keys); "
           "chat apagado (gufo-stack chat on)\n");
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

static void cmd_use(const char *m) {
  char *old, *path;
  if (!m || !*m) die_usage("use", "use <id>");
  path = xasprintf("%s/%s", MODELS, m);
  if (!is_dir(path)) die("'%s' no esta instalado. Prueba: gufo-stack install %s", m, m);
  free(path);
  old = model();
  if (is_extra(m)) drop_extra(m);
  {
    char *p = xasprintf("%s\n", m);
    write_file(STATE, p);
    free(p);
  }
  write_units();
  run("systemctl --user restart stack-gufo stack-litellm");
  printf("Cargando %s...\n", m);
  if (!wait_url("http://127.0.0.1:8080/ready", 600)) {
    char *p;
    fprintf(stderr, "No cargo; vuelvo a %s. Detalle: gufo-stack logs gufo\n", old);
    p = xasprintf("%s\n", old);
    write_file(STATE, p);
    free(p);
    write_units();
    run("systemctl --user restart stack-gufo stack-litellm");
    exit(1);
  }
  printf("Activo: %s\n", m);
  free(old);
}

static void reload(void) { /* regenera y reinicia solo lo que cambio */
  char *before = read_file(xasprintf("%s/stack-gufo.container", UNITS));
  char *after;
  write_units();
  after = read_file(xasprintf("%s/stack-gufo.container", UNITS));
  if ((before == NULL) != (after == NULL) ||
      (before && after && strcmp(before, after) != 0)) {
    run("systemctl --user restart stack-gufo");
    if (!wait_url("http://127.0.0.1:8080/ready", 600))
      die("el modelo principal no arranco: gufo-stack logs gufo");
  }
  run("systemctl --user restart stack-litellm");
  if (!wait_url("http://127.0.0.1:4000/health/liveliness", 600))
    die("LiteLLM no arranco: gufo-stack logs litellm");
  free(before);
  free(after);
}

static void cmd_add(const char *m, const char *ctxarg) {
  char *ctx, *path, *u;
  int port;
  char url[64];
  if (!m || !*m) die_usage("add", "add <id> [contexto]");
  path = xasprintf("%s/%s", MODELS, m);
  if (!is_dir(path)) die("'%s' no esta instalado. Prueba: gufo-stack install %s", m, m);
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
  if (!is_extra(m)) die("'%s' no es una instancia adicional (ver: gufo-stack ps)", m);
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
  if (!api && !chat_on()) {
    /* con el chat apagado, `share` sin destino publica la API por defecto */
    printf("El chat esta apagado; publico la API (LiteLLM) en su lugar.\n");
    api = 1;
  }
  if (api) {
    name = "stack-litellm";
    inner = 4000;
  } else {
    char *cmd = xasprintf("curl -sf -m 5 http://127.0.0.1:3000/api/config");
    FILE *f = popen(cmd, "r");
    Buf cfg;
    if (!f) die("el chat no esta arriba: gufo-stack up");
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
    run("TUNNEL_TOKEN=%s podman run -d --name stack-tunnel --network stack "
        "-e TUNNEL_TOKEN %s tunnel --no-autoupdate run >/dev/null",
        shq(token), shq(CF_IMG));
    printf("Tunel con nombre activo. El destino (http://%s:%d) se configura en el panel de Cloudflare.\n",
           name, inner);
    free(token);
    return;
  }
  free(token);
  {
    char *cmd = xasprintf(
      "podman run -d --name stack-tunnel --network stack %s "
      "tunnel --no-autoupdate --url http://%s:%d >/dev/null", shq(CF_IMG), name,
      inner);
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
    printf("Para cortarlo: gufo-stack unshare\n");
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
    run("systemctl --user stop %s", u);
    free(u);
  }
  free_lines(lines, n);
  run("systemctl --user stop stack-webui >/dev/null 2>&1 || true");
  run("systemctl --user stop stack-litellm >/dev/null 2>&1 || true");
  run("systemctl --user stop stack-gufo >/dev/null 2>&1 || true");
  run("systemctl --user stop stack-db >/dev/null 2>&1 || true");
  printf("Detenido.\n");
  list_running();
}

static void cmd_status(void) {
  run("podman ps --filter name=stack- --format 'table {{.Names}}\\t{{.Status}}\\t{{.Ports}}'");
  printf("\n");
  list_running();
}

static void cmd_logs(const char *which) {
  char *name = which && *which ? xasprintf("stack-%s", which) : xstrdup("stack-gufo");
  run("podman logs -f --tail 100 %s", shq(name));
  free(name);
}

static void cmd_models_custom(void);
static void cmd_models(int argc, char **argv);

static void cmd_models(int argc, char **argv) {
  /* como el script: gufo model list [args...] */
  char **args = calloc((size_t)argc + 3, sizeof *args);
  int i, rc;
  args[0] = (char *)"model";
  args[1] = (char *)"list";
  for (i = 0; i < argc; i++) args[i + 2] = argv[i];
  rc = gufo_cli(argc + 2, args);
  free(args);
  if (rc != 0) exit(rc);
  cmd_models_custom();
}

static void cmd_models_custom(void) {
  DIR *dir = opendir(MODELS);
  struct dirent *e;
  printf("\nModelos propios (descargados a mano en %s/<id>/):\n", MODELS);
  if (!dir) return;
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

static void cmd_models_custom(void);

static void cmd_install(const char *id) {
  const char *args[3];
  int rc;
  if (!id || !*id) die_usage("install", "install <id>");
  args[0] = "model";
  args[1] = "install";
  args[2] = id;
  rc = gufo_cli(3, (char **)args);
  if (rc == 0) printf("Activalo con: gufo-stack use %s\n", id);
  exit(rc);
}

void gs_rmtree(const char *path);

static void cmd_rm(const char *m) {
  char *path;
  if (!m || !*m) die_usage("rm", "rm <id>");
  if (strcmp(m, model()) == 0) die("es el modelo activo");
  if (is_extra(m)) die("esta levantado: gufo-stack remove %s", m);
  if (is_gufo_model(m)) {
    const char *args[3];
    args[0] = "model";
    args[1] = "remove";
    args[2] = m;
    exit(gufo_cli(3, (char **)args));
  }
  path = xasprintf("%s/%s", MODELS, m);
  if (!is_dir(path)) die("'%s' no existe", m);
  gs_rmtree(path);
  printf("Borrado: %s\n", m);
}

void gs_rmtree(const char *path) {
  DIR *d = opendir(path);
  struct dirent *e;
  if (!d) return;
  while ((e = readdir(d)) != NULL) {
    char *child;
    struct stat st;
    if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
    child = xasprintf("%s/%s", path, e->d_name);
    if (!lstat(child, &st)) {
      if (S_ISDIR(st.st_mode)) gs_rmtree(child);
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
    die("uso: gufo-stack autostart on|off");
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
  else die("uso: gufo-stack chat on|off");
  if (!on) {
    run("systemctl --user stop stack-webui >/dev/null 2>&1 || true");
    run("systemctl --user disable stack-webui >/dev/null 2>&1 || true");
  }
  set_chat(on);
  write_units();
  if (on) {
    if (strcmp(state_of("stack-litellm"), "activo") == 0) {
      run("systemctl --user restart stack-webui");
      if (!wait_url("http://127.0.0.1:3000/health", 900))
        die("Open WebUI no arranco: gufo-stack logs webui");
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
  else die("uso: gufo-stack lan on|off");
  set_lan(on);
  write_units();
  if (strcmp(state_of("stack-gufo"), "activo") == 0) {
    printf("Reiniciando stack-gufo (vuelve a cargar el modelo)...\n");
    run("systemctl --user restart stack-gufo");
    if (!wait_url("http://127.0.0.1:8080/ready", 600))
      die("Gufo no arranco: gufo-stack logs gufo");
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
        fprintf(stderr, "No volvio a arrancar %s; detalle: gufo-stack logs %s\n",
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
      die("LiteLLM no arranco: gufo-stack logs litellm");
    running = 1;
  }
  if (chat_on() && strcmp(state_of("stack-webui"), "activo") == 0) {
    printf("Reiniciando stack-webui...\n");
    run("systemctl --user restart stack-webui");
    if (!wait_url("http://127.0.0.1:3000/health", 900))
      die("Open WebUI no arranco: gufo-stack logs webui");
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
           "--add-port=4000/tcp --add-port=8080-8099/tcp\n"
           "  sudo firewall-cmd --reload\n");
  if (on) {
    char *lip = lan_ip();
    if (!lip)
      printf("Red local activada, pero no encuentro la IP del host (gufo-stack ps).\n");
    else if (chat_on())
      printf("Red local: chat http://%s:3000 | LiteLLM http://%s:4000/ui | "
             "modelos http://%s:8080/v1\n", lip, lip, lip);
    else
      printf("Red local: LiteLLM http://%s:4000/ui | modelos http://%s:8080/v1\n",
             lip, lip);
    free(lip);
  } else {
    printf("Los puertos vuelven a escuchar solo en 127.0.0.1.\n");
  }
}

static void usage(void) {
  puts(
"gufo-stack                     elegir modelos, contexto y chat (o: up all | <id>[:128k]...)\n"
"gufo-stack up -c 64k <id>...   mismo contexto para todos\n"
"gufo-stack up --llm <id>       levantar Gufo en modo LLM (chat, completions)\n"
"gufo-stack up --image <id>     levantar Gufo en modo imagen (generacion/edicion)\n"
"gufo-stack up --tts <id>       levantar Gufo en modo TTS (texto a voz)\n"
"gufo-stack up --asr <id>       levantar Gufo en modo ASR (reconocimiento de voz)\n"
"gufo-stack up --embedding <id> levantar Gufo en modo embeddings\n"
"gufo-stack up --rerank <id>    levantar Gufo en modo reranking\n"
"gufo-stack up --decision <id>  levantar Gufo en modo decisiones\n"
"gufo-stack up --video <id>     levantar Gufo en modo video\n"
"gufo-stack chat on|off         encender/apagar el chat (Open WebUI)\n"
"gufo-stack lan on|off          publicar en la red local o solo en localhost\n"
"gufo-stack down | status | logs [gufo|litellm|webui|db]\n"
"gufo-stack models [--registry] listar modelos (oficiales y propios)\n"
"gufo-stack install <id>        descargar un modelo\n"
"gufo-stack use <id>            cambiar el modelo principal\n"
"gufo-stack rm <id>             borrar un modelo (oficial o propio)\n"
"# Modelo propio (no viene de gufo model install):\n"
"#   copia su .gguf a ~/gufo/models/<id>/ y usalo con use|add <id>\n"
"gufo-stack add <id> [contexto] levantar otro modelo a la vez\n"
"gufo-stack remove <id>         detener una instancia adicional\n"
"gufo-stack ps                  modelos elegidos y su estado\n"
"gufo-stack metrics             tok/s, KV y drafter por instancia\n"
"gufo-stack gufo <comando>      cualquier comando de gufo con GPU\n"
"#                                 (bench, eval, diagnose, chat, prompt,\n"
"#                                 transcribe, speak, decide, video,\n"
"#                                 extension, model clean...)\n"
"gufo-stack share [api] | unshare  publicar / cortar (Cloudflare)\n"
"gufo-stack keys                ver usuario y claves de LiteLLM\n"
"gufo-stack autostart on|off    arrancar al iniciar sesion\n"
"\n"
"Binario Cosmopolitan (build-once, run-anywhere): el mismo archivo corre en\n"
"Linux, Windows y macOS. Fuente: gufo-stack.c; compilar con cosmocc.");
}

int main(int argc, char **argv) {
  const char *cmd = argc > 1 ? argv[1] : "help";
  const char *env;

  /* aqui vive el binario: GUFO_STACK_DIR, o la carpeta de argv[0]
   * (con Cosmopolitan /proc/self/exe apunta al cargador APE, no al binario) */
  env = getenv("GUFO_STACK_DIR");
  if (env && *env) {
    HERE = env;
  } else {
    const char *a0 = argv[0] && *argv[0] ? argv[0] : "gufo-stack";
    char *resolved = NULL;
    if (strchr(a0, '/')) {
      resolved = realpath(a0, NULL);
      if (!resolved)
        die("no encuentro el binario '%s'; define GUFO_STACK_DIR con la carpeta del stack", a0);
    } else { /* lo llaman por el PATH (alias gufo-stack) */
      const char *path = getenv("PATH"), *start;
      if (!path) die("'%s' no esta en el PATH; define GUFO_STACK_DIR", a0);
      start = path;
      for (;;) {
        const char *sep = strchr(start, ':');
        size_t len = sep ? (size_t)(sep - start) : strlen(start);
        {
          char cand[4096];
          if (len == 0) snprintf(cand, sizeof cand, "./%s", a0); /* entrada vacia = cwd */
          else snprintf(cand, sizeof cand, "%.*s/%s", (int)len, start, a0);
          if (access(cand, X_OK) == 0) {
            resolved = realpath(cand, NULL);
            if (resolved) break;
          }
        }
        if (!sep) break;
        start = sep + 1;
      }
      if (!resolved)
        die("no encuentro '%s' en el PATH; define GUFO_STACK_DIR", a0);
    }
    {
      char *slash = strrchr(resolved, '/');
      if (slash) *slash = 0;
      else resolved[0] = '.';
      HERE = xstrdup(resolved);
    }
  }
  ENV_FILE = xasprintf("%s/.env", HERE);
  STATE = xasprintf("%s/model", HERE);
  EXTRA = xasprintf("%s/extra", HERE);
  CTXFILE = xasprintf("%s/contexts", HERE);
  CHATFILE = xasprintf("%s/chat", HERE);
  LANFILE = xasprintf("%s/lan", HERE);
  {
    const char *home = getenv("HOME");
    const char *gm = getenv("GUFO_MODELS");
    if (!home) die("HOME no esta definido");
    MODELS = gm && *gm ? gm : xasprintf("%s/gufo/models", home);
    {
      const char *ge = getenv("GUFO_EXTENSIONS");
      EXTDIR = ge && *ge ? ge : xasprintf("%s/gufo/extensions", home);
      mkdir_p(EXTDIR);
    }
    UNITS = xasprintf("%s/.config/containers/systemd", home);
  }

  if (!strcmp(cmd, "up")) cmd_up(argc - 2, argv + 2);
  else if (!strcmp(cmd, "down")) cmd_down();
  else if (!strcmp(cmd, "status")) cmd_status();
  else if (!strcmp(cmd, "ps")) list_running();
  else if (!strcmp(cmd, "metrics")) cmd_metrics();
  else if (!strcmp(cmd, "gufo")) cmd_gufo(argc - 2, argv + 2);
  else if (!strcmp(cmd, "add")) cmd_add(argc > 2 ? argv[2] : NULL, argc > 3 ? argv[3] : NULL);
  else if (!strcmp(cmd, "remove")) cmd_remove(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "logs")) cmd_logs(argc > 2 ? argv[2] : NULL);
  else if (!strcmp(cmd, "models")) { cmd_models(argc - 2, argv + 2); }
  else if (!strcmp(cmd, "install")) cmd_install(argc > 2 ? argv[2] : NULL);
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
