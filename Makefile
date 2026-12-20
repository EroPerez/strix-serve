# strix-serve — compilacion de los dos CLI con Cosmopolitan Libc
#
#   make release            compila strix-serve.exe y gufo-stack.exe (-O2)
#   make run [ARGS="..."]   ejecuta strix-serve.exe (lo compila si hace falta)
#   make clean              borra binarios y ficheros de depuracion

COSMOCC ?= cosmocc
CFLAGS ?= -O2
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo desconocida)
CLIS := strix-serve.exe gufo-stack.exe

.PHONY: all release build run clean

all: release
release: $(CLIS)
build: release

%.exe: %.c
	@command -v $(COSMOCC) >/dev/null 2>&1 || { \
		echo "Error: falta cosmocc; instala la toolchain de Cosmopolitan y ponla en el PATH" >&2; \
		echo "  https://github.com/jart/cosmopolitan/releases" >&2; exit 1; }
	$(COSMOCC) $(CFLAGS) -DSTRIX_SERVE_VERSION='"$(VERSION)"' -o $@ $<

run: strix-serve.exe
	./strix-serve.exe $(ARGS)

clean:
	rm -f $(CLIS) *.exe.aarch64.elf *.exe.com.dbg *.com.dbg
