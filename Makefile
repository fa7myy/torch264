# The Fedora runtime libraries have versioned sonames. If headers are in a
# nonstandard location set CPPFLAGS=-I/path/to/libva/include.
CFLAGS ?= -O3 -Wall -Wextra
VA_LIBS ?= -l:libva.so.2 -l:libva-drm.so.2

fast.so: fast.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -D_GNU_SOURCE -mavx2 -fPIC -shared $< -o $@ $(VA_LIBS)
