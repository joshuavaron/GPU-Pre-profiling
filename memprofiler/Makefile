CC ?= cc
CFLAGS ?= -O2 -g -Wall -Wextra -std=c11 -fPIC -pthread
BUILD = build

all: $(BUILD)/libmemprof.a $(BUILD)/liboccprof.a

$(BUILD):
	mkdir -p $@

$(BUILD)/memprof.o: memprof.c memprof.h | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ memprof.c

$(BUILD)/libmemprof.a: $(BUILD)/memprof.o
	ar rcs $@ $^

$(BUILD)/occprof.o: occprof.c occprof.h | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ occprof.c

$(BUILD)/liboccprof.a: $(BUILD)/occprof.o
	ar rcs $@ $^

$(BUILD)/test_memprof: tests/test_memprof.c $(BUILD)/libmemprof.a
	$(CC) $(CFLAGS) -I. -o $@ $< $(BUILD)/libmemprof.a

$(BUILD)/test_occprof: tests/test_occprof.c $(BUILD)/liboccprof.a
	$(CC) $(CFLAGS) -I. -o $@ $< $(BUILD)/liboccprof.a -lm

test: $(BUILD)/test_memprof $(BUILD)/test_occprof
	./$(BUILD)/test_memprof $(BUILD)/example_report.json
	./$(BUILD)/test_occprof $(BUILD)/example_occ_report.json
	@if command -v python3 >/dev/null; then \
	  for f in example_report.json example_occ_report.json; do \
	    python3 -m json.tool $(BUILD)/$$f >/dev/null && echo "$$f: valid JSON"; \
	  done; \
	fi

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
