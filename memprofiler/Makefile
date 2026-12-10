CC ?= cc
CFLAGS ?= -O2 -g -Wall -Wextra -std=c11 -fPIC -pthread
BUILD = build

# occprof_report.c loads the C++ demangler with dlopen; glibc keeps that in libdl.
ifeq ($(shell uname -s),Linux)
DLLIB = -ldl
endif

OCCPROF_OBJS = $(BUILD)/occprof_calc.o $(BUILD)/occprof.o $(BUILD)/occprof_report.o
OCCPROF_TESTS = $(BUILD)/test_occprof_calc $(BUILD)/test_occprof $(BUILD)/test_occprof_report

all: $(BUILD)/libmemprof.a $(BUILD)/liboccprof.a

$(BUILD):
	mkdir -p $@

$(BUILD)/memprof.o: memprof.c memprof.h | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ memprof.c

$(BUILD)/libmemprof.a: $(BUILD)/memprof.o
	ar rcs $@ $^

$(BUILD)/occprof_calc.o: occprof_calc.c occprof_calc.h | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ occprof_calc.c

$(BUILD)/occprof.o: occprof.c occprof.h occprof_calc.h | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ occprof.c

$(BUILD)/occprof_report.o: occprof_report.c occprof_report.h occprof.h occprof_calc.h | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ occprof_report.c

$(BUILD)/liboccprof.a: $(OCCPROF_OBJS)
	ar rcs $@ $^

$(BUILD)/test_memprof: tests/test_memprof.c $(BUILD)/libmemprof.a
	$(CC) $(CFLAGS) -I. -o $@ $< $(BUILD)/libmemprof.a

$(OCCPROF_TESTS): $(BUILD)/%: tests/%.c $(BUILD)/liboccprof.a
	$(CC) $(CFLAGS) -I. -o $@ $< $(BUILD)/liboccprof.a $(DLLIB) -lm

test: $(BUILD)/test_memprof $(OCCPROF_TESTS)
	$(BUILD)/test_memprof $(BUILD)/example_report.json
	$(BUILD)/test_occprof_calc
	$(BUILD)/test_occprof
	$(BUILD)/test_occprof_report $(BUILD)/example_occ_report.json
	@if command -v python3 >/dev/null; then \
	  for f in example_report.json example_occ_report.json; do \
	    python3 -m json.tool $(BUILD)/$$f >/dev/null && echo "$$f: valid JSON"; \
	  done; \
	fi

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
