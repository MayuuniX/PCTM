# PCTM — MayuuniX CPU-Adaptive Training Engine
# Reference build: Westmere (SSE4.2)

CC      := gcc
CFLAGS  := -std=c11 -O3 -Wall -Wextra -D_GNU_SOURCE -msse4.2 -mfpmath=sse -fopenmp
LDFLAGS := -lm -fopenmp
INCLUDES := -I. -Iisa-bridge -Icompute-engine -Imemory-engine -Iperformance -Itrainer

SRC := $(wildcard trainer/*.c) \
       $(wildcard isa-bridge/*.c) \
       $(wildcard compute-engine/*.c) \
       $(wildcard memory-engine/*.c) \
       $(wildcard performance/*.c)

OBJ := $(SRC:.c=.o)

LIB := libpctm.a
BIN := sage-train

all: $(LIB) $(BIN)

$(LIB): $(OBJ)
	ar rcs $@ $^

$(BIN): trainer/sage-train.o $(LIB)
	$(CC) $< -o $@ -L. -lpctm $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

clean:
	rm -f $(OBJ) $(LIB) $(BIN)

.PHONY: all clean
