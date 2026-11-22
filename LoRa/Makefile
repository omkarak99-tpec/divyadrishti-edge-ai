CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra

all: lora_config lora_tx lora_rx

lora_config: lora_config.c lora_uart.h
	$(CC) $(CFLAGS) -o $@ lora_config.c

lora_tx: lora_tx.c lora_uart.h
	$(CC) $(CFLAGS) -o $@ lora_tx.c

lora_rx: lora_rx.c lora_uart.h
	$(CC) $(CFLAGS) -o $@ lora_rx.c

clean:
	rm -f lora_config lora_tx lora_rx

.PHONY: all clean
