/*
 * lora_tx.c - transmitter (run on the Raspberry Pi 5; also builds on Windows).
 *
 * Module must be in TRANSMISSION mode (M0 shorted, M1 shorted).
 * In transparent mode, whatever bytes go into the UART are sent over the air,
 * so a "packet" here is just one newline-terminated line of text.
 *
 * Usage: lora_tx <serial-port> "<message>" [interval_seconds, default 2]
 * Example: ./lora_tx /dev/ttyAMA0 "Hello from Pi5" 2
 */
#include <signal.h>
#include <stdlib.h>
#include "lora_uart.h"

static volatile sig_atomic_t running = 1;
static void on_sigint(int sig) { (void)sig; running = 0; }

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <serial-port> \"<message>\" [interval_s]\n", argv[0]);
        return 1;
    }
    const char *msg = argv[2];
    int interval = (argc >= 4) ? atoi(argv[3]) : 2;
    if (interval < 1) interval = 1;

    lora_port_t port = lora_open(argv[1]);
    if (port == LORA_BAD_PORT) return 1;
    signal(SIGINT, on_sigint);

    char pkt[LORA_MAX_PACKET + 1];
    unsigned seq = 0;

    printf("Transmitting on %s every %d s (Ctrl+C to stop)\n", argv[1], interval);
    while (running) {
        int len = snprintf(pkt, sizeof pkt, "%s #%u\n", msg, seq);
        if (len < 0 || len > LORA_MAX_PACKET) {
            fprintf(stderr, "Message too long: keep it under ~%d bytes\n",
                    LORA_MAX_PACKET - 12);
            break;
        }
        if (lora_write_all(port, pkt, (size_t)len) != 0) break;
        printf("TX [%u]: %.*s\n", seq, len - 1, pkt);  /* drop '\n' in echo */
        fflush(stdout);
        seq++;
        /* Sleep in small steps so Ctrl+C stops promptly. This also gives the
           module time to finish the air transmission (~0.1-0.3 s at 2.4k). */
        for (int i = 0; i < interval * 10 && running; i++) lora_sleep_ms(100);
    }

    lora_close(port);
    printf("\nStopped after %u packets.\n", seq);
    return 0;
}
