/*
 * lora_rx.c - receiver (run on the Windows laptop, HAT plugged in over USB).
 *
 * Module must be in TRANSMISSION mode (M0 shorted, M1 shorted); in that mode
 * it listens whenever idle and pushes received bytes out of its UART.
 * The module can split one packet across several UART reads, so bytes are
 * collected into a line buffer and printed when '\n' arrives.
 *
 * Usage: lora_rx <serial-port>
 *   Windows: lora_rx.exe COM3     Linux: ./lora_rx /dev/ttyUSB0
 */
#include <signal.h>
#include <time.h>
#include "lora_uart.h"

static volatile sig_atomic_t running = 1;
static void on_sigint(int sig) { (void)sig; running = 0; }

static void print_line(const char *line, size_t len)
{
    char ts[16];
    time_t now = time(NULL);
    strftime(ts, sizeof ts, "%H:%M:%S", localtime(&now));
    printf("[%s] RX (%u B): %.*s\n", ts, (unsigned)len, (int)len, line);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <serial-port>\n", argv[0]);
        return 1;
    }
    lora_port_t port = lora_open(argv[1]);
    if (port == LORA_BAD_PORT) return 1;
    signal(SIGINT, on_sigint);

    char line[LORA_MAX_PACKET + 1];
    size_t pos = 0;
    unsigned count = 0;

    printf("Listening on %s (Ctrl+C to stop)\n", argv[1]);
    while (running) {
        unsigned char buf[64];
        int n = lora_read_timeout(port, buf, sizeof buf, 500);
        if (n < 0) break;

        if (n == 0) {
            /* Quiet for 500 ms: flush a partial line (e.g. sender without '\n'). */
            if (pos > 0) { print_line(line, pos); pos = 0; count++; }
            continue;
        }
        for (int i = 0; i < n; i++) {
            if (buf[i] == '\r') continue;          /* tolerate CRLF senders */
            if (buf[i] == '\n') {
                print_line(line, pos);
                pos = 0;
                count++;
            } else if (pos < LORA_MAX_PACKET) {
                line[pos++] = (char)buf[i];
            }
        }
    }

    lora_close(port);
    printf("\nReceived %u messages.\n", count);
    return 0;
}
