/*
 * lora_config.c - one-time setup of a Waveshare SX1262 LoRa HAT.
 *
 * Run this ONCE on each module with the mode jumpers set to
 * CONFIGURATION mode (M0 shorted, M1 open). Settings are saved to the
 * module's flash (0xC0 header), so they survive power cycles.
 *
 * Both modules get identical settings, which is what transparent mode needs:
 *   address 0x0000, net ID 0, 9600 8N1, 2.4 kbps air rate,
 *   240-byte packets, 22 dBm, channel = freq - 850 (915 MHz -> CH 65),
 *   transparent transmission, no RSSI byte, no LBT, no encryption.
 *
 * Usage: lora_config <serial-port> [freq_MHz 850-930, default 915]
 *   Windows: lora_config.exe COM3      Pi 5: ./lora_config /dev/ttyAMA0
 */
#include <stdlib.h>
#include "lora_uart.h"

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <serial-port> [freq_MHz]\n", argv[0]);
        return 1;
    }
    int freq = (argc >= 3) ? atoi(argv[2]) : 915;
    if (freq < 850 || freq > 930) {
        fprintf(stderr, "freq must be 850..930 MHz for the SX1262 HAT\n");
        return 1;
    }

    lora_port_t port = lora_open(argv[1]);
    if (port == LORA_BAD_PORT) return 1;

    unsigned char cfg[12] = {
        0xC0,                    /* write + save to flash (0xC2 = temporary) */
        0x00,                    /* start register address */
        0x09,                    /* number of registers */
        0x00,                    /* 00H ADDH */
        0x00,                    /* 01H ADDL */
        0x00,                    /* 02H NETID */
        0x62,                    /* 03H REG0: 011 9600 | 00 8N1 | 010 2.4k air */
        0x00,                    /* 04H REG1: 240 B pkt | noise off | 22 dBm */
        (unsigned char)(freq - 850), /* 05H REG2: channel -> 850.125 + CH MHz */
        0x00,                    /* 06H REG3: no RSSI byte, transparent, no relay/LBT */
        0x00,                    /* 07H CRYPT_H */
        0x00                     /* 08H CRYPT_L */
    };

    printf("Writing config (%d.125 MHz, CH %d)...\n", freq, freq - 850);
    if (lora_write_all(port, cfg, sizeof cfg) != 0) { lora_close(port); return 1; }

    /* Expected reply: C1 00 09 followed by the same 9 register bytes. */
    unsigned char resp[12];
    size_t got = 0;
    while (got < sizeof resp) {
        int n = lora_read_timeout(port, resp + got, sizeof resp - got, 1500);
        if (n <= 0) break;
        got += (size_t)n;
    }
    lora_close(port);

    printf("Reply (%u bytes):", (unsigned)got);
    for (size_t i = 0; i < got; i++) printf(" %02X", resp[i]);
    printf("\n");

    if (got == sizeof resp && resp[0] == 0xC1 &&
        memcmp(resp + 1, cfg + 1, sizeof cfg - 1) == 0) {
        printf("OK - module configured. Now short M1 again (transmission mode).\n");
        return 0;
    }
    if (got == 0)
        fprintf(stderr, "No reply. Check: M0 shorted + M1 OPEN, UART jumper "
                        "(B on Pi / A on laptop), correct port, serial console off.\n");
    else
        fprintf(stderr, "Unexpected reply - configuration may not have applied.\n");
    return 1;
}
