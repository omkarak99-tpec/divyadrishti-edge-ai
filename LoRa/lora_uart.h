/*
 * lora_uart.h - serial helpers for the Waveshare SX1262 LoRa HAT
 * (UART module, E22-style register map).
 *
 * Works on Windows (Win32 API: MSVC or MinGW-w64) and on POSIX systems
 * (Raspberry Pi OS, Linux, macOS). Settings: 9600 8N1, raw, no flow control.
 *
 * Port names:  Windows "COM3"   Pi 5 "/dev/ttyAMA0"   Linux "/dev/ttyUSB0"
 */
#ifndef LORA_UART_H
#define LORA_UART_H

#include <stdio.h>
#include <string.h>

#define LORA_MAX_PACKET 240   /* REG1 bits 7-6 = 00 -> 240-byte packets */

/* ======================================================================= */
#ifdef _WIN32
/* ============================== WINDOWS ================================ */
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

typedef HANDLE lora_port_t;
#define LORA_BAD_PORT INVALID_HANDLE_VALUE

static void lora_print_win_error(const char *what)
{
    char msg[256];
    DWORD err = GetLastError();
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                   NULL, err, 0, msg, sizeof msg, NULL);
    fprintf(stderr, "%s failed (error %lu): %s", what, (unsigned long)err, msg);
}

static inline lora_port_t lora_open(const char *port)
{
    /* "COM3" -> "\\.\COM3" (required for COM10 and above, harmless below). */
    char path[64];
    if (strncmp(port, "\\\\.\\", 4) == 0)
        snprintf(path, sizeof path, "%s", port);
    else
        snprintf(path, sizeof path, "\\\\.\\%s", port);

    HANDLE h = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, 0, NULL,
                           OPEN_EXISTING, 0, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        lora_print_win_error(path);
        if (GetLastError() == ERROR_ACCESS_DENIED)
            fprintf(stderr, "Port is busy - close any serial monitor / other program using it.\n");
        return LORA_BAD_PORT;
    }

    SetupComm(h, 4096, 4096);

    DCB dcb;
    memset(&dcb, 0, sizeof dcb);
    dcb.DCBlength = sizeof dcb;
    if (!GetCommState(h, &dcb)) { lora_print_win_error("GetCommState"); CloseHandle(h); return LORA_BAD_PORT; }
    dcb.BaudRate     = CBR_9600;
    dcb.ByteSize     = 8;
    dcb.Parity       = NOPARITY;
    dcb.StopBits     = ONESTOPBIT;
    dcb.fBinary      = TRUE;
    dcb.fParity      = FALSE;
    dcb.fOutxCtsFlow = FALSE;
    dcb.fOutxDsrFlow = FALSE;
    dcb.fDsrSensitivity = FALSE;
    dcb.fDtrControl  = DTR_CONTROL_ENABLE;
    dcb.fRtsControl  = RTS_CONTROL_ENABLE;
    dcb.fOutX        = FALSE;          /* no XON/XOFF: payload is binary-safe */
    dcb.fInX         = FALSE;
    dcb.fNull        = FALSE;
    dcb.fAbortOnError = FALSE;
    if (!SetCommState(h, &dcb)) { lora_print_win_error("SetCommState"); CloseHandle(h); return LORA_BAD_PORT; }

    Sleep(100);
    PurgeComm(h, PURGE_RXCLEAR | PURGE_TXCLEAR);   /* drop any stale bytes */
    return h;
}

static inline void lora_close(lora_port_t h) { CloseHandle(h); }

static inline void lora_sleep_ms(unsigned ms) { Sleep(ms); }

/* Write every byte, then block until the UART has physically sent them. */
static inline int lora_write_all(lora_port_t h, const void *buf, size_t len)
{
    const unsigned char *p = (const unsigned char *)buf;
    while (len > 0) {
        DWORD n = 0;
        if (!WriteFile(h, p, (DWORD)len, &n, NULL)) { lora_print_win_error("WriteFile"); return -1; }
        p += n;
        len -= n;
    }
    FlushFileBuffers(h);
    return 0;
}

/* Read up to len bytes, waiting at most timeout_ms for the first byte.
 * Returns bytes read, 0 on timeout, -1 on error. */
static inline int lora_read_timeout(lora_port_t h, void *buf, size_t len, int timeout_ms)
{
    /* MAXDWORD/MAXDWORD/constant = return as soon as any byte is available,
       otherwise wait up to `constant` ms. */
    COMMTIMEOUTS to;
    to.ReadIntervalTimeout         = MAXDWORD;
    to.ReadTotalTimeoutMultiplier  = MAXDWORD;
    to.ReadTotalTimeoutConstant    = (DWORD)timeout_ms;
    to.WriteTotalTimeoutMultiplier = 0;
    to.WriteTotalTimeoutConstant   = 0;
    SetCommTimeouts(h, &to);

    DWORD n = 0;
    if (!ReadFile(h, buf, (DWORD)len, &n, NULL)) {
        lora_print_win_error("ReadFile");
        return -1;
    }
    return (int)n;
}

/* ======================================================================= */
#else
/* =============================== POSIX ================================= */
#include <errno.h>
#include <fcntl.h>
#include <sys/select.h>
#include <sys/types.h>
#include <termios.h>
#include <unistd.h>

typedef int lora_port_t;
#define LORA_BAD_PORT (-1)

static inline lora_port_t lora_open(const char *port)
{
    int fd = open(port, O_RDWR | O_NOCTTY);
    if (fd < 0) {
        fprintf(stderr, "open(%s): %s\n", port, strerror(errno));
        return LORA_BAD_PORT;
    }

    struct termios tty;
    if (tcgetattr(fd, &tty) != 0) {
        fprintf(stderr, "tcgetattr: %s\n", strerror(errno));
        close(fd);
        return LORA_BAD_PORT;
    }
    cfmakeraw(&tty);
    cfsetispeed(&tty, B9600);
    cfsetospeed(&tty, B9600);
    tty.c_cflag |= (CLOCAL | CREAD);   /* ignore modem lines, enable RX */
    tty.c_cflag &= ~CSTOPB;            /* 1 stop bit */
    tty.c_cflag &= ~CRTSCTS;           /* no hardware flow control */
    tty.c_cc[VMIN]  = 0;               /* reads are driven by select() */
    tty.c_cc[VTIME] = 0;
    if (tcsetattr(fd, TCSANOW, &tty) != 0) {
        fprintf(stderr, "tcsetattr: %s\n", strerror(errno));
        close(fd);
        return LORA_BAD_PORT;
    }
    usleep(100 * 1000);
    tcflush(fd, TCIOFLUSH);            /* drop any stale bytes */
    return fd;
}

static inline void lora_close(lora_port_t fd) { close(fd); }

static inline void lora_sleep_ms(unsigned ms) { usleep(ms * 1000u); }

static inline int lora_write_all(lora_port_t fd, const void *buf, size_t len)
{
    const unsigned char *p = buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "write: %s\n", strerror(errno));
            return -1;
        }
        p += n;
        len -= (size_t)n;
    }
    return tcdrain(fd);
}

static inline int lora_read_timeout(lora_port_t fd, void *buf, size_t len, int timeout_ms)
{
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(fd, &rfds);
    struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };

    int r = select(fd + 1, &rfds, NULL, NULL, &tv);
    if (r < 0) return (errno == EINTR) ? 0 : -1;
    if (r == 0) return 0;
    return (int)read(fd, buf, len);
}

#endif /* _WIN32 */
#endif /* LORA_UART_H */
