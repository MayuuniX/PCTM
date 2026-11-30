#ifndef MX_EXEC_WRAPPER_H
#define MX_EXEC_WRAPPER_H

/* Diagnostic wrapper. NOT a SIGILL recovery mechanism — per
 * architecture doc §5.7, capability detection must prevent
 * unsupported code from entering, not rescue it after the fact. */
void mx_exec_init(void);

#endif
