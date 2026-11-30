"""Daemonize a command with double-fork + setsid so it survives tool-session teardown.

Usage: python code/daemon_run.py <logfile> <cmd> [args...]
"""

import os
import sys


def daemonize(exec_args, logfile):
    pid = os.fork()
    if pid == 0:
        os.setsid()
        try:
            pid2 = os.fork()
        except OSError:
            os._exit(1)
        if pid2 == 0:
            fd = os.open(logfile, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.close(0)
            devnull = os.open(os.devnull, os.O_RDONLY)
            os.dup2(devnull, 0)
            os.execvp(exec_args[0], exec_args)
        os._exit(0)
    os.waitpid(pid, 0)


if __name__ == "__main__":
    logfile, cmd = sys.argv[1], sys.argv[2:]
    daemonize(cmd, logfile)
    print(f"daemonized -> pid group detached, log: {logfile}")
