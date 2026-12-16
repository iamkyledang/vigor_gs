"""Drop the lab GPU's HAMi-core messages from a live log (stdin -> stdout), keeping tqdm's progress bars live.

HAMi (the lab's GPU sharing layer) prints "[HAMI-core ERROR ...]: Device 0 OOM <asked> / <limit>" each time PyTorch's
allocator asks past the 24 GB limit; PyTorch then frees its cache and asks again, which succeeds, so the message is
noise. It is cut from the line it shares with a progress bar, together with the newline it ends with.

    some_command 2>&1 | python3 -u hami_filter.py
"""
import os
import re
import sys

MESSAGE = re.compile(rb'\[HAMI-core [^\r\n]*')
SPLIT = re.compile(rb'(\r|\n)')


def main():
    out = sys.stdout.buffer
    pending = b''
    while True:
        data = os.read(0, 65536)
        if not data:
            break
        parts = SPLIT.split(pending + data)
        pending = parts.pop()  # the text after the last \r or \n (a progress bar still being written)
        kept = []
        for text, end in zip(parts[0::2], parts[1::2]):
            kept.append(MESSAGE.sub(b'', text) if b'[HAMI-core' in text else text + end)
        if kept:
            out.write(b''.join(kept))
            out.flush()
    if pending:
        out.write(MESSAGE.sub(b'', pending))
        out.flush()


if __name__ == '__main__':
    main()
