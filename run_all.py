#!/usr/bin/env python3
"""Run all controls without changing their stored results. Python 3.9+."""
import subprocess
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent / 'verification'


def main():
    programs = sorted(folder.glob('verify_*.py'))
    if len(programs) != 26:
        raise RuntimeError('Keep all 26 verification programs in the verification directory.')
    different = []
    for program in programs:
        name = program.stem[len('verify_'):]
        key = 'algebra' if name == 'gravitational_extensions' else name
        saved = folder / 'results' / (key + '_results.txt')
        result = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(program)],
                                cwd=folder, stdout=subprocess.PIPE,
                                encoding='utf-8', check=True)
        if result.stdout != saved.read_text(encoding='utf-8'):
            different.append(name)
            print(name, 'tests passed, text differs from saved report', flush=True)
        else:
            print(name, 'PASS', flush=True)
    if different:
        print('All calculations completed. Inspect differences in', ', '.join(different))
        print('Last-place floating-point changes are possible across platforms.')
        return 1
    print('26 controls passed. All output text agrees with the archive.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
