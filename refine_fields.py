#!/usr/bin/env python3
"""Optional refinement of the field grid of Section 4.7.2, Python 3.9+.

Read the moment coefficients and the exact derivative formulas from the
paper's verification program. Compare with the saved diagnostic result.
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from verification.verify_field_grid import check, moment_row, scan



def fine_grid():
    """Recheck the proposed pair before using a moment ratio.

    The derivative test is primary. An adjacent increment can span a turn
    close to the lower endpoint even at 1,001 nodes.
    """
    fields = [i/100 for i in range(6, 401)]
    xs = [.05*100**(i/1000) for i in range(1001)]
    turns, half, steps, _ = scan(fields, xs)
    n = len(fields)*(len(fields)-1)//2
    coarse = {(a,b) for a,b in turns
              if (round(100*a)-6)%4 == (round(100*b)-6)%4 == 0}
    check(n == 77815 and len(turns) == 1884, "fine grid count")
    check(len(coarse) == 127, "nested coarse grid")
    check(turns == half, "derivative sign under width refinement")
    check(turns - steps == {(1.15, 2.08)} and not steps - turns,
          "single unresolved adjacent increment")
    print("Fine grid y = 0.06, 0.07, ..., 4.00. Same 1001 widths.")
    print(f"Pairs {n}, turns {len(turns)} ({100*len(turns)/n:.4f}%)")
    print(f"501 widths: {len(half)} turns, changed {len(half ^ turns)}")
    print(f"Coarse grid recovered: {len(coarse)} turns.")
    print(f"Adjacent increments: {len(steps)}, missed {sorted(turns - steps)}")
    weak = sorted({a for a,b in turns})
    strong = sorted({b for a,b in turns})
    check((weak[0],weak[-1],strong[0]) == (1.13,1.49,1.46),
          "sampled extrema")
    print(f"Weaker field {weak[0]:.2f} to {weak[-1]:.2f}. "
          f"Smallest stronger field {strong[0]:.2f}.")
    print("Fine grid by weaker field: field, count, smallest and largest partner")
    for y in weak:
        ys = sorted(b for a,b in turns if a == y)
        print(f"{y:.2f}  {len(ys):3d}  {ys[0]:.2f}  {ys[-1]:.2f}")

    def determinant(y1,y2,x):
        a,b,c,d = moment_row(y1,x)
        e,f,g,h = moment_row(y2,x)
        return (e-a)*(h-d) - (f-b)*(g-c)

    left,right = xs[:2]
    def edge(x):
        return determinant(1.15,2.08,x)
    check(edge(left)*edge(right) < 0, "turn in first interval")
    for _ in range(32):
        mid = (left+right)/2
        if edge(left)*edge(mid) <= 0:
            right = mid
        else:
            left = mid
    print(f"Turn for (1.15, 2.08) at x = {(left+right)/2:.8f}.")
    for a,b in ((1.129,4.0),(1.504,1.505)):
        check(determinant(a,b,xs[0])*determinant(a,b,xs[-1]) < 0,
              "off-grid turn")
        print(f"Off-grid ({a:.3f}, {b:.3f}): opposite endpoint signs.")



def main():
    result = StringIO()
    with redirect_stdout(result):
        fine_grid()
    expected = Path(__file__).with_name("field_grid_fine.txt").read_text(encoding="utf-8")
    print(result.getvalue(), end="")
    check(result.getvalue() == expected, "fine grid report mismatch")
    print("Fine grid agrees with saved report.")


if __name__ == "__main__":
    main()
