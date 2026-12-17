# Gearbox

Gearbox writes tiny Python programs by **evolution**. You tell it what answer you
want; it guesses programs, keeps the ones that get closest, changes them a little,
and repeats until one works. Nobody writes the final program — Gearbox finds it.

## Run it

You need Python 3.9 or newer.

```bash
python3 GearboxEvo.py
```

Options:

| Flag                    | What it does                                           |
| ----------------------- | ------------------------------------------------------ |
| `--max-generations 500` | Give up after this many generations (default 500)      |
| `--rng-seed 42`         | Same seed, same run: handy for reproducing a bug       |

## Example

```text
1. Enter input variables as a Python dict:
> {'a': 3, 'b': 4}
2. Enter desired goal:
> a ** 2 + b * 2
3. Choose legal operations ...   (press Enter for all)
4. Mutations per generation      (press Enter for 30)
5. Format output as a callable function? > y
   Function name > score
...
SOLVED in 134 generations across all 5 test cases!
Held-out check on 5 fresh cases: PASSED

def score(a, b):
    result = 0
    result = a ** 2
    result = result + b
    result = result + b
    return result
```

## How it works

1. **Test cases.** Your goal is run on your inputs and on a few changed copies of
   them, so the answer can't just be memorized.
2. **Mutate.** Each generation makes new programs by adding, swapping or deleting
   statements, crossing two programs together, or following the hint the scorer
   gave ("off by +5").
3. **Score.** Every program runs on every test case and gets points for how close
   it came.
4. **Select.** Only the best few (the *beam*) survive. If the best score stops
   improving for a while, the beam starts over so it doesn't stay stuck.
5. **Check.** A solved program is tried on fresh cases it never saw, to catch
   programs that only fit the test cases by luck (*overfitting*).

## Safety

Gearbox runs code with `exec`. It hides most builtins from the programs it
generates, but that is **not** a sandbox: Python has ways around it. Only type
goals you wrote yourself, and don't run it on input from strangers.
