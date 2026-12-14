# Builds data/qdh_panel/panel.jsonl: the 80 discovery items (d001-d080, d001 fixed) plus 64 harder items (d081-d144). Every expected answer is computed here by running code
# (Python arithmetic, subprocess python3 for code snippets, brute-force solvers for
# logic puzzles, generator-inserted values for passages).
import json, os, random, subprocess, sys, itertools, math
from pathlib import Path
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
from itertools import permutations
from collections import Counter

SUFFIX = "\n\nReply with the final answer only, on the last line, in the form: ANSWER: <answer>"
items = []


def add(cat, diff, prompt, answer, verification, token_need=6000):
    items.append({"category": cat, "difficulty": diff, "prompt": prompt.strip() + SUFFIX,
                  "answer": str(answer), "verification": verification, "token_need": token_need})


# ---------------- arithmetic / word problems (20) ----------------
A = "arithmetic_word"
add(A, "easy", "Rolls cost 2 coins each and are sold in trays of 12 rolls. Loaves cost 4 coins each. A customer buys 3 trays of rolls (36 rolls in total) and 7 loaves. What is the total cost in coins?",
    36 * 2 + 7 * 4, "Python: 36 rolls x 2 coins + 7 loaves x 4 coins = 72 + 28 (fixed: the old wording read the tray as 2 coins)")
add(A, "hard", "Compute 2^40 - 3^20 exactly and give the integer.",
    2 ** 40 - 3 ** 20, "Python integer arithmetic")
add(A, "medium", "What is the sum of all integers from 1 to 80 that are divisible by 3 or by 5, but not by both?",
    sum(x for x in range(1, 81) if (x % 3 == 0) != (x % 5 == 0)), "Python brute force over 1..80")
t = 9 * 60 + 40 + 4 * 60 + 25 + 35 + 1 * 60 + 50
add(A, "medium", "A train departs at 09:40, travels for 4 h 25 min, waits 35 min, then travels for 1 h 50 min. At what time does it arrive? Answer in 24-hour HH:MM.",
    "%02d:%02d" % (t // 60, t % 60), "Python minute arithmetic")
cap = Fraction(145, 10) / (Fraction(5, 6) - Fraction(3, 8))
add(A, "hard", "A tank is 3/8 full. After 14.5 litres are added it is 5/6 full. What is its capacity in litres, rounded to two decimal places?",
    "%.2f" % float(cap), "Fraction: 14.5/(5/6-3/8) = %s" % cap)
v = Fraction(1000) * Fraction(23, 20) * Fraction(17, 20) * Fraction(23, 20)
add(A, "medium", "Start with 1000. Increase it by 15%, then decrease the result by 15%, then increase that by 15%. Round the final value to the nearest integer.",
    int(v + Fraction(1, 2)), "Fraction exact product = %s" % v)


def legendre(n, p):
    c, q = 0, p
    while q <= n:
        c += n // q
        q *= p
    return c


add(A, "medium", "How many trailing zeros does 125! have?", legendre(125, 5), "Legendre formula, Python")
N8 = 2 ** 4 * 3 ** 2 * 5 * 7 ** 3
add(A, "medium", "How many positive divisors does 2^4 * 3^2 * 5 * 7^3 have?",
    sum(1 for d in range(1, N8 + 1) if N8 % d == 0), "Python enumeration of 1..%d" % N8)
add(A, "easy", "The base-7 numeral 2305 denotes a number N in base 10. What is N + 17?",
    int("2305", 7) + 17, "Python int('2305', 7) + 17")
add(A, "hard", "Ana and Ben have 84 marbles between them. Ana gives Ben one third of her marbles. Afterwards Ben has twice as many marbles as Ana. How many marbles did Ana start with?",
    [a for a in range(0, 85) if a % 3 == 0 and (84 - a) + a // 3 == 2 * (a - a // 3)][0], "Python brute force over Ana's start")
add(A, "hard", "What is the remainder when 7^123 is divided by 143?", pow(7, 123, 143), "Python pow(7, 123, 143)")
add(A, "hard", "What is the smallest positive integer whose digits add up to 37 and which is divisible by 11?",
    next(n for n in itertools.count(1) if sum(map(int, str(n))) == 37 and n % 11 == 0), "Python search")
add(A, "medium", "What is the sum of all integers x with 1 <= x <= 1000 such that x leaves remainder 3 when divided by 7 and remainder 5 when divided by 11?",
    sum(x for x in range(1, 1001) if x % 7 == 3 and x % 11 == 5), "Python brute force")
cost = Fraction(1350, 100) * Fraction(64, 10) * Fraction(172, 100)
add(A, "medium", "A car uses 6.4 litres per 100 km. Petrol costs 1.72 per litre. What does a 1350 km trip cost in petrol? Round to two decimal places.",
    (Decimal(cost.numerator) / Decimal(cost.denominator)).quantize(Decimal("0.01"), ROUND_HALF_UP), "exact Fraction %s" % cost)
seq = 2
for _ in range(49):
    seq = 2 * seq + 1
add(A, "hard", "The sequence 2, 5, 11, 23, 47, ... has each term equal to twice the previous term plus 1. What is the 50th term?",
    seq, "Python recurrence, 49 steps from the first term")
add(A, "medium", "How many integers from 1000 to 9999 inclusive have strictly increasing digits (each digit larger than the one before it)?",
    sum(1 for n in range(1000, 10000) if all(int(a) < int(b) for a, b in zip(str(n), str(n)[1:]))), "Python brute force")
add(A, "medium", "The mean of seven numbers is 18. When one number is removed, the mean of the remaining six is 16.5. What number was removed?",
    7 * 18 - 6 * Fraction(33, 2), "7*18 - 6*16.5 = 126 - 99")
frac = Fraction(355, 113) - 3
add(A, "hard", "What is the 100th digit after the decimal point in the decimal expansion of 355/113?",
    (frac.numerator * 10 ** 100 // frac.denominator) % 10, "exact integer arithmetic on the fractional part of 355/113")
add(A, "medium", "A rectangle has perimeter 58 and diagonal 25. What is its area?", 108,
    "a+b=29, a^2+b^2=625, so ab=(29^2-625)/2=108 (algebra; checked by the build's identity check below)")
assert 29 ** 2 - 625 == 2 * 108


def stairs(n):
    w = [0] * (n + 1)
    w[0] = 1
    for i in range(1, n + 1):
        for s in (1, 2, 4):
            if i - s >= 0:
                w[i] += w[i - s]
    return w[n]


add(A, "hard", "In how many ways can you climb a staircase of 12 steps, taking steps of 1, 2 or 4 at a time?",
    stairs(12), "DP in Python")

# ---------------- unit conversions (12) ----------------
U = "unit_conversion"
add(U, "easy", "Convert 2.5 miles per hour into metres per second (1 mile = 1609.344 m). Round to three decimal places.",
    "%.3f" % (2.5 * 1609.344 / 3600), "Python float")
add(U, "medium", "A recipe needs 3 US cups. One US cup is 236.588 mL. How many litres is that? Round to three decimal places.",
    "%.3f" % (3 * 236.588 / 1000), "Python float")
add(U, "hard", "How many hectares is 12 acres? Use 1 acre = 43560 square feet, 1 foot = 0.3048 m, 1 hectare = 10000 square metres. Round to two decimal places.",
    "%.2f" % (12 * 43560 * 0.3048 ** 2 / 10000), "Python float")
add(U, "easy", "Convert 100.4 degrees Fahrenheit to kelvin. Give two decimal places.",
    "%.2f" % ((100.4 - 32) * 5 / 9 + 273.15), "(F-32)*5/9 + 273.15 in Python")
add(U, "hard", "How many minutes does light take to travel 1 astronomical unit, if 1 AU = 1.495978707e11 m and light moves at 299792458 m/s? Round to two decimal places.",
    "%.2f" % (1.495978707e11 / 299792458 / 60), "Python float")
add(U, "hard", "A car's fuel economy is 42 miles per US gallon. Convert to litres per 100 km (1 US gallon = 3.785411784 L, 1 mile = 1.609344 km). Round to one decimal place.",
    "%.1f" % (3.785411784 * 100 / (42 * 1.609344)), "Python float")
add(U, "hard", "A cylindrical tank has radius 0.6 m and height 2.5 m. How many litres does it hold? Use pi = 3.14159 and give the nearest whole number of litres.",
    round(3.14159 * 0.6 * 0.6 * 2.5 * 1000), "pi*r^2*h in m^3, times 1000, Python round")
add(U, "medium", "A barometer reads 29.92 inches of mercury (1 inHg = 3386.389 Pa). What is that pressure in kilopascals? Round to one decimal place.",
    "%.1f" % (29.92 * 3386.389 / 1000), "Python float")
add(U, "medium", "Sound travels at 343 m/s. Convert to knots (1 knot = 1.852 km/h), rounded to the nearest whole knot.",
    round(343 * 3.6 / 1.852), "343 m/s = 1234.8 km/h, divided by 1.852, Python round")
add(U, "hard", "A bucket holds 5 US gallons (1 US gallon = 3.785411784 L). How many complete 750 mL bottles can be filled from one full bucket?",
    int(5 * 3.785411784 // 0.75), "floor of litres / 0.75 in Python")
add(U, "hard", "How many kilocalories is 2.5 kilowatt-hours? (1 kWh = 3.6e6 J, 1 kcal = 4184 J). Round to the nearest whole number.",
    round(2.5 * 3.6e6 / 4184), "Python")
add(U, "hard", "A map has scale 1:25000. A path measures 14.6 cm on the map. Walking at 4.8 km/h, how many hours does the walk take? Round to two decimal places.",
    "%.2f" % (14.6 * 25000 / 100000 / 4.8), "14.6 cm * 25000 = 3.65 km, divided by 4.8 km/h")

# ---------------- code reasoning (20): outputs computed by running python3 ----------------
C = "code_reasoning"
code_items = [
    ("easy", "def f(x):\n    return x * 2 + 1\n\nprint(f(3) + f(4))"),
    ("easy", "print(-7 // 2, -7 % 2, int(-7 / 2))"),
    ("hard", "def add(item, bucket=[]):\n    bucket.append(item)\n    return len(bucket)\n\nadd(1)\nadd(2)\nprint(add(3))"),
    ("hard", "fs = [lambda: i for i in range(4)]\nprint(fs[1]() + fs[3]())"),
    ("medium", "s = 'abcdefghij'\nprint(s[-3:1:-2])"),
    ("hard", "print(5 & 3 | 8 ^ 2 << 1)"),
    ("hard", "d = {'a': 1, 'b': 2}\nd.update({'a': 3})\nd['c'] = d.pop('a')\nprint(list(d.items()))"),
    ("medium", "print(0.1 + 0.2 == 0.3, round(2.5), round(3.5), round(-0.5))"),
    ("hard", "def g():\n    try:\n        return 1\n    finally:\n        print('f', end=' ')\n\nprint(g())"),
    ("medium", "a = [1, 2, 3]\nb = a[:]\nc = a\nc.append(4)\nprint(len(a), len(b))"),
    ("hard", "print(sorted(['b', 'B', 'a', 'C'], key=str.lower)[2])"),
    ("hard", "total = 0\nfor i in range(2, 30):\n    for j in range(2, i):\n        if i % j == 0:\n            break\n    else:\n        total += i\nprint(total)"),
    ("hard", "def ways(n):\n    if n < 0:\n        return 0\n    if n == 0:\n        return 1\n    return ways(n-1) + ways(n-2) + ways(n-3)\n\nprint(ways(10))"),
    ("hard", "print(2 ** -2, 10 ** 2 ** 2 % 7)"),
    ("medium", "x = [3, 1, 2]\ny = x.sort()\nprint(y, x)"),
    ("medium", "print(1 < 2 > 1 == 1, 1 < 2 < 1)"),
    ("hard", "s = 'banana'\nprint(s.replace('an', 'AN', 1).count('A'))"),
    ("hard", "class C:\n    x = 1\n\nc = C()\nc.x += 1\nprint(C.x, c.x)"),
    ("hard", "def f(*args, **kw):\n    return len(args) + len(kw)\n\nprint(f(*[1, 2], *(3,), a=1, **{'b': 2}))"),
    ("hard", "import functools\n\n@functools.lru_cache(maxsize=None)\ndef h(n):\n    return n if n < 2 else h(n-1) * 2 - h(n-2)\n\nprint(h(20), h(5) % 7)"),
]
for diff, src in code_items:
    out = subprocess.run([sys.executable, "-I", "-c", src], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, (src, out.stderr)
    ans = " ".join(out.stdout.split())
    add(C, diff, "What exactly does this Python 3 program print? Give the exact printed output on one line.\n\n```python\n" + src + "\n```",
        ans, "computed by running the snippet with python3 -I (stdout captured)")

# ---------------- logic / ordering puzzles (14): brute force, unique answer asserted ----------------
L = "logic_order"


def solve_perm(names, cons, question):
    sols = []
    for perm in permutations(names):
        pos = {n: i + 1 for i, n in enumerate(perm)}
        if all(c(pos) for c in cons):
            sols.append(perm)
    answers = {question(p) for p in sols}
    assert len(sols) > 0 and len(answers) == 1, (len(sols), answers)
    return answers.pop(), len(sols)


def L_add(diff, prompt, names, cons, question):
    ans, n = solve_perm(names, cons, question)
    add(L, diff, prompt, ans, "brute force over %d orderings: %d solution(s), one answer" % (math.factorial(len(names)), n))


L_add("easy", "Five friends finished a race in places 1 to 5, with no ties. Ada finished ahead of Cy. Bo did not finish first. Bo finished ahead of Ada. Dee finished immediately after Eli. Cy finished fourth or fifth. Eli finished ahead of Ada. Who finished last?",
      ["Ada", "Bo", "Cy", "Dee", "Eli"],
      [lambda p: p["Ada"] < p["Cy"], lambda p: p["Bo"] != 1, lambda p: p["Dee"] == p["Eli"] + 1,
       lambda p: p["Cy"] in (4, 5), lambda p: p["Eli"] < p["Ada"], lambda p: p["Bo"] < p["Ada"]],
      lambda perm: perm[-1])
L_add("medium", "Four books stand left to right in positions 1 to 4: Red, Blue, Green, Gold (each used once). Blue is to the left of Gold. Green is directly next to Red. Red is not in position 1. Gold is not next to Red. Blue is in position 3. Which book is in position 2?",
      ["Red", "Blue", "Green", "Gold"],
      [lambda p: p["Blue"] < p["Gold"], lambda p: abs(p["Green"] - p["Red"]) == 1, lambda p: p["Red"] != 1,
       lambda p: abs(p["Gold"] - p["Red"]) != 1, lambda p: p["Blue"] == 3],
      lambda perm: perm[1])
L_add("hard", "Five houses stand in a row, numbered 1 to 5 from left to right, each a different colour: Yellow, Teal, Plum, Rust, Gray. Yellow is directly next to Teal. Plum is in a higher-numbered house than Rust. Gray is in house 1 or house 5. Teal is not next to Plum. Rust is in house 2. What colour is house 4?",
      ["Yellow", "Teal", "Plum", "Rust", "Gray"],
      [lambda p: abs(p["Yellow"] - p["Teal"]) == 1, lambda p: p["Plum"] > p["Rust"], lambda p: p["Gray"] in (1, 5),
       lambda p: abs(p["Teal"] - p["Plum"]) != 1, lambda p: p["Rust"] == 2],
      lambda perm: perm[3])
L_add("medium", "Five people present one each on Monday to Friday (positions 1 to 5 in that order): Ivo, Jun, Kai, Lia, Max. Lia presents the day after Ivo. Ivo presents on Tuesday. Max presents on Friday. Jun does not present on Wednesday. Kai presents after Jun. Who presents on Thursday?",
      ["Ivo", "Jun", "Kai", "Lia", "Max"],
      [lambda p: p["Lia"] == p["Ivo"] + 1, lambda p: p["Ivo"] == 2, lambda p: p["Max"] == 5, lambda p: p["Jun"] != 3, lambda p: p["Kai"] > p["Jun"]],
      lambda perm: perm[3])
L_add("hard", "Six cars are ranked by speed, position 1 fastest. Cars: Arc, Brio, Cosmo, Dart, Echo, Flux. Arc is faster than Dart. Echo is faster than Arc. Brio is not in the top two. Cosmo is faster than Flux. Dart is directly behind Cosmo. Which car is second fastest?",
      ["Arc", "Brio", "Cosmo", "Dart", "Echo", "Flux"],
      [lambda p: p["Arc"] < p["Dart"], lambda p: p["Echo"] < p["Arc"], lambda p: p["Brio"] > 2,
       lambda p: p["Cosmo"] < p["Flux"], lambda p: p["Dart"] == p["Cosmo"] + 1],
      lambda perm: perm[1])
L_add("hard", "Four animals occupy positions 1 to 4 in a line, each once: Ant, Bee, Cat, Dog. Exactly one of these four statements is true: (a) Ant is in position 1. (b) Cat is in position 3. (c) Bee is in position 2. (d) Dog is not in position 4. Bee is directly next to Dog. Cat is further right than Bee. Which animal is in position 4?",
      ["Ant", "Bee", "Cat", "Dog"],
      [lambda p: [p["Ant"] == 1, p["Cat"] == 3, p["Bee"] == 2, p["Dog"] != 4].count(True) == 1,
       lambda p: abs(p["Bee"] - p["Dog"]) == 1, lambda p: p["Cat"] > p["Bee"]],
      lambda perm: perm[3])
L_add("hard", "Three people are on a line of positions 1 to 3, each once: Eve, Fin, Gus. Eve is not in position 1 or 3 exactly when Fin is in position 2. Gus is directly next to Eve. Fin is not in position 3. Who is in position 1?",
      ["Eve", "Fin", "Gus"],
      [lambda p: (p["Eve"] not in (1, 3)) == (p["Fin"] == 2), lambda p: abs(p["Gus"] - p["Eve"]) == 1, lambda p: p["Fin"] != 3],
      lambda perm: perm[0])
L_add("hard", "Five girls are listed by height, position 1 tallest: Ann, Bea, Cal, Dot, Eve. Dot is shorter than Bea but taller than Eve. Cal is not the tallest. Ann is directly taller than Cal. Eve is not the shortest. How many girls are shorter than Ann?",
      ["Ann", "Bea", "Cal", "Dot", "Eve"],
      [lambda p: p["Bea"] < p["Dot"] < p["Eve"], lambda p: p["Cal"] != 1, lambda p: p["Ann"] + 1 == p["Cal"], lambda p: p["Eve"] != 5],
      lambda perm: sum(1 for x in perm if perm.index(x) > perm.index("Ann")))
L_add("medium", "Four tasks (Build, Paint, Test, Ship) each take one time slot from 1 to 4, each slot used once. Build is before Test. Ship is not in slot 4. Paint is in slot 2. Test is in slot 4. Ship is before Build. Which task is in slot 3?",
      ["Build", "Paint", "Test", "Ship"],
      [lambda p: p["Build"] < p["Test"], lambda p: p["Ship"] != 4, lambda p: p["Paint"] == 2, lambda p: p["Test"] == 4,
       lambda p: p["Ship"] < p["Build"]],
      lambda perm: perm[2])


def knights(names, statements, question):
    sols = []
    for combo in itertools.product([True, False], repeat=len(names)):
        truth = dict(zip(names, combo))
        if all(truth[s] == stmt(truth) for s, stmt in statements):
            sols.append(truth)
    qs = {question(t) for t in sols}
    assert len(sols) == 1 and len(qs) == 1, (len(sols), qs)
    return qs.pop(), len(sols)


ans, n = knights(["A", "B", "C"],
                 [("A", lambda t: not t["B"]), ("B", lambda t: not t["C"]),
                  ("C", lambda t: (not t["A"]) and (not t["B"]))],
                 lambda t: sum(t.values()))
add(L, "hard", "Each of A, B and C is either a knight (always tells the truth) or a knave (always lies). A says: 'B is a knave.' B says: 'C is a knave.' C says: 'A and B are both knaves.' How many of A, B and C are knights?",
    ans, "truth-table brute force over 8 assignments: %d consistent" % n)
ans, n = knights(["X", "Y", "Z"],
                 [("X", lambda t: t["Y"] == t["Z"]), ("Y", lambda t: not t["X"]), ("Z", lambda t: t["Y"])],
                 lambda t: sum(1 for v in t.values() if not v))
add(L, "hard", "Each of X, Y and Z is a knight (always tells the truth) or a knave (always lies). X says: 'Y and Z are the same kind.' Y says: 'X is a knave.' Z says: 'Y is a knight.' How many of X, Y and Z are knaves?",
    ans, "truth-table brute force over 8 assignments: %d consistent" % n)
sols = [(j, k, i) for i in range(5, 41) for j in range(5, 41) for k in range(5, 41)
        if k == 2 * j and i == j + 3 and i + j + k == 51 and len({i, j, k}) == 3]
assert len({s[1] for s in sols}) == 1, sols
add(L, "medium", "Three siblings have distinct whole-number ages between 5 and 40. Kit is twice Jay's age. Ivy is three years older than Jay. The three ages add up to 51. How old is Kit?",
    sols[0][1], "brute force over ages 5..40, %d solution(s)" % len(sols))
sols = [(p, c, l) for p in range(1, 31) for c in range(1, 31) for l in range(1, 31)
        if p + c + l == 41 and l == 2 * p + 1 and p < c and c > l and p > 5 and l < 14]
assert len({s[1] for s in sols}) == 1, sols
add(L, "hard", "Three items cost whole numbers of pounds between 1 and 30 inclusive: a pen, a cup and a lamp. Together they cost 41. The lamp costs twice the pen plus 1. The pen costs more than 5 pounds and the lamp costs less than 14. The pen costs less than the cup, and the cup costs more than the lamp. How many pounds does the cup cost?",
    sols[0][1], "brute force over 1..30 for each item, %d solution(s)" % len(sols))
# circular seating: six people around a round table, adjacency is mod 6
names = ["Ada", "Ben", "Cia", "Dov", "Eli", "Fay"]
sols = []
for perm in permutations(names):
    pos = {n: i for i, n in enumerate(perm)}

    def adj(a, b):
        return (pos[a] - pos[b]) % 6 in (1, 5)
    if ((not adj("Fay", "Cia")) and adj("Cia", "Dov") and pos["Eli"] == (pos["Fay"] + 3) % 6
            and (not adj("Ben", "Eli")) and pos["Ada"] != (pos["Dov"] + 2) % 6):
        sols.append(perm)
opp = {perm[(perm.index("Ben") + 3) % 6] for perm in sols}
assert len(sols) > 0 and len(opp) == 1, opp
add(L, "hard", "Six people sit around a round table, evenly spaced: Ada, Ben, Cia, Dov, Eli and Fay. Fay does not sit next to Cia. Cia sits next to Dov. Eli sits directly opposite Fay. Ben does not sit next to Eli. Ada is not two seats clockwise from Dov. Who sits directly opposite Ben?",
    opp.pop(), "brute force over 720 arrangements, %d solution(s), one answer" % len(sols))

# ---------------- long-context passage recall (14): inserted fact + distractor, est. 4K-20K tokens ----------------
P = "passage_recall"
SITES = ["Hallam Works", "Orrin Depot", "Vesk Ridge", "Calder Mill", "Torun Yard", "Mirlee Quay", "Dunmarrow Pass",
         "Sable Reach", "Pellin Annex", "Ostrow Basin", "Lenvar Works", "Quill Harbour", "Brask Terrace", "Feyne Lock"]
PEOPLE = ["Idris Vahl", "Marta Oolen", "Tobin Carrow", "Hesper Lund", "Joran Pike", "Selma Drey", "Anwen Corde", "Piet Rasmun"]
DEPTS = ["Water Works", "Harbour Board", "Rail Office", "Mill Registry", "Archive Unit", "Survey Bureau"]
SUBJ = ["The northern survey team", "The harbour authority", "The rail maintenance crew", "The regional archive",
        "The water board", "The school district", "The cooperative mill", "The coastal monitoring unit", "The fleet office"]
VERB = ["reviewed", "logged", "recalculated", "postponed", "audited", "inspected", "catalogued", "summarised", "re-costed"]
OBJ = ["the seasonal intake figures", "twelve tide gauges", "the minutes of the spring session", "a backlog of permit requests",
       "the quarterly freight totals", "the pump schedules for the lower district", "three drainage plans", "the apprenticeship roster",
       "the culvert inspection notes", "the grain moisture log", "the berth allocation table"]
TAIL = ["before the end of the month", "after a short delay caused by weather", "without any changes to the original budget",
        "and filed the results with the regional office", "pending a second reading next week", "according to the agreed timetable",
        "with two members absent", "once the new sensors were installed", "in line with the previous year's method"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}
PORTS = ["Calder Quay", "Brask Port", "Torun Wharf", "Ostrow Dock", "Feyne Landing"]


def filler_para(rng):
    sents = []
    for _ in range(rng.randint(4, 7)):
        s = "%s %s %s %s." % (rng.choice(SUBJ), rng.choice(VERB), rng.choice(OBJ), rng.choice(TAIL))
        if rng.random() < 0.3:
            s += " In %d, %d units were recorded across %d stations." % (rng.randint(1998, 2024), rng.randint(12, 980), rng.randint(2, 19))
        sents.append(s)
    return " ".join(sents)


def build_passage(seed, ktok, kind):
    rng = random.Random(seed)
    paras, size = [], 0
    while size < ktok * 4000:
        if rng.random() < 0.08:
            p = "Section %d.%d: %s" % (rng.randint(1, 9), rng.randint(1, 9), rng.choice(DEPTS))
        else:
            p = filler_para(rng)
        paras.append(p)
        size += len(p) + 2
    if kind == "code":
        site, other = rng.sample(SITES, 2)
        code = "%s-%04d-%s%s" % (rng.choice(["KQ", "VX", "MR", "TL"]), rng.randint(1000, 9999),
                                 rng.choice("ABCDEFGH"), rng.choice("JKLMNPRST"))
        fact = "The maintenance access code for %s is %s." % (site, code)
        dist = "The maintenance access code for %s is %s." % (other, code[:-1] + ("Z" if code[-1] != "Z" else "Y"))
        q = "What is the maintenance access code for %s?" % site
        ans = code
    elif kind == "number":
        port = rng.choice(PORTS)
        ordn = rng.choice([2, 3, 4, 5])
        kg = rng.randint(4000, 99000)
        fact = "The %s shipment to %s weighed %d kilograms." % (ORD[ordn], port, kg)
        dist = "The %s shipment to %s weighed %d kilograms." % (ORD[ordn - 1], port, kg + rng.randint(11, 900))
        q = "How many kilograms did the %s shipment to %s weigh?" % (ORD[ordn], port)
        ans = str(kg)
    elif kind == "date":
        person, other = rng.sample(PEOPLE, 2)
        dept = rng.choice(DEPTS)
        day, mon, yr = rng.randint(1, 28), rng.choice(MONTHS), rng.randint(2001, 2022)
        fact = "%s took office as deputy for the %s on %d %s %d." % (person, dept, day, mon, yr)
        dist = "%s took office as deputy for the %s on %d %s %d." % (other, dept, day % 28 + 1, mon, yr + 1)
        q = "On what date did %s take office as deputy for the %s? Give the date as day, month name, year." % (person, dept)
        ans = "%d %s %d" % (day, mon, yr)
    else:
        crate = "CR-%d" % rng.randint(100, 999)
        seal = "%s%d" % (rng.choice(["ZH", "PL", "NQ"]), rng.randint(10000, 99999))
        fact = "Crate %s carries seal %s." % (crate, seal)
        dist = "Crate %s carries seal %s." % (crate[:-1] + str((int(crate[-1]) + 3) % 10), seal[:-1] + "0")
        q = "What seal number is on crate %s?" % crate
        ans = seal
    pos = rng.randint(int(len(paras) * 0.3), int(len(paras) * 0.7))
    dpos = rng.randint(int(len(paras) * 0.1), int(len(paras) * 0.9))
    paras.insert(dpos, dist)
    paras.insert(pos, fact)
    body = "\n\n".join(paras)
    prompt = ("Read the report below and answer the question about it.\n\n=== REPORT ===\n" + body +
              "\n=== END REPORT ===\n\nQuestion: " + q)
    ver = ("generator inserted the fact at paragraph %d of %d (seed %d, kind %s, ~%dK tokens at 4 chars/token, "
           "not measured); a same-template distractor is at paragraph %d" % (pos, len(paras), seed, kind, ktok, dpos))
    return prompt, ans, ver


plan = [(4, "code"), (4, "number"), (8, "date"), (8, "crate"), (8, "code"), (12, "number"), (12, "date"),
        (12, "crate"), (16, "code"), (16, "number"), (16, "date"), (20, "crate"), (20, "code"), (20, "number")]
for i, (k, kind) in enumerate(plan):
    prompt, ans, ver = build_passage(1000 + i, k, kind)
    diff = "easy" if k <= 4 else ("medium" if k <= 8 else "hard")
    add(P, diff, prompt, ans, ver, token_need=16000)

# ---------------- harder items (added 14 Dec 2026): every answer is computed by the code here ----------------
import datetime as dt
from functools import reduce
from itertools import combinations, product
from math import gcd, isqrt


def lcm(a, b):
    return a * b // gcd(a, b)


def to_base(n, b, alphabet="0123456789ABCDEF"):
    out = ""
    while n:
        out = alphabet[n % b] + out
        n //= b
    return out or "0"


def digits(n):
    return [int(c) for c in str(n)]


def unique(seq, what):
    seq = list(seq)
    assert len(seq) == 1, (what, seq[:5], len(seq))
    return seq[0]


WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS_ = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]

# ---- exact big-integer arithmetic (bigint_arith)
BI = "bigint_arith"
add(BI, "hard", "Compute exactly: 123456789012345678 * 987654321 + 1000000000000 - 7 to the power 25. Give the integer.",
    123456789012345678 * 987654321 + 10 ** 12 - 7 ** 25, "Python exact integer arithmetic")
add(BI, "hard", "What is the sum of the decimal digits of 2 to the power 200?",
    sum(digits(2 ** 200)), "Python: sum of the digits of 2**200")
add(BI, "hard", "How many 1 bits are there in the binary representation of 3 to the power 50?",
    bin(3 ** 50).count("1"), "Python bin(3**50) counted")
add(BI, "hard", "What is the greatest common divisor of 2 to the power 90 minus 1 and 2 to the power 60 minus 1?",
    gcd(2 ** 90 - 1, 2 ** 60 - 1), "math.gcd (equals 2**30 - 1 by gcd(2^a-1, 2^b-1) = 2^gcd(a,b)-1)")
add(BI, "medium", "What is the least common multiple of the integers 1 through 30?",
    reduce(lcm, range(1, 31)), "Python: lcm folded over 1..30")
add(BI, "hard", "How many decimal digits does 7 to the power 777 have?",
    len(str(7 ** 777)), "Python len(str(7**777))")
add(BI, "hard", "What is 1^2 + 3^2 + 5^2 + ... + 1999^2, the sum of the squares of the first 1000 odd positive integers?",
    sum((2 * k - 1) ** 2 for k in range(1, 1001)), "Python sum over k = 1..1000 of (2k-1)^2")
add(BI, "medium", "How many integers n satisfy 1 <= n <= 1000000 and are divisible by 6, by 10 or by 15?",
    sum(1 for n in range(1, 1000001) if n % 6 == 0 or n % 10 == 0 or n % 15 == 0), "Python count over 1..10^6")
add(BI, "hard", "What is the product of all positive divisors of 360?",
    reduce(lambda a, b: a * b, [d for d in range(1, 361) if 360 % d == 0]), "Python product over the divisors of 360")
add(BI, "hard", "What is the integer part of the square root of 2 times 10 to the power 30, that is, floor(sqrt(2 x 10^30))?",
    isqrt(2 * 10 ** 30), "math.isqrt(2 * 10**30)")

# ---- modular arithmetic (modular)
MD = "modular"
add(MD, "hard", "What is 3 to the power 10^18 modulo 1000007? Give the remainder, from 0 to 1000006.",
    pow(3, 10 ** 18, 1000007), "Python pow(3, 10**18, 1000007)")
add(MD, "hard", "Find the unique x with 0 <= x < 3120 such that 17 * x leaves remainder 1 when divided by 3120. Give x.",
    unique([x for x in range(3120) if 17 * x % 3120 == 1], "inverse of 17 mod 3120"),
    "brute force over 0..3119: one solution")
add(MD, "hard", "What is the smallest positive integer that leaves remainder 2 when divided by 9, remainder 3 when divided by 11 and remainder 5 when divided by 13?",
    unique([x for x in range(1, 9 * 11 * 13 + 1) if x % 9 == 2 and x % 11 == 3 and x % 13 == 5], "CRT 9,11,13"),
    "brute force over 1..1287 (one full period of the three moduli): one solution")
add(MD, "hard", "What are the last four digits of 7 to the power 9999? Give exactly four digits, with leading zeros if there are any.",
    "%04d" % pow(7, 9999, 10000), "Python pow(7, 9999, 10000), printed with %04d")
add(MD, "medium", "What is the remainder when 2 to the power 1000 is divided by 97?",
    pow(2, 1000, 97), "Python pow(2, 1000, 97)")
add(MD, "hard", "How many integers x with 0 <= x <= 999 have x squared leaving remainder 1 when divided by 105?",
    sum(1 for x in range(1000) if (x * x - 1) % 105 == 0), "brute force over 0..999")
add(MD, "hard", "What is the multiplicative order of 3 modulo 101, that is, the smallest k >= 1 such that 3 to the power k leaves remainder 1 when divided by 101?",
    next(k for k in range(1, 101) if pow(3, k, 101) == 1), "brute force over k = 1..100")
add(MD, "hard", "How many integers k with 1 <= k <= 1000000 are coprime to 1000000 (their greatest common divisor with 1000000 is 1)?",
    sum(1 for k in range(1, 1000001) if gcd(k, 1000000) == 1), "brute force gcd count over 1..10^6 (Euler's totient of 10^6)")
add(MD, "hard", "What is 1234567 * 7654321 * 1111111 modulo 1000003?",
    1234567 * 7654321 * 1111111 % 1000003, "exact product then % 1000003 in Python")

# ---- calendar arithmetic, proleptic Gregorian (calendar)
CA = "calendar"
add(CA, "hard", "On which day of the week was 14 March 1789? Use the proleptic Gregorian calendar. Give the English weekday name.",
    WEEK[dt.date(1789, 3, 14).weekday()], "datetime.date(1789,3,14).weekday()")
add(CA, "hard", "How many days are there from 3 February 1901 to 17 September 2099, counting both of those days?",
    (dt.date(2099, 9, 17) - dt.date(1901, 2, 3)).days + 1, "datetime difference + 1")
add(CA, "hard", "What date is 10000 days after 1 January 2000? Give the date as YYYY-MM-DD.",
    (dt.date(2000, 1, 1) + dt.timedelta(days=10000)).isoformat(), "datetime + timedelta(10000)")
add(CA, "hard", "How many Fridays fall on the 13th of a month between 1 January 2027 and 31 December 2080, both days included?",
    sum(1 for y in range(2027, 2081) for m in range(1, 13) if dt.date(y, m, 13).weekday() == 4), "brute force over every 13th")
add(CA, "medium", "How many leap years are there from 1600 to 2400 inclusive? Use the Gregorian rule: divisible by 4, except centuries that are not divisible by 400.",
    sum(1 for y in range(1600, 2401) if (y % 4 == 0 and y % 100 != 0) or y % 400 == 0), "Gregorian rule over 1600..2400")
add(CA, "hard", "What is the date 2 to the power 20 days (1048576 days) after 1 January 1970? Give the date as YYYY-MM-DD.",
    (dt.date(1970, 1, 1) + dt.timedelta(days=2 ** 20)).isoformat(), "datetime + timedelta(2**20)")
add(CA, "hard", "On which weekday does day 100 of the year 2100 fall, if 1 January is day 1? Use the proleptic Gregorian calendar.",
    WEEK[(dt.date(2100, 1, 1) + dt.timedelta(days=99)).weekday()], "datetime 2100-01-01 + 99 days")
add(CA, "medium", "How many complete 7-day weeks fit between 1 January 2026 and 31 December 2030, counting both of those days?",
    ((dt.date(2030, 12, 31) - dt.date(2026, 1, 1)).days + 1) // 7, "(days inclusive) // 7")

# ---- short programs, output computed by running them (program_trace)
PT = "program_trace"
PROGS = [
    ("hard", "n = 27\nsteps = 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n    steps += 1\nprint(steps, n)"),
    ("hard", "a, b = 0, 1\nfor _ in range(200):\n    a, b = b, (a + b) % 1000\nprint(a, b)"),
    ("hard", "t = 0\nfor i in range(1, 30):\n    if i % 4 == 0:\n        continue\n    for j in range(i):\n        if j * i > 50:\n            break\n        t += j\nprint(t)"),
    ("medium", "s = ''\nfor i in range(12):\n    s = s[-3:] + str(i * i % 7)\nprint(s, len(s))"),
    ("hard", "def mk(k):\n    def f(x):\n        return x * k + 1\n    return f\n\nfs = [mk(i) for i in range(1, 6)]\nv = 2\nfor f in fs:\n    v = f(v)\nprint(v)"),
    ("hard", "x = -17\nfor k in range(1, 8):\n    x = (x * k) // 3 - k % 4\nprint(x)"),
    ("hard", "prog = [('push', 3), ('push', 4), ('add', None), ('dup', None), ('mul', None), ('push', 2), ('sub', None)] * 3\nst = []\nfor op, arg in prog:\n    if op == 'push':\n        st.append(arg)\n    elif op == 'add':\n        st.append(st.pop() + st.pop())\n    elif op == 'dup':\n        st.append(st[-1])\n    elif op == 'mul':\n        st.append(st.pop() * st.pop())\n    elif op == 'sub':\n        b = st.pop()\n        a = st.pop()\n        st.append(a - b)\nprint(st)"),
    ("hard", "flags = [True] * 60\nflags[0] = flags[1] = False\nfor i in range(2, 60):\n    if flags[i]:\n        for j in range(i * i, 60, i):\n            flags[j] = False\nprimes = [i for i in range(60) if flags[i]]\nprint(len(primes), sum(primes) % 97, primes[-3:])"),
    ("hard", "total = 0\nk = 1\nwhile True:\n    k = k * 3 % 101\n    if k == 1:\n        break\n    total += k\nprint(total, k)"),
    ("medium", "d = {}\nfor w in 'the cat sat on the mat the end'.split():\n    d[w] = d.get(w, 0) + len(w)\nprint(sorted(d.items())[:4])"),
]
for diff, src in PROGS:
    out = subprocess.run([sys.executable, "-I", "-c", src], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, (src, out.stderr)
    add(PT, diff, "What exactly does this Python 3 program print? Give the exact printed output on one line.\n\n```python\n"
        + src + "\n```", " ".join(out.stdout.split()), "computed by running the snippet with python3 -I (stdout captured)")

# ---- constraint search: brute force over a finite range, one answer asserted (constraint_search)
CS = "constraint_search"
sols = [n for n in range(1000, 10000) if len(set(digits(n))) == 4 and n % 7 == 0
        and digits(n)[0] == 2 * digits(n)[-1] and digits(n)[1] == 9 and sum(digits(n)) == 20]
add(CS, "hard", "Find the unique four-digit number whose four digits are all different, which is divisible by 7, whose first digit is twice its last digit, whose second digit is 9, and whose digits add up to 20. Give the number.",
    unique(sols, "four-digit puzzle"), "brute force over 1000..9999: %d solution(s)" % len(sols))
trip = [(a, b, c) for a in range(1, 38) for b in range(1, 38) for c in range(1, 38)
        if a + b + c == 37 and 5 * a + 10 * b + 25 * c == 500 and b == a + 5]
add(CS, "hard", "A purse holds exactly 37 coins, each a 5p, a 10p or a 25p coin, worth 5.00 pounds in total, with at least one coin of each kind. There are 5 more 10p coins than 5p coins. How many 25p coins are there?",
    unique([c for _, _, c in trip], "coin purse"), "brute force over counts 1..37: %d solution(s)" % len(trip))
add(CS, "hard", "How many non-negative integer solutions (a, b, c) satisfy 2a + 3b + 5c = 100?",
    sum(1 for a in range(51) for b in range(34) for c in range(21) if 2 * a + 3 * b + 5 * c == 100), "brute force over a<=50, b<=33, c<=20")
add(CS, "medium", "How many three-digit numbers have three different digits and a digit sum that is a multiple of 7?",
    sum(1 for n in range(100, 1000) if len(set(digits(n))) == 3 and sum(digits(n)) % 7 == 0), "brute force over 100..999")
add(CS, "hard", "How many perfect squares have exactly four digits and a digit sum of 13?",
    sum(1 for k in range(32, 100) if sum(digits(k * k)) == 13), "brute force over k with 1000 <= k*k <= 9999")
add(CS, "hard", "What is the smallest positive multiple of 11 that leaves remainder 4 when divided by 13 and whose digits add up to 19?",
    next(n for n in range(11, 10 ** 7, 11) if n % 13 == 4 and sum(digits(n)) == 19), "brute force over multiples of 11")
primes = [2, 3, 5, 7, 11, 13, 17, 19]
add(CS, "hard", "How many different sets of three distinct prime numbers below 20 have a sum of 30?",
    sum(1 for t in combinations(primes, 3) if sum(t) == 30), "brute force over the 3-subsets of the primes below 20")

# ---- long passages with planted facts and near-duplicate distractors (passage_recall, 8K-15K tokens)
P2 = "passage_recall"


def plant(rng, ktok, facts):
    paras, size = [], 0
    while size < ktok * 4000:
        if rng.random() < 0.08:
            p = "Section %d.%d: %s" % (rng.randint(1, 9), rng.randint(1, 9), rng.choice(DEPTS))
        else:
            p = filler_para(rng)
        paras.append(p)
        size += len(p) + 2
    for fact in facts:
        paras.insert(rng.randint(len(paras) // 10, len(paras) * 9 // 10), fact)
    return paras


def long_date(d):
    return "%d %s %d" % (d.day, MONTHS_[d.month - 1], d.year)


def passage_item(seed, ktok, kind):
    rng = random.Random(seed)
    if kind == "sum":
        port = rng.choice(PORTS)
        a, b = rng.sample([2, 3, 4, 5], 2)
        ka, kb = sorted(rng.sample(range(4000, 99000), 2), reverse=True)
        facts = ["The %s shipment to %s weighed %d kilograms." % (ORD[a], port, ka),
                 "The %s shipment to %s weighed %d kilograms." % (ORD[b], port, kb),
                 "The %s shipment to %s North weighed %d kilograms." % (ORD[a], port, ka + rng.randint(11, 900)),
                 "The %s shipment to %s North weighed %d kilograms." % (ORD[b], port, kb + rng.randint(11, 900))]
        q = "How many kilograms more did the %s shipment to %s weigh than the %s shipment to %s?" % (ORD[a], port, ORD[b], port)
        ans = str(ka - kb)
        what = "difference of two planted shipment weights (%d - %d)" % (ka, kb)
    elif kind == "days":
        name = "Pump %s%d" % (rng.choice("ABCDEFGH"), rng.randint(1, 30))
        d1 = dt.date(rng.randint(1995, 2015), rng.randint(1, 12), rng.randint(1, 28))
        d2 = d1 + dt.timedelta(days=rng.randint(200, 2500))
        e1 = d1 + dt.timedelta(days=rng.randint(-400, 400))
        e2 = e1 + dt.timedelta(days=rng.randint(200, 2500))
        facts = ["%s was commissioned on %s and decommissioned on %s." % (name, long_date(d1), long_date(d2)),
                 "%s%d was commissioned on %s and decommissioned on %s." % (name, rng.randint(0, 9), long_date(e1), long_date(e2))]
        q = "How many days was %s in service, counting from its commissioning date to its decommissioning date?" % name
        ans = str((d2 - d1).days)
        what = "date difference of the planted pump dates"
    else:
        gate = "Gate %d-%s" % (rng.randint(2, 30), rng.choice("ABCDEF"))
        code = "%s-%04d-%s" % (rng.choice(["KQ", "VX", "MR", "TL"]), rng.randint(1000, 9999), rng.choice("HMNPRST"))
        near = code[:-1] + ("Z" if code[-1] != "Z" else "Y")
        facts = ["The access code for %s is %s." % (gate, code),
                 "The access code for %s2 is %s." % (gate, near),
                 "The access code for %sX is %s." % (gate, code[:5] + str((int(code[5]) + 1) % 10) + code[6:])]
        q = "What is the access code for %s?" % gate
        ans = code
        what = "the code planted for the exact gate name; two near-name distractors"
    paras = plant(rng, ktok, facts)
    body = "\n\n".join(paras)
    prompt = ("Read the report below and answer the question about it.\n\n=== REPORT ===\n" + body +
              "\n=== END REPORT ===\n\nQuestion: " + q)
    ver = ("generator planted %d sentences (seed %d, kind %s, ~%dK tokens at 4 chars/token, not measured) at "
           "paragraphs %s of %d; the answer is %s" % (len(facts), seed, kind, ktok,
                                                    ", ".join(str(paras.index(f)) for f in facts), len(paras), what))
    return prompt, ans, ver


for i, (k, kind) in enumerate([(8, "sum"), (10, "days"), (12, "gate"), (15, "sum"), (8, "days"), (10, "gate"),
                               (12, "sum"), (15, "days")]):
    prompt, ans, ver = passage_item(2000 + i, k, kind)
    add(P2, "medium" if k <= 8 else "hard", prompt, ans, ver, token_need=16000)

# ---- counting over a generated list (counting)
CN = "counting"
xs = [1]
for _ in range(2000):
    xs.append(48271 * xs[-1] % 2147483647)
add(CN, "hard", "Let x0 = 1 and x(k+1) = (48271 * x(k)) mod 2147483647 for k = 0, 1, 2, and so on. How many of x1, x2, ..., x2000 are even numbers?",
    sum(1 for x in xs[1:] if x % 2 == 0), "Python loop over 2000 terms")
add(CN, "medium", "How many integers from 1 to 100000 inclusive contain the digit 7 at least once? (For example 7 and 1707 both count.)",
    sum(1 for n in range(1, 100001) if "7" in str(n)), "brute force over 1..100000")
add(CN, "hard", "How many integers from 1 to 10000 inclusive have exactly three different digits?",
    sum(1 for n in range(1, 10001) if len(set(str(n))) == 3), "brute force over 1..10000")
add(CN, "hard", "The decimal representations of the integers 1, 2, ..., 1000 are written out one after another. How many times does the digit 1 appear in total?",
    "".join(str(n) for n in range(1, 1001)).count("1"), "string count over the concatenation of 1..1000")
add(CN, "medium", "A list is made by L = [(i * i + 3 * i) % 17 for i in range(1, 501)]. How many entries of L are equal to 0?",
    sum(1 for v in [(i * i + 3 * i) % 17 for i in range(1, 501)] if v == 0), "Python list comprehension and count")
add(CN, "hard", "How many words of length 5 over the alphabet {a, b, c} start with the letter a and never have two equal letters next to each other?",
    sum(1 for w in product("abc", repeat=5) if w[0] == "a" and all(w[k] != w[k + 1] for k in range(4))),
    "brute force over the 243 words of length 5")
add(CN, "medium", "How many four-digit palindromes (numbers that read the same backwards) have digits that add up to 10?",
    sum(1 for n in range(1000, 10000) if str(n) == str(n)[::-1] and sum(digits(n)) == 10), "brute force over 1000..9999")
divcount = [0] * 5001
for i in range(1, 5001):
    for j in range(i, 5001, i):
        divcount[j] += 1
add(CN, "hard", "How many integers n with 1 <= n <= 5000 have an odd number of positive divisors?",
    sum(1 for n in range(1, 5001) if divcount[n] % 2 == 1), "divisor count by a sieve over 1..5000")

# ---- base conversion (base_convert)
BC = "base_convert"
add(BC, "hard", "Write 2024 in base 7. Then add up the digits of that base-7 numeral. What is the sum?",
    sum(digits(to_base(2024, 7))), "to_base(2024, 7) then the digit sum (in base 10)")
add(BC, "hard", "What is the base-5 numeral 1234 plus the base-8 numeral 777, written in base 10?",
    int("1234", 5) + int("777", 8), "Python int(s, base)")
add(BC, "hard", "What is the hexadecimal numeral 3FA9 minus the octal numeral 17777, both written in base 10?",
    int("3FA9", 16) - int("17777", 8), "Python int(s, base)")
add(BC, "hard", "Write 987654321 in hexadecimal. How many of its hexadecimal digits have a value of 9 or more (the digits 9, A, B, C, D, E, F)?",
    sum(1 for c in to_base(987654321, 16) if int(c, 16) >= 9), "to_base(n, 16) then the count of digits valued 9..15")

# ---------------- write ----------------
N_OLD = 80
N_NEW = 64
assert len(items) == N_OLD + N_NEW, len(items)
OUT_DIR = Path(__file__).resolve().parents[3] / "data" / "qdh_panel"
OUT_DIR.mkdir(parents=True, exist_ok=True)
with open(OUT_DIR / "panel.jsonl", "w", encoding="utf-8") as f:
    for i, it in enumerate(items, 1):
        f.write(json.dumps({"id": "d%03d" % i, **it}, ensure_ascii=False) + "\n")
print("wrote", len(items), "items to", OUT_DIR / "panel.jsonl")
print(Counter(it["category"] for it in items))
print(Counter(it["difficulty"] for it in items))
print(Counter(it["token_need"] for it in items))
