"""Upgraded High-`ic_drop` Core STEM Pillars (`code_v2`, `math_v2`, `science_v2`) for Primer v2.

Diagnosed from `model1-primer-v1`'s `OSAILABS/model1-quality-classifier-v1` audit:
  - `code` (`dv=1.792`, `86.9%` Goldilocks) and `math` (`dv=1.351`, `56.5%` Goldilocks) were
    already huge winners -> we keep them AND add Bug-Hunt/Repair (AST + unit-test verified!)
    and Self-Checking Multi-Step Reasoning!
  - `science` (`edu=3.133`, `dv=0.264`, `5.7%` Goldilocks) had low `ic_drop` because v1 docs
    were passive descriptive blurbs -> `science_v2` converts science into **diagnostic causal
    mysteries & quantitative prediction puzzles** with deterministic verified conclusions!
"""

from __future__ import annotations

import random
from typing import Any

from experiments.byte_patch_ncm.primer_gen.seeds import (
    PrimerSeed,
    sample_seed,
)
from experiments.primer_v2.grok_circuits import _V2_BANNED_HINT, _V2_NAMES, _V2_OPENINGS, _V2_PLACES

# ---------------------------------------------------------------------------
# Upgraded `code_v2`: Bug-Hunt & Repair (100% AST + Unit-Test Verified!)
# ---------------------------------------------------------------------------

_DEBUG_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "func_name": "count_peaks",
        "story": "counting strict local peaks in an elevation ridge log (elements strictly greater than both immediate neighbors)",
        "buggy_code": (
            "def count_peaks(vals):\n"
            "    total = 0\n"
            "    for i in range(len(vals)):\n"
            "        if vals[i] > vals[i - 1] and vals[i] > vals[i + 1]:\n"
            "            total += 1\n"
            "    return total"
        ),
        "bug_expl": "Looping over `range(len(vals))` accesses `vals[-1]` at i=0 and raises `IndexError` at `i = len(vals) - 1`; must loop over `range(1, len(vals) - 1)`.",
        "tests": [
            {"args": [[1, 3, 2, 5, 4]], "expected": 2},
            {"args": [[5, 4, 3, 2]], "expected": 0},
            {"args": [[1, 2]], "expected": 0},
            {"args": [[2, 5, 5, 2, 7, 1]], "expected": 1},
        ],
    },
    {
        "func_name": "longest_run",
        "story": "finding the length of the longest consecutive run of equal readings in a sensor log",
        "buggy_code": (
            "def longest_run(items):\n"
            "    if not items:\n"
            "        return 0\n"
            "    best = 1\n"
            "    cur = 1\n"
            "    for i in range(1, len(items)):\n"
            "        if items[i] == items[i - 1]:\n"
            "            cur += 1\n"
            "        else:\n"
            "            best = max(best, cur)\n"
            "            cur = 1\n"
            "    return best"
        ),
        "bug_expl": "If the longest run reaches the final element of the list, `best` is never updated after the loop ends; must return `max(best, cur)` or update `best` inside the matching branch.",
        "tests": [
            {"args": [[1, 1, 2, 2, 2]], "expected": 3},
            {"args": [[4, 4, 4, 4]], "expected": 4},
            {"args": [[]], "expected": 0},
            {"args": [[1, 2, 2, 1, 1, 1, 3]], "expected": 3},
        ],
    },
    {
        "func_name": "remove_below",
        "story": "returning a new list keeping only sensor values greater than or equal to a threshold",
        "buggy_code": (
            "def remove_below(nums, limit):\n"
            "    out = list(nums)\n"
            "    for x in out:\n"
            "        if x < limit:\n"
            "            out.remove(x)\n"
            "    return out"
        ),
        "bug_expl": "Mutating `out` with `.remove(x)` while iterating over `out` shifts indices left and silently skips adjacent items below `limit`! Use a clean list comprehension `[x for x in nums if x >= limit]`.",
        "tests": [
            {"args": [[1, 2, 3, 10, 2, 1, 8], 5], "expected": [10, 8]},
            {"args": [[1, 1, 1], 2], "expected": []},
            {"args": [[5, 6, 7], 5], "expected": [5, 6, 7]},
            {"args": [[], 3], "expected": []},
        ],
    },
    {
        "func_name": "second_largest",
        "story": "finding the second largest DISTINCT integer in a list (or None if fewer than two distinct values exist)",
        "buggy_code": (
            "def second_largest(nums):\n"
            "    if len(nums) < 2:\n"
            "        return None\n"
            "    s = sorted(nums)\n"
            "    return s[-2]"
        ),
        "bug_expl": "When the maximum appears multiple times (e.g. `[9, 9, 4]`), `sorted(nums)[-2]` wrongly returns the duplicate maximum `9` instead of `4`! Must deduplicate (`sorted(set(nums))`) and check `len(uniq) >= 2`.",
        "tests": [
            {"args": [[9, 9, 4, 2]], "expected": 4},
            {"args": [[5, 5, 5]], "expected": None},
            {"args": [[-10, -3, -3, -7]], "expected": -7},
            {"args": [[8]], "expected": None},
        ],
    },
    {
        "func_name": "binary_search_first",
        "story": "returning the FIRST index of `target` in a sorted list (or -1 if absent)",
        "buggy_code": (
            "def binary_search_first(arr, target):\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1"
        ),
        "bug_expl": "Returning immediately on `arr[mid] == target` can return a middle duplicate instead of the leftmost occurrence; record `ans = mid` and continue searching left (`hi = mid - 1`).",
        "tests": [
            {"args": [[1, 2, 2, 2, 5, 9], 2], "expected": 1},
            {"args": [[3, 3, 3, 3], 3], "expected": 0},
            {"args": [[1, 4, 7], 5], "expected": -1},
            {"args": [[], 1], "expected": -1},
        ],
    },
    {
        "func_name": "is_balanced_brackets",
        "story": "checking whether a string containing `()`, `[]`, and `{}` has properly nested and matched brackets",
        "buggy_code": (
            "def is_balanced_brackets(s):\n"
            "    return s.count('(') == s.count(')') and s.count('[') == s.count(']') and s.count('{') == s.count('}')"
        ),
        "bug_expl": "Counting opens vs closes ignores nesting order and wrongly accepts `'([)]'` or `')('`! Must use an explicit LIFO stack matching each closer to the top opener.",
        "tests": [
            {"args": ["({[]})"], "expected": True},
            {"args": ["([)]"], "expected": False},
            {"args": [")("], "expected": False},
            {"args": ["(([]))"], "expected": True},
            {"args": ["(["], "expected": False},
        ],
    },
    {
        "func_name": "merge_intervals",
        "story": "merging overlapping inclusive `[start, end]` time intervals into sorted non-overlapping intervals",
        "buggy_code": (
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    res = [list(intervals[0])]\n"
            "    for s, e in intervals[1:]:\n"
            "        if s <= res[-1][1]:\n"
            "            res[-1][1] = e\n"
            "        else:\n"
            "            res.append([s, e])\n"
            "    return res"
        ),
        "bug_expl": "Two bugs: (1) fails to sort intervals by start time first, and (2) overwrites `res[-1][1] = e` instead of `max(res[-1][1], e)`, which shrinks the merged range when `[1, 10]` absorbs `[2, 5]`!",
        "tests": [
            {"args": [[[1, 10], [2, 5], [12, 15]]], "expected": [[1, 10], [12, 15]]},
            {"args": [[[5, 8], [1, 6]]], "expected": [[1, 8]]},
            {"args": [[[1, 2], [2, 4], [5, 7]]], "expected": [[1, 4], [5, 7]]},
            {"args": [[]], "expected": []},
        ],
    },
    {
        "func_name": "max_subarray_sum",
        "story": "computing the maximum sum of any non-empty contiguous slice of integers (including all-negative inputs)",
        "buggy_code": (
            "def max_subarray_sum(nums):\n"
            "    best = 0\n"
            "    cur = 0\n"
            "    for x in nums:\n"
            "        cur = max(0, cur + x)\n"
            "        best = max(best, cur)\n"
            "    return best"
        ),
        "bug_expl": "Initializing `best = 0` and clamping `cur = max(0, cur + x)` wrongly returns `0` for all-negative lists like `[-5, -2, -8]` instead of `-2`; initialize `best = cur = nums[0]` and use `cur = max(x, cur + x)`.",
        "tests": [
            {"args": [[-5, -2, -8]], "expected": -2},
            {"args": [[1, -3, 4, -1, 2, 1, -5, 4]], "expected": 6},
            {"args": [[-1]], "expected": -1},
            {"args": [[3, 2, -1, 4]], "expected": 8},
        ],
    },
    {
        "func_name": "rotate_right",
        "story": "rotating a list to the right by `k` steps (handling `k > len(items)` and empty lists cleanly)",
        "buggy_code": (
            "def rotate_right(items, k):\n"
            "    return items[-k:] + items[:-k]"
        ),
        "bug_expl": "When `k == 0`, `items[-0:]` returns the entire list twice! When `k > len(items)` or `items` is empty, slicing without `k = k % len(items)` gives the wrong rotation.",
        "tests": [
            {"args": [[1, 2, 3, 4], 0], "expected": [1, 2, 3, 4]},
            {"args": [[1, 2, 3, 4], 6], "expected": [3, 4, 1, 2]},
            {"args": [[10, 20, 30], 1], "expected": [30, 10, 20]},
            {"args": [[], 3], "expected": []},
        ],
    },
    {
        "func_name": "prefix_sums_range",
        "story": "returning the inclusive sum `nums[left..right]` for every `(left, right)` query using O(n + q) prefix sums",
        "buggy_code": (
            "def prefix_sums_range(nums, queries):\n"
            "    pref = []\n"
            "    s = 0\n"
            "    for x in nums:\n"
            "        s += x\n"
            "        pref.append(s)\n"
            "    return [pref[r] - pref[l] for l, r in queries]"
        ),
        "bug_expl": "`pref[r] - pref[l]` drops `nums[l]` and breaks at `l == 0`; prepend a leading `0` so `pref[i]` is the sum of the first `i` elements, then `pref[r + 1] - pref[l]` is exact for all `l >= 0`.",
        "tests": [
            {"args": [[2, 5, 1, 4], [(0, 2), (1, 3), (2, 2)]], "expected": [8, 10, 1]},
            {"args": [[10], [(0, 0)]], "expected": [10]},
            {"args": [[-3, 7, -2, 5], [(0, 3), (1, 2)]], "expected": [7, 5]},
        ],
    },
)


def make_code_v2_seed(rng: random.Random, idx: int, *, tier: str | None = None) -> PrimerSeed:
    """Mix v1's diverse AST-verified algorithms (60%) with Bug-Hunt/Repair diagnostics (40%)."""
    t = tier or rng.choices(["T0", "T1", "T2"], weights=[0.25, 0.40, 0.35], k=1)[0]
    if rng.random() < 0.60:
        sd = sample_seed(rng, idx, pillar="code", tier=t)
        sd.pillar = "code_v2"
        return sd

    tpl = rng.choice(_DEBUG_TEMPLATES)
    name, name2 = rng.sample(_V2_NAMES, 2)
    place = rng.choice(_V2_PLACES)
    opening = rng.choice(_V2_OPENINGS)
    fn = tpl["func_name"]
    prompt = (
        f"Write a crystal-clear plain-English debugging & repair walkthrough (260-420 words) set at {place} "
        f"where {name} and {name2} diagnose a subtle bug in `{fn}` ({tpl['story']}).\n\n"
        f"Buggy prototype:\n```python\n{tpl['buggy_code']}\n```\n"
        f"Root cause to uncover: {tpl['bug_expl']}\n\n"
        f"Guidelines:\n"
        f"- {opening}\n"
        f"- First, trace a concrete failing input line by line to expose the exact failure mode.\n"
        f"- Explain the invariant needed to fix it cleanly.\n"
        f"- Present ONE clean, self-contained corrected `def {fn}(...)` inside a ```python ... ``` block "
        f"(using standard Python builtins only, no imports) and verify it on the failing edge case.\n"
        f"- Include ONLY the repaired function inside the final ```python ... ``` block (describe the buggy line in prose "
        f"or inline text so there is only ONE `def {fn}` code block, the corrected one).\n"
        f"{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"code2_dbg_{t}_{idx}",
        pillar="code_v2",
        difficulty_tier=t,
        topic=f"debug_{fn}",
        prompt=prompt,
        verify_kind="code",
        verify_meta={"func_name": fn, "tests": tpl["tests"]},
    )


# ---------------------------------------------------------------------------
# Upgraded `science_v2`: Diagnostic Causal Mysteries & Quantitative Predictions!
# ---------------------------------------------------------------------------

_SCIENCE_DIAGNOSTICS: tuple[dict[str, Any], ...] = (
    {
        "field": "physics",
        "topic": "floating_ice_level",
        "mystery": "A glass is filled to the brim with cold water and a large floating ice cube sticks above the rim. As the ice melts completely at room temperature, does the water overflow, drop, or stay at the exact same level?",
        "mechanism": "By Archimedes' principle, a floating ice cube displaces a volume of liquid water whose weight equals the weight of the entire ice cube. When melted, the ice turns into that exact weight—and therefore exact volume—of liquid water, filling the submerged cavity precisely.",
        "expected": "stays the same",
        "distractors": ["overflows", "drops"],
    },
    {
        "field": "physics",
        "topic": "metal_vs_wood_touch",
        "mystery": "A wooden workbench and a steel vise have sat overnight in the exact same 18°C workshop, yet the steel feels sharply colder to the bare hand. Which object actually has a lower temperature—steel, wood, or neither?",
        "mechanism": "Both are in thermal equilibrium with the room at 18°C. Steel has far higher thermal conductivity than wood, so it draws heat away from 37°C skin much faster; human thermoreceptors sense heat flux out of the skin, not absolute temperature.",
        "expected": "neither",
        "distractors": ["steel", "wood"],
    },
    {
        "field": "physics",
        "topic": "boiling_pot_lid",
        "mystery": "A pot of pure water is already at a rolling boil at sea level. Turning the stove flame from medium to maximum makes bubbles form faster, but does the water's temperature rise, fall, or stay constant?",
        "mechanism": "At 1 atmosphere, liquid water cannot exceed 100°C; all extra heat input goes into the latent heat of vaporization converting liquid water into steam faster rather than raising liquid temperature.",
        "expected": "stays constant",
        "distractors": ["rises", "falls"],
    },
    {
        "field": "physics",
        "topic": "vacuum_fall",
        "mystery": "Inside an evacuated glass drop tube with zero air resistance, a solid lead ball and a dry goose feather are released simultaneously from the exact same height. Which reaches the floor first—lead, feather, or both together?",
        "mechanism": "Gravitational force is proportional to mass (F = mg), and inertial resistance to acceleration is also proportional to mass (a = F/m = g), so mass cancels identically in vacuum.",
        "expected": "both together",
        "distractors": ["lead", "feather"],
    },
    {
        "field": "physics",
        "topic": "series_vs_parallel_bulbs",
        "mystery": "Two identical workshop lamps are wired in parallel across a constant-voltage battery, and one bulb burns out. Does the remaining bulb become brighter, dimmer, or stay the same brightness?",
        "mechanism": "In a parallel circuit connected to an ideal constant-voltage source, each branch sees the full battery voltage independently. Opening one branch leaves the voltage and current across the remaining branch unchanged.",
        "expected": "stays the same",
        "distractors": ["brighter", "dimmer"],
    },
    {
        "field": "physics",
        "topic": "lever_mechanical_advantage",
        "mystery": "To lift a 120 kg stone block using a balanced pry bar with the fulcrum placed 0.5 meters from the stone and 2.5 meters from your hands, what minimum downward force-equivalent mass (in kg) must you apply?",
        "mechanism": "Torque balance requires Load * d_load = Effort * d_effort -> 120 * 0.5 = Effort * 2.5 -> 60 / 2.5 = 24 kg equivalent (mechanical advantage = 2.5 / 0.5 = 5, trading 5x hand distance for 5x less force).",
        "expected": "24",
        "distractors": ["60", "30", "48", "120"],
        "verify_kind": "math",
    },
    {
        "field": "physics",
        "topic": "echo_distance",
        "mystery": "Standing before a steep granite cliff on a cool day (sound speed 340 m/s), a hiker claps once and hears the echo return exactly 3 seconds later. How many meters away is the cliff?",
        "mechanism": "The sound wave travels to the cliff AND back (round trip = 340 * 3 = 1020 meters). Dividing by 2 gives the one-way distance to the cliff: 510 meters.",
        "expected": "510",
        "distractors": ["1020", "340", "170"],
        "verify_kind": "math",
    },
    {
        "field": "chemistry",
        "topic": "salt_ice_melting",
        "mystery": "Sprinkling rock salt onto 0°C ice on a winter walkway melts the ice into cold brine. Does the melting mixture immediately warm up or cool down below 0°C?",
        "mechanism": "Dissolved sodium and chloride ions disrupt the crystal lattice equilibrium (freezing-point depression), forcing ice to melt; because melting is endothermic (absorbs latent heat of fusion from the mixture itself), the brine cools sharply below 0°C.",
        "expected": "cools down",
        "distractors": ["warms up"],
    },
    {
        "field": "chemistry",
        "topic": "catalyst_equilibrium",
        "mystery": "Adding a solid platinum catalyst to a reversible gas reaction makes it reach equilibrium ten times faster. Does the catalyst increase the final equilibrium yield, decrease it, or leave it unchanged?",
        "mechanism": "A catalyst lowers the activation-energy barrier equally for both the forward and reverse pathways, speeding up both rates identically without changing the free-energy difference between reactants and products.",
        "expected": "unchanged",
        "distractors": ["increases", "decreases"],
    },
    {
        "field": "chemistry",
        "topic": "soap_micelle",
        "mystery": "Rinsing an oily skillet with plain water leaves grease clinging to the pan, whereas adding a drop of dish soap lifts the oil right into the rinse water. Which end of a soap molecule embeds inside the oil droplet—the hydrophobic tail or the hydrophilic head?",
        "mechanism": "Soap molecules are amphiphilic: nonpolar hydrophobic hydrocarbon tails dissolve into nonpolar oil droplets while polar hydrophilic heads face outward into polar water, forming water-soluble micelles.",
        "expected": "hydrophobic tail",
        "distractors": ["hydrophilic head"],
    },
    {
        "field": "biology",
        "topic": "antibiotic_vs_virus",
        "mystery": "A patient has a verified influenza virus infection. Standard penicillin kills microbes by blocking peptidoglycan cell-wall synthesis during division. Will penicillin clear the influenza virus—yes or no?",
        "mechanism": "Viruses have no cell walls, no peptidoglycan, and no independent cell-wall synthesis machinery; they hijack host cellular machinery, so cell-wall-targeting antibiotics like penicillin have zero effect on them.",
        "expected": "no",
        "distractors": ["yes"],
    },
    {
        "field": "biology",
        "topic": "earth_seasons_cause",
        "mystery": "Earth actually reaches its closest orbital distance to the Sun (perihelion) in early January, yet January is the coldest month in the Northern Hemisphere. What primarily drives the seasons—orbital distance or axial tilt?",
        "mechanism": "Earth's 23.4-degree axial tilt controls both the solar incidence angle (spreading sunlight over a larger ground area in winter) and day length, vastly outweighing the tiny ~3.3% eccentricity distance change.",
        "expected": "axial tilt",
        "distractors": ["orbital distance"],
    },
    {
        "field": "computing",
        "topic": "binary_search_steps",
        "mystery": "An alphabetized archive holds exactly 1,024 folders. In the worst case, how many comparisons does binary search need to either find a folder or prove it is missing (checking 1,024 -> 512 -> ... -> 1)?",
        "mechanism": "Each comparison halves the remaining interval. Since 2^10 = 1024, halving 10 times narrows 1024 items down to 1 item, and 1 final check verifies that last item (or 10 halvings + 1 = 11 worst-case checks; wait: let's ask specifically how many halvings reduce 1024 to 1 -> 10!).",
        "expected": "10",
        "distractors": ["512", "1024", "5", "20"],
        "verify_kind": "math",
    },
    {
        "field": "computing",
        "topic": "parity_bit_catch",
        "mystery": "A noisy telegraph sends 7 data bits plus 1 even-parity check bit so every valid 8-bit packet has an even number of ones. If a storm flips exactly TWO bits in the same packet, will this single parity check detect the error—yes or no?",
        "mechanism": "Flipping any two bits changes the count of ones by +2, 0, or -2, preserving even parity! A single parity bit detects any odd number of bit flips (1, 3, 5...) but is blind to even numbers of flips.",
        "expected": "no",
        "distractors": ["yes"],
    },
    {
        "field": "earth_space",
        "topic": "mountain_boiling_point",
        "mystery": "A trail crew boils pasta at a 3,000-meter mountain pass where atmospheric air pressure is much lower than at sea level. Does water boil at a higher temperature or a lower temperature than 100°C?",
        "mechanism": "Boiling occurs when water's vapor pressure equals the surrounding ambient air pressure. Lower mountain air pressure is matched at a lower vapor pressure—so water boils around 90°C, meaning pasta takes longer to cook.",
        "expected": "lower",
        "distractors": ["higher"],
    },
    {
        "field": "physics",
        "topic": "boat_rock_pond",
        "mystery": "A heavy iron anchor sits inside a wooden rowboat floating in a small walled pond. If the rower drops the anchor overboard so it sinks to the bottom, does the pond's water level rise, fall, or stay the same?",
        "mechanism": "Inside the boat, the dense anchor displaces a volume of water equal to its WEIGHT (which is ~7.8x the anchor's own volume!). Once submerged at the bottom, it displaces only its own physical VOLUME—much less water—so the pond level falls!",
        "expected": "falls",
        "distractors": ["rises", "stays the same"],
    },
)


def make_science_v2_seed(rng: random.Random, idx: int, *, tier: str | None = None) -> PrimerSeed:
    """High-`ic_drop` diagnostic causal science puzzles & quantitative experiments."""
    t = tier or rng.choices(["T0", "T1", "T2"], weights=[0.30, 0.45, 0.25], k=1)[0]
    item = rng.choice(_SCIENCE_DIAGNOSTICS)
    name, name2 = rng.sample(_V2_NAMES, 2)
    place = rng.choice(_V2_PLACES)
    opening = rng.choice(_V2_OPENINGS)
    vk = str(item.get("verify_kind", "logic"))

    # Slightly refine binary_search_steps wording so 10 is unambiguous
    mystery = str(item["mystery"])
    if item["topic"] == "binary_search_steps":
        mystery = (
            "An alphabetized archive holds exactly 1,024 numbered folders. If each binary-search step cuts the "
            "remaining candidate range exactly in half, how many halvings reduce 1,024 candidates down to a single folder?"
        )

    prompt = (
        f"Write a sharp, investigative plain-English science mystery & causal proof (260-400 words) set at {place} "
        f"where {name} and {name2} test a counterintuitive scientific puzzle.\n"
        f"Puzzle: {mystery}\n"
        f"Verified physical mechanism: {item['mechanism']}\n"
        f"Verified Answer: {item['expected']}.\n"
        f"{opening} Have one character first state the tempting intuitive misconception, then use a crisp "
        f"thought experiment and micro-to-macro causal chain to falsify the misconception and prove the true outcome. "
        f"End with a concrete testable prediction and the exact final line:\n"
        f"Final Answer: {item['expected']}\n{_V2_BANNED_HINT}"
    )
    return PrimerSeed(
        seed_id=f"sci2_{item['topic']}_{t}_{idx}",
        pillar="science_v2",
        difficulty_tier=t,
        topic=f"sci2_{item['field']}_{item['topic']}",
        prompt=prompt,
        verify_kind=vk,
        verify_meta={"expected": str(item["expected"]), "distractors": list(item["distractors"])},
    )


def make_math_v2_seed(rng: random.Random, idx: int, *, tier: str | None = None) -> PrimerSeed:
    """Upgraded v1 math skeletons + explicit sanity-check & back-substitution self-verification."""
    t = tier or rng.choices(["T0", "T1", "T2"], weights=[0.30, 0.40, 0.30], k=1)[0]
    sd = sample_seed(rng, idx, pillar="math", tier=t)
    sd.pillar = "math_v2"
    # Upgrade prompt to require explicit back-substitution / sanity check before Final Answer!
    sd.prompt = sd.prompt.replace(
        "End with a clear final line",
        "After reaching your answer, explicitly verify it by plugging it back into the original story conditions "
        "to confirm zero arithmetic slips. End with a clear final line",
    )
    return sd
