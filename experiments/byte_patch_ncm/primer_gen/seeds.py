"""Combinatorial seed matrices & deterministic programmatic skeletons for RFC 0001.

Constructs maximally diverse, zero-slop prompts across 5 pillars (`prose`, `math`, `code`,
`science`, `logic`) and 3 internal difficulty tiers (`T0` Pure Plain English -> `T1`
English-Symbol Bridge -> `T2` Structured Formal Handoff).

Strict anti-leakage guarantee:
  - Entity, variable, and scenario pools are disjoint from the 160-prompt OOD reasoning eval
    in `experiments/seed_v0_cpt/train_base_rl.py`.
  - Math, Code, and Logic pillars carry exact deterministic ground truth (`expected_answer`,
    `code_tests`, `func_name`) verified after LLM rendering.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

PILLAR_WEIGHTS: dict[str, float] = {
    "prose": 0.20,
    "math": 0.25,
    "code": 0.25,
    "science": 0.15,
    "logic": 0.15,
}

TIER_WEIGHTS: dict[str, float] = {
    "T0": 0.40,
    "T1": 0.35,
    "T2": 0.25,
}

# Disjoint everyday names (zero overlap with train_base_rl._OOD_ENTITIES)
_NAMES: tuple[str, ...] = (
    "Maya", "Liam", "Nora", "Owen", "Tessa", "Caleb", "Hana", "Leo", "Clara", "Sam",
    "Priya", "Eli", "Rosa", "Jude", "Mina", "Theo", "Anya", "Ben", "Sora", "Dan",
    "Iris", "Noah", "Zara", "Max", "Elena", "Omar", "Lucy", "Kai", "Vera", "Hugo",
    "Talia", "Jack", "Nadia", "Cole", "Freya", "Gabe", "Yuki", "Paul", "Lina", "Evan",
    "Amina", "Mark", "Cora", "Ryan", "Sonia", "Drew", "Kira", "Luke", "Ada", "Finn",
)

_PLACES: tuple[str, ...] = (
    "a neighborhood bakery", "a community garden", "a small wooden workshop", "a harbor dock",
    "a mountain weather station", "a local library", "a bicycle repair shop", "a greenhouse",
    "a train depot", "a river ferry", "a town observatory", "a pottery studio",
    "a hillside orchard", "a coastal lighthouse", "a printing press", "a trail camp",
    "a science classroom", "a music rehearsal room", "a hardware store", "a weekend market",
)

_OPENING_RULES: tuple[str, ...] = (
    "Start directly with a concrete physical detail or action.",
    "Start with a crisp one-sentence question that immediately sets up the idea.",
    "Start mid-scene with a specific person noticing something unexpected.",
    "Start with a clear contrast between two familiar everyday things.",
    "Start with a practical mistake someone makes and how they figure it out.",
    "Start with a direct observation from nature or daily craft.",
    "Start with a short spoken line of dialogue between two people working together.",
    "Start with a surprising measurement or tiny puzzle noticed on a busy afternoon.",
)

_SEASON_MOODS: tuple[str, ...] = (
    "on a crisp autumn morning",
    "during a steady spring drizzle",
    "late on a humid summer afternoon",
    "before dawn on a frosty winter day",
    "just as afternoon sunlight hits the workbench",
    "during a quiet evening shift",
    "on a breezy Saturday morning",
    "after a brief afternoon thunderstorm",
)

_CODE_SETTINGS: tuple[str, ...] = (
    "temperature logs from a greenhouse",
    "daily bread tallies at a neighborhood bakery",
    "book return records at a town library",
    "trail elevation markers from a weekend hike",
    "bicycle parts inventory at a repair shop",
    "water-level readings along a river dock",
    "pottery kiln readings in a craft studio",
    "harvest weights from a community garden",
    "practice quiz scores in a study group",
    "bus arrival times at a transit depot",
    "rainfall measurements at a hillside station",
    "ticket orders for a neighborhood play",
    "seed packet counts for spring planting",
    "wind speed notes from a coastal lighthouse",
    "rehearsal schedules for a community band",
    "solar panel voltage checks on a barn roof",
)

_CODE_ANGLES: tuple[str, ...] = (
    "Walk through the idea in plain English first, write the clean Python function, and trace one concrete input step by step.",
    "Frame it as a practical mini-story where a helper notices an edge case before writing the clean Python function and verifying it by hand.",
    "Explain why a simple brute-force guess could trip on edge cases, present the clean Python function, and test it on a normal input plus a tricky edge case.",
    "Write it as a lively two-person pair-programming walkthrough in plain English, including the final Python function and a clear line-by-line trace.",
)

_BANNED_PHRASES_HINT = (
    "Never start with 'Once upon a time', 'In a world', 'Imagine', 'Picture this', "
    "'In today's', 'Let's dive', 'Certainly', 'Sure', or 'Here is'. Output ONLY the story or lesson "
    "text itself with no meta-commentary."
)

# ---------------------------------------------------------------------------
# Pillar 1: Transferable Plain-English Prose (20%)
# ---------------------------------------------------------------------------

_PROSE_TOPICS: tuple[str, ...] = (
    "baking sourdough bread from flour, water, and patience",
    "mending a loose bicycle chain before a steep ride",
    "reading cloud shapes to tell if afternoon rain is coming",
    "organizing a shared toolbox so every wrench is easy to find",
    "building a sturdy wooden birdhouse with measured cuts",
    "planning a vegetable bed with companion crops",
    "restoring an old mechanical clock that runs too fast",
    "binding a handmade notebook with linen thread",
    "navigating a foggy harbor using buoy bells and a compass",
    "tuning a guitar by ear using matching string pitches",
    "sorting donated books into clear sections at a town library",
    "packing a lightweight backpack for a three-day ridge hike",
    "learning why dry firewood burns cleaner than green wood",
    "preserving autumn apples as dried rings and spiced cider",
    "repairing a leaky garden hose with a brass coupler",
    "sketching an accurate floor plan before moving heavy furniture",
    "balancing a canoe evenly across a windy lake",
    "brewing tea at different water temperatures for flavor",
    "tracking migrating songbirds in a field journal",
    "glazing clay bowls so they survive a hot kiln",
    "planning a neighborhood block dinner on a tight schedule",
    "sharpening a kitchen knife at a steady angle on a whetstone",
    "building a small rain barrel with a mesh leaf screen",
    "tracing a rattling sound in an old radiator pipe",
    "keeping bees calm while inspecting honeycomb frames",
    "sealing drafts around winter windows with weatherstripping",
    "mapping safe bicycle lanes across a busy town",
    "teaching a younger sibling how to read a paper trail map",
    "drying herbs in small tied bundles near a warm attic beam",
    "comparing hand-sewn hems with machine-stitched seams",
    "choosing the right soil mix for clay pots on a sunny balcony",
    "writing clear step-by-step instructions for a new volunteer",
    "keeping a boat hull clean so it glides smoothly through water",
    "testing two different knots to see which holds wet rope better",
    "setting up a quiet reading corner with warm natural light",
    "budgeting supplies for a weekend mural project",
    "saving rainwater during a dry summer for young saplings",
    "listening for early signs of wear in a sewing machine",
    "recording family recipes with exact weights instead of guesses",
    "keeping cast-iron pans seasoned so food never sticks",
    "observing how morning shade shifts across a courtyard wall",
    "planning a clear handoff note between morning and evening shifts",
    "arranging a farmer's market stall so fruit stays unbruised",
    "repairing a torn canvas tent flap before nightfall",
    "comparing paper maps and spoken landmarks in an unfamiliar town",
    "sorting recyclable glass, metal, and paper accurately",
    "training a shelter dog to wait calmly at open doorways",
    "measuring snow depth after a storm in sheltered vs open ground",
    "building a simple sundial on a flat garden stone",
    "fixing a sticking wooden drawer with wax instead of force",
    "measuring dough hydration by weight instead of cups",
    "stitching a reinforced patch onto a worn canvas backpack",
    "checking bicycle tire pressure before and after a cold snap",
    "storing root vegetables in damp sand through winter",
    "building a simple compass needle with a magnetized pin and cork",
    "labeling herb jars clearly so spices never get mixed up",
    "testing local pond water clarity with a homemade Secchi disk",
    "routing extension cords safely around a crowded workshop",
    "planning a carpool loop to cut wait times in half",
    "folding a crisp paper origami crane with clean creases",
    "sanding rough oak planks along the grain before oiling",
    "calibrating an old kitchen scale with known coin weights",
    "organizing sheet music by tempo and key for a rehearsal",
    "planting clover cover crops to keep hillside soil from washing away",
    "keeping a campfire small and smokeless with dry split kindling",
    "checking a leaky faucet washer before calling a plumber",
    "building a cardboard pinhole viewer to inspect a solar eclipse safely",
    "setting up a neighborhood tool-lending ledger that stays fair",
    "packing fragile glass jars for a bumpy gravel-road delivery",
    "pruning fruit-tree branches so sunlight reaches the inner canopy",
    "testing two bridge shapes made from folded index cards and coins",
    "recording daily sunrise times to watch the seasons shift",
    "mixing primary paint pigments cleanly without muddying the shade",
)

_PROSE_FORMATS: dict[str, tuple[str, ...]] = {
    "T0": (
        "a warm, vivid short story (140-220 words) using simple, crystal-clear English sentences and natural dialogue",
        "a clear everyday vignette (140-220 words) showing cause and effect in plain, concrete words",
        "a lively two-person conversation (150-220 words) where one friend explains a practical trick clearly",
    ),
    "T1": (
        "a structured 3-paragraph explanation (200-300 words) moving from an everyday problem to a clear method and takeaway",
        "a compare-and-contrast story (200-300 words) testing two approaches and explaining why one works better",
        "a troubleshooting narrative (200-300 words) showing a mistake, how it was diagnosed, and how it was fixed",
    ),
    "T2": (
        "a crisp, high-clarity technical-style plain-English essay (240-360 words) defining key terms through concrete examples",
        "a concise practical guide (240-360 words) explaining trade-offs, failure modes, and clear rules of thumb",
        "a sharp analytical vignette (240-360 words) comparing short-term convenience against long-term reliability",
    ),
}

# ---------------------------------------------------------------------------
# Pillar 4: Science in Pure Plain English (15%)
# ---------------------------------------------------------------------------

_SCIENCE_TOPICS: tuple[tuple[str, str], ...] = (
    # Physics
    ("physics", "why solid ice floats on liquid water instead of sinking"),
    ("physics", "how a glass lens bends light rays to focus an image"),
    ("physics", "why a spinning bicycle wheel resists tipping sideways"),
    ("physics", "how sound waves travel faster through steel than through air"),
    ("physics", "why metal feels colder than wood at the exact same room temperature"),
    ("physics", "how a lever trades distance moved for lifting force"),
    ("physics", "why a thermos bottle with a vacuum gap keeps soup hot for hours"),
    ("physics", "how a rainbow splits white sunlight into bands of color"),
    ("physics", "why airplane wings generate upward lift as air flows over them"),
    ("physics", "how static electricity makes a rubbed balloon cling to a wall"),
    ("physics", "why a heavier object and a lighter object fall together without air drag"),
    ("physics", "how an electric generator turns motion in a magnetic field into current"),
    ("physics", "why boiling water stays at the same temperature even on a high flame"),
    ("physics", "how resonance lets a small timed push swing a pendulum very high"),
    ("physics", "why deep water exerts more pressure than shallow water"),
    ("physics", "how friction converts a sliding block's motion into heat"),
    ("physics", "why dark pavement heats up faster in sunlight than pale concrete"),
    ("physics", "how a siphon pulls water up and over a rim using gravity and pressure"),
    ("physics", "why astronauts float inside an orbiting station even though gravity still pulls them"),
    ("physics", "how pulleys reduce the force needed to hoist a heavy crate"),
    # Chemistry
    ("chemistry", "how soap molecules bridge oil and water to wash away grease"),
    ("chemistry", "why salt lowers the freezing point of icy sidewalks"),
    ("chemistry", "what happens when baking soda reacts with vinegar to release carbon dioxide"),
    ("chemistry", "why iron rusts faster near salty ocean air than in a dry desert"),
    ("chemistry", "how catalysts speed up a chemical reaction without being used up"),
    ("chemistry", "why sugar dissolves much faster in hot tea than in iced tea"),
    ("chemistry", "how yeast turns simple sugars into bubbles of gas that lift dough"),
    ("chemistry", "why oil and water separate into distinct layers after shaking"),
    ("chemistry", "how a rechargeable battery stores energy in reversible chemical changes"),
    ("chemistry", "why apples turn brown after slicing and how lemon juice slows it"),
    ("chemistry", "how distillation separates pure water from salty seawater"),
    ("chemistry", "why diamonds and soft pencil graphite are both made of pure carbon"),
    ("chemistry", "how acids and bases neutralize each other into water and salt"),
    ("chemistry", "why pressure cookers cook beans faster by raising water's boiling point"),
    ("chemistry", "how fluorescence lets a highlighter glow brightly under ultraviolet light"),
    # Biology
    ("biology", "how green leaves turn sunlight, water, and carbon dioxide into sugar"),
    ("biology", "how red blood cells carry oxygen from lungs to working muscles"),
    ("biology", "why fevers help the immune system slow down invading microbes"),
    ("biology", "how tall redwood trees pull water hundreds of feet upward without a pump"),
    ("biology", "how vaccines train immune memory cells before a real infection arrives"),
    ("biology", "why sleep helps the brain consolidate fresh memories and clear waste"),
    ("biology", "how enzymes act like tiny shaped locks that speed up reactions in cells"),
    ("biology", "how bees navigate back to flowers and share directions with their hive"),
    ("biology", "why antibiotics kill bacteria but do nothing against viruses"),
    ("biology", "how DNA copies itself accurately when a cell divides into two"),
    ("biology", "why sweating cools human skin through evaporation"),
    ("biology", "how gut microbes help break down plant fibers into useful nutrients"),
    ("biology", "how camouflage evolves through survival differences over generations"),
    ("biology", "why wetlands act as natural sponges that filter water and reduce floods"),
    ("biology", "how neurons pass electrical impulses and chemical signals across synapses"),
    # Earth & Space
    ("earth_space", "why Earth's tilted axis causes summer and winter rather than distance to the Sun"),
    ("earth_space", "how the Moon's gravity pulls ocean water into daily high and low tides"),
    ("earth_space", "how moving tectonic plates slowly raise tall mountain ranges"),
    ("earth_space", "why mountain air grows thinner and cooler as elevation increases"),
    ("earth_space", "how sea breezes blow inland during sunny afternoons and reverse at night"),
    ("earth_space", "why the sky looks blue at noon and orange-red near sunset"),
    ("earth_space", "how glaciers carve wide U-shaped valleys over thousands of years"),
    ("earth_space", "how stars fuse hydrogen into helium to shine for billions of years"),
    ("earth_space", "why we always see the same face of the Moon from Earth"),
    ("earth_space", "how aquifers store rainwater underground inside porous rock layers"),
    ("earth_space", "why lightning happens before we hear the rolling crack of thunder"),
    ("earth_space", "how tree rings record wet summers, droughts, and past forest fires"),
    # Computing & Information
    ("computing", "how computers represent numbers, text, and pictures using only zeros and ones"),
    ("computing", "how binary search finds a word in a sorted dictionary in just a few steps"),
    ("computing", "how lossless compression shrinks a file by replacing repeated patterns"),
    ("computing", "how error-checking bits catch a flipped bit sent over a noisy wire"),
    ("computing", "why a hash table finds a stored key almost instantly without scanning everything"),
    ("computing", "how logic gates like AND, OR, and NOT combine to add two binary numbers"),
    ("computing", "how a cache speeds up a processor by keeping recently used data close by"),
    ("computing", "how public-key locks let two strangers share a secret over a public channel"),
    ("computing", "why breaking a big task into smaller subproblems makes sorting far faster"),
    ("computing", "how packets split a message across a network and reassemble it in order"),
    ("physics", "why a curved wooden arch supports much heavier weight than a flat beam"),
    ("physics", "how surface tension lets a tiny water strider walk across a calm pond"),
    ("physics", "why echo times let bats and sonar map objects in total darkness"),
    ("physics", "how polarized sunglasses block harsh horizontal glare off wet roads"),
    ("chemistry", "why baking powder needs both moisture and heat to lift pancakes evenly"),
    ("chemistry", "how activated charcoal traps unwanted odors inside microscopic pores"),
    ("chemistry", "why copper roofs slowly turn pale green over decades outdoors"),
    ("chemistry", "how evaporative cooling works in an unglazed clay water pitcher"),
    ("biology", "how stomata on the underside of leaves balance water loss and air intake"),
    ("biology", "how earthworms aerate dense garden soil and recycle fallen leaves"),
    ("biology", "why nocturnal owls fly almost silently thanks to fringed wing feathers"),
    ("biology", "how muscle fibers repair and grow stronger after steady exercise"),
    ("earth_space", "how river deltas form fan-shaped islands where fast water meets the sea"),
    ("earth_space", "why deserts swing from scorching afternoons to freezing clear nights"),
    ("earth_space", "how Earth's magnetic field shields the upper atmosphere from solar wind"),
    ("earth_space", "why coastal cities stay milder in winter and summer than inland plains"),
    ("computing", "how a finite state machine keeps a traffic light cycling safely"),
    ("computing", "why floating-point rounding happens when storing fractions in binary"),
    ("computing", "how trees and indexes let a database jump straight to one matching row"),
    ("computing", "how checksum digits on a barcode catch mistyped numbers immediately"),
)

_SCIENCE_STYLES: dict[str, tuple[str, ...]] = {
    "T0": (
        "Explain this in pure, friendly plain English (150-220 words) through an everyday observation by {name}. Avoid jargon; explain every idea from first principles.",
        "Tell a short story (150-220 words) where {name} and {name2} notice this phenomenon at {place} and figure out why it happens in clear everyday language.",
    ),
    "T1": (
        "Write a clear 3-paragraph plain-English science explanation (200-300 words): start with a concrete observation, explain the step-by-step physical or biological mechanism, and introduce 1-2 standard scientific terms by defining them naturally.",
        "Write a lively thought-experiment lesson (200-300 words) correcting a common misconception about this topic and showing the real cause-and-effect chain.",
    ),
    "T2": (
        "Write a crisp textbook-bridge explanation (250-360 words) in clear English that connects the intuitive mechanism to real measurable quantities, units, or a clean quantitative relationship.",
        "Write a structured mini-lesson (250-360 words) tracing the mechanism from microscopic scale to macroscopic effect, ending with one concrete prediction you can test.",
    ),
}


# ---------------------------------------------------------------------------
# Data Container for One Generation Seed
# ---------------------------------------------------------------------------


@dataclass
class PrimerSeed:
    seed_id: str
    pillar: str  # prose | math | code | science | logic
    difficulty_tier: str  # T0 | T1 | T2
    topic: str
    prompt: str
    # Deterministic verification payload (empty for prose/science)
    verify_kind: str = "hygiene"  # hygiene | math | code | logic
    verify_meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pillar 2: Programmatic Math Skeletons (25%, Exact Rational/Sympy Truth)
# ---------------------------------------------------------------------------


def _fmt_num(val: int | Fraction) -> str:
    if isinstance(val, Fraction):
        if val.denominator == 1:
            return str(val.numerator)
        return f"{val.numerator}/{val.denominator}"
    return str(val)


def _make_math_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    name = rng.choice(_NAMES)
    name2 = rng.choice([n for n in _NAMES if n != name])
    place = rng.choice(_PLACES)
    open_rule = rng.choice(_OPENING_RULES)

    if tier == "T0":
        fam = rng.choice(["add_sub_story", "equal_share", "rate_time", "fraction_part", "money_change"])
        if fam == "add_sub_story":
            a = rng.randint(12, 85)
            b = rng.randint(8, 65)
            c = rng.randint(5, a + b - 4)
            ans = a + b - c
            item = rng.choice(["apples", "clay tiles", "pinecones", "notebooks", "loaves", "marbles", "seeds"])
            skeleton = (
                f"{name} starts with {a} {item} at {place}, gathers {b} more, and gives away {c}. "
                f"Step 1: {a} + {b} = {a + b}. Step 2: {a + b} - {c} = {ans}."
            )
            ans_str = str(ans)
            topic = f"word_add_sub:{item}"
        elif fam == "equal_share":
            groups = rng.randint(3, 12)
            per_g = rng.randint(4, 18)
            extra = rng.randint(1, groups - 1)
            total = groups * per_g + extra
            item = rng.choice(["berries", "pencils", "wood blocks", "cookies", "beads", "stickers"])
            skeleton = (
                f"{name} packs {total} {item} equally into {groups} boxes, with some left over. "
                f"Each box gets {per_g} {item} ({groups} times {per_g} is {groups * per_g}), "
                f"leaving {extra} left over. Question asks how many go in each box: {per_g}."
            )
            ans_str = str(per_g)
            topic = f"equal_share:{item}"
        elif fam == "rate_time":
            speed = rng.randint(3, 15)
            hrs1 = rng.randint(2, 6)
            hrs2 = rng.randint(1, 5)
            ans = speed * (hrs1 + hrs2)
            unit = rng.choice(["miles", "kilometers"])
            skeleton = (
                f"{name} walks at a steady pace of {speed} {unit} per hour for {hrs1} hours in the morning "
                f"and {hrs2} hours in the afternoon. Total hours = {hrs1 + hrs2}; total distance = {speed} * {hrs1 + hrs2} = {ans} {unit}."
            )
            ans_str = str(ans)
            topic = "rate_time_word"
        elif fam == "fraction_part":
            denom = rng.choice([3, 4, 5, 6, 8])
            num = rng.randint(1, denom - 1)
            mult = rng.randint(3, 14)
            total = denom * mult
            ans = num * mult
            item = rng.choice(["liters of rainwater", "meters of ribbon", "pages", "grams of oats", "garden stones"])
            skeleton = (
                f"{name} has {total} {item} and uses {num}/{denom} of it. "
                f"One part ({1}/{denom}) is {total} divided by {denom} = {mult}. "
                f"So {num} parts is {num} * {mult} = {ans}."
            )
            ans_str = str(ans)
            topic = "fraction_of_whole"
        else:
            price = rng.randint(3, 14)
            qty = rng.randint(2, 7)
            cost = price * qty
            paid = ((cost // 10) + rng.randint(1, 3)) * 10
            ans = paid - cost
            item = rng.choice(["jars of honey", "paintbrushes", "bags of flour", "sketchbooks", "seed packets"])
            skeleton = (
                f"{name} buys {qty} {item} at {price} dollars each, paying with {paid} dollars. "
                f"Total cost = {qty} * {price} = {cost} dollars. Change = {paid} - {cost} = {ans} dollars."
            )
            ans_str = str(ans)
            topic = "money_change"

        prompt = (
            f"Write a short, friendly, plain-English story math lesson (150-220 words) based on this exact verified problem:\n"
            f"{skeleton}\n"
            f"{open_rule} Explain the reasoning naturally in plain English words before writing any numbers. "
            f"End with a clear final line formatted exactly as: Final Answer: {ans_str}\n"
            f"{_BANNED_PHRASES_HINT}"
        )
        return PrimerSeed(
            seed_id=f"math_{tier}_{idx}",
            pillar="math",
            difficulty_tier=tier,
            topic=topic,
            prompt=prompt,
            verify_kind="math",
            verify_meta={"expected": ans_str, "family": fam},
        )

    if tier == "T1":
        fam = rng.choice(["linear_eq", "percent_change", "rect_area_perim", "ratio_mix", "weighted_avg"])
        if fam == "linear_eq":
            a = rng.randint(2, 9)
            x = rng.randint(3, 25)
            b = rng.randint(4, 40)
            c = a * x + b
            skeleton = (
                f"Word problem modeling {a} * x + {b} = {c} for {name} at {place}. "
                f"Subtract {b} from both sides: {a} * x = {c - b}. Divide by {a}: x = {x}."
            )
            ans_str = str(x)
            topic = "linear_equation_1var"
        elif fam == "percent_change":
            base = rng.choice([40, 50, 60, 80, 100, 120, 150, 200, 250, 300])
            pct = rng.choice([10, 15, 20, 25, 30, 40])
            is_inc = rng.choice([True, False])
            delta = (base * pct) // 100
            ans = base + delta if is_inc else base - delta
            verb = "increases" if is_inc else "decreases"
            skeleton = (
                f"A quantity of {base} {verb} by {pct}%. "
                f"{pct}% of {base} is {delta}. New value = {base} {'+' if is_inc else '-'} {delta} = {ans}."
            )
            ans_str = str(ans)
            topic = "percent_change"
        elif fam == "rect_area_perim":
            w = rng.randint(4, 22)
            h = rng.randint(5, 25)
            ask_area = rng.choice([True, False])
            ans = w * h if ask_area else 2 * (w + h)
            measure = "area" if ask_area else "perimeter"
            skeleton = (
                f"{name} designs a rectangular plot {w} meters wide and {h} meters long and finds its {measure}. "
                f"{'Area = ' + str(w) + ' * ' + str(h) + ' = ' + str(ans) if ask_area else 'Perimeter = 2 * (' + str(w) + ' + ' + str(h) + ') = ' + str(ans)}."
            )
            ans_str = str(ans)
            topic = f"rectangle_{measure}"
        elif fam == "ratio_mix":
            r1 = rng.randint(2, 5)
            r2 = rng.randint(2, 7)
            k = rng.randint(3, 12)
            part1, part2 = r1 * k, r2 * k
            total = part1 + part2
            skeleton = (
                f"{name} mixes two ingredients in the ratio {r1}:{r2} for a total of {total} grams. "
                f"Total ratio parts = {r1} + {r2} = {r1 + r2}. One part = {total} / {r1 + r2} = {k} grams. "
                f"Second ingredient amount = {r2} * {k} = {part2} grams."
            )
            ans_str = str(part2)
            topic = "ratio_partition"
        else:
            n1, v1 = rng.randint(2, 6), rng.randint(10, 40)
            n2 = rng.randint(2, 6)
            # Pick v2 so mean is an exact integer
            tot_n = n1 + n2
            avg = rng.randint(15, 50)
            # Ensure (avg*tot_n - n1*v1) is divisible by n2 and positive
            rem = (avg * tot_n - n1 * v1) % n2
            v1 = v1 + rem  # keeps clean integer v2
            v2 = (avg * tot_n - n1 * v1) // n2
            if v2 <= 0:
                v2 = 20
                v1 = 20
                avg = 20
            skeleton = (
                f"{name} records {n1} readings averaging {v1} and {n2} readings averaging {v2}. "
                f"Sum = {n1}*{v1} + {n2}*{v2} = {n1*v1 + n2*v2}. Total count = {tot_n}. "
                f"Overall mean = {(n1*v1 + n2*v2)} / {tot_n} = {avg}."
            )
            ans_str = str(avg)
            topic = "weighted_average"

        prompt = (
            f"Write a clear plain-English math lesson (180-280 words) that bridges everyday wording into simple algebra or equations using this exact verified problem:\n"
            f"{skeleton}\n"
            f"{open_rule} Walk through the intuition step by step so a learner sees *why* each equation works. "
            f"End with a clear final line formatted exactly as: Final Answer: {ans_str}\n"
            f"{_BANNED_PHRASES_HINT}"
        )
        return PrimerSeed(
            seed_id=f"math_{tier}_{idx}",
            pillar="math",
            difficulty_tier=tier,
            topic=topic,
            prompt=prompt,
            verify_kind="math",
            verify_meta={"expected": ans_str, "family": fam},
        )

    # T2: multi-step algebra, 2x2 systems, quadratics, combinatorics, probability
    fam = rng.choice(["system_2x2", "quadratic_root", "comb_choose", "arith_series", "prob_exact"])
    if fam == "system_2x2":
        x = rng.randint(3, 18)
        y = rng.randint(2, 16)
        while y == x:
            y = rng.randint(2, 16)
        s = x + y
        a, b = rng.randint(2, 6), rng.randint(1, 5)
        while a == b:
            b = rng.randint(1, 5)
        tot = a * x + b * y
        skeleton = (
            f"{name} and {name2} track two counts x and y at {place}: x + y = {s} and {a}*x + {b}*y = {tot}. "
            f"Substitute y = {s} - x into the second equation: {a}*x + {b}*({s} - x) = {tot} -> "
            f"{a - b}*x = {tot - b * s} -> x = {x}, and y = {y}. Question asks for x: {x}."
        )
        ans_str = str(x)
        topic = "linear_system_2x2"
    elif fam == "quadratic_root":
        r1 = rng.randint(2, 11)
        r2 = rng.randint(r1 + 1, 15)
        b_coef = -(r1 + r2)
        c_coef = r1 * r2
        skeleton = (
            f"Solve the quadratic equation x^2 - {r1 + r2}*x + {c_coef} = 0 by factoring into (x - {r1})(x - {r2}) = 0. "
            f"Check sum of roots = {r1} + {r2} = {r1 + r2} and product = {r1} * {r2} = {c_coef} (b = {b_coef}). "
            f"Question asks for the larger root: {r2}."
        )
        ans_str = str(r2)
        topic = "quadratic_factoring"
    elif fam == "comb_choose":
        n = rng.randint(6, 12)
        k = rng.choice([2, 3])
        ans = math.comb(n, k)
        skeleton = (
            f"{name} chooses a team of {k} distinct items out of {n} available items where order does not matter. "
            f"Number of combinations C({n}, {k}) = {n}! / ({k}! * {n - k}!) = {ans}."
        )
        ans_str = str(ans)
        topic = "combinations"
    elif fam == "arith_series":
        a1 = rng.randint(2, 12)
        d = rng.randint(2, 7)
        n = rng.randint(6, 14)
        an = a1 + (n - 1) * d
        ans = n * (a1 + an) // 2
        skeleton = (
            f"An arithmetic sequence starts at {a1}, increases by {d} each step, and has {n} terms (last term = {an}). "
            f"Pairing first and last terms gives sum = {n} * ({a1} + {an}) / 2 = {ans}."
        )
        ans_str = str(ans)
        topic = "arithmetic_series"
    else:
        red = rng.randint(2, 8)
        blue = rng.randint(2, 8)
        green = rng.randint(1, 6)
        tot = red + blue + green
        frac = Fraction(red, tot)
        ans_str = _fmt_num(frac)
        skeleton = (
            f"A jar contains {red} red marbles, {blue} blue marbles, and {green} green marbles ({tot} total). "
            f"Probability of drawing a red marble in one random draw is {red}/{tot}, which simplifies to {ans_str}."
        )
        topic = "exact_probability"

    prompt = (
        f"Write a crystal-clear structured STEM lesson in plain English (220-340 words) solving this verified math problem:\n"
        f"{skeleton}\n"
        f"{open_rule} Explain the underlying mathematical principle clearly in prose alongside clean algebraic steps, "
        f"and verify the result by plugging it back in. End with a clear final line formatted exactly as: Final Answer: {ans_str}\n"
        f"{_BANNED_PHRASES_HINT}"
    )
    return PrimerSeed(
        seed_id=f"math_{tier}_{idx}",
        pillar="math",
        difficulty_tier=tier,
        topic=topic,
        prompt=prompt,
        verify_kind="math",
        verify_meta={"expected": ans_str, "family": fam},
    )


# ---------------------------------------------------------------------------
# Pillar 3: Programmatic Verified Python Code Skeletons (25%)
# ---------------------------------------------------------------------------

_CODE_FUNC_PREFIXES: tuple[str, ...] = (
    "calc", "find", "count", "build", "check", "compute", "extract", "filter", "format", "measure",
)


def _make_code_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    name = rng.choice(_NAMES)
    name2 = rng.choice([n for n in _NAMES if n != name])
    open_rule = rng.choice(_OPENING_RULES)
    setting = rng.choice(_CODE_SETTINGS)
    angle = rng.choice(_CODE_ANGLES)
    sfx = rng.choice(
        [
            "value", "items", "total", "score", "result", "series", "entry", "panel",
            "batch", "record", "reading", "log", "count", "metric", "list", "window",
        ]
    )

    if tier == "T0":
        fam = rng.choice(
            [
                "clamp_val", "count_above", "sum_evens", "word_lengths", "range_span",
                "count_vowels", "filter_multiples", "min_max_pair", "reverse_words", "scale_shift",
            ]
        )
        if fam == "clamp_val":
            fn = f"clamp_{sfx}"
            lo, hi = rng.randint(0, 10), rng.randint(20, 60)
            spec_desc = (
                f"Write a Python function `{fn}(x, low, high)` that returns `low` if `x < low`, "
                f"`high` if `x > high`, and `x` otherwise."
            )
            tests = [
                {"args": [lo - 5, lo, hi], "expected": lo},
                {"args": [hi + 9, lo, hi], "expected": hi},
                {"args": [(lo + hi) // 2, lo, hi], "expected": (lo + hi) // 2},
                {"args": [lo, lo, hi], "expected": lo},
            ]
        elif fam == "count_above":
            fn = f"count_above_{sfx}"
            thr = rng.randint(5, 25)
            spec_desc = (
                f"Write a Python function `{fn}(nums, threshold)` that returns how many integers in `nums` "
                f"are strictly greater than `threshold`."
            )
            t1 = [thr - 2, thr, thr + 1, thr + 7]
            t2 = [thr - 5, thr - 1]
            t3 = [thr + 2, thr + 4, thr + 9]
            tests = [
                {"args": [t1, thr], "expected": 2},
                {"args": [t2, thr], "expected": 0},
                {"args": [t3, thr], "expected": 3},
                {"args": [[], thr], "expected": 0},
            ]
        elif fam == "sum_evens":
            fn = f"sum_even_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(nums)` that returns the sum of all even integers in `nums`."
            )
            l1 = [rng.randint(1, 20) for _ in range(6)]
            l2 = [1, 3, 5, 7]
            l3 = [2, 4, 6, 8]
            tests = [
                {"args": [l1], "expected": sum(x for x in l1 if x % 2 == 0)},
                {"args": [l2], "expected": 0},
                {"args": [l3], "expected": 20},
                {"args": [[]], "expected": 0},
            ]
        elif fam == "word_lengths":
            fn = f"longest_word_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(sentence)` that splits `sentence` on whitespace and returns "
                f"the length of the longest word (or `0` for an empty/whitespace-only string)."
            )
            tests = [
                {"args": ["fresh bread warms the room"], "expected": 5},
                {"args": ["clear mountain stream"], "expected": 8},
                {"args": [""], "expected": 0},
                {"args": ["one two three four"], "expected": 5},
            ]
        elif fam == "range_span":
            fn = f"measure_span_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(nums)` that returns `max(nums) - min(nums)` for a non-empty list, "
                f"or `0` if `nums` is empty."
            )
            l1 = [rng.randint(2, 40) for _ in range(5)]
            tests = [
                {"args": [l1], "expected": max(l1) - min(l1)},
                {"args": [[7, 7, 7]], "expected": 0},
                {"args": [[-4, 10, 3]], "expected": 14},
                {"args": [[]], "expected": 0},
            ]
        elif fam == "count_vowels":
            fn = f"count_vowels_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(text)` that returns the total count of English vowels "
                f"`a, e, i, o, u` (case-insensitive) in `text`."
            )
            tests = [
                {"args": ["Greenhouse"], "expected": 5},
                {"args": ["Rhythm"], "expected": 0},
                {"args": ["AEIOU"], "expected": 5},
                {"args": [""], "expected": 0},
            ]
        elif fam == "filter_multiples":
            fn = f"keep_multiples_{sfx}"
            div = rng.choice([3, 4, 5, 6, 7])
            spec_desc = (
                f"Write a Python function `{fn}(nums, step)` that returns a new list containing only the integers "
                f"in `nums` that are evenly divisible by `step` (preserving order)."
            )
            l1 = [rng.randint(1, 30) for _ in range(6)]
            tests = [
                {"args": [l1, div], "expected": [x for x in l1 if x % div == 0]},
                {"args": [[div, div * 2, div + 1], div], "expected": [div, div * 2]},
                {"args": [[], div], "expected": []},
                {"args": [[0, div * 3], div], "expected": [0, div * 3]},
            ]
        elif fam == "min_max_pair":
            fn = f"bounds_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(nums)` that returns a `(smallest, largest)` tuple for a non-empty "
                f"list of numbers, or `None` if `nums` is empty."
            )
            l1 = [rng.randint(-10, 50) for _ in range(5)]
            tests = [
                {"args": [l1], "expected": (min(l1), max(l1))},
                {"args": [[8]], "expected": (8, 8)},
                {"args": [[]], "expected": None},
                {"args": [[9, -2, 4]], "expected": (-2, 9)},
            ]
        elif fam == "reverse_words":
            fn = f"flip_words_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(sentence)` that splits `sentence` on whitespace and returns "
                f"a single string with the words in reversed order separated by single spaces."
            )
            tests = [
                {"args": ["warm bread cools slowly"], "expected": "slowly cools bread warm"},
                {"args": ["  one   two  "], "expected": "two one"},
                {"args": [""], "expected": ""},
                {"args": ["single"], "expected": "single"},
            ]
        else:
            fn = f"convert_scale_{sfx}"
            m_k = rng.randint(2, 5)
            b_k = rng.randint(1, 15)
            spec_desc = (
                f"Write a Python function `{fn}(nums)` that transforms every number `x` in `nums` into "
                f"`{m_k} * x + {b_k}` and returns the resulting new list."
            )
            l1 = [rng.randint(0, 12) for _ in range(4)]
            tests = [
                {"args": [l1], "expected": [m_k * x + b_k for x in l1]},
                {"args": [[0, 1]], "expected": [b_k, m_k + b_k]},
                {"args": [[]], "expected": []},
                {"args": [[-2]], "expected": [-2 * m_k + b_k]},
            ]
        prompt = (
            f"Write a clear, beginner-friendly plain-English coding lesson (180-270 words) where {name} "
            f"(working with {setting}) solves this task:\n"
            f"{spec_desc}\n"
            f"{open_rule} {angle} Put the complete Python function inside a ```python ... ``` block, "
            f"using only standard Python built-ins with no import statements.\n"
            f"{_BANNED_PHRASES_HINT}"
        )
        return PrimerSeed(
            seed_id=f"code_{tier}_{idx}",
            pillar="code",
            difficulty_tier=tier,
            topic=f"py_{fam}",
            prompt=prompt,
            verify_kind="code",
            verify_meta={"func_name": fn, "tests": tests, "family": fam},
        )

    if tier == "T1":
        fam = rng.choice(
            [
                "dedup_order", "char_freq", "running_sum", "is_anagram", "second_largest",
                "chunk_list", "common_sorted", "invert_dict", "rotate_left", "dot_product",
            ]
        )
        if fam == "dedup_order":
            fn = f"unique_order_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(items)` that returns a new list containing the unique elements "
                f"of `items` while preserving their first-seen order."
            )
            tests = [
                {"args": [[3, 1, 3, 2, 1, 4]], "expected": [3, 1, 2, 4]},
                {"args": [["a", "b", "a", "c"]], "expected": ["a", "b", "c"]},
                {"args": [[]], "expected": []},
                {"args": [[5, 5, 5]], "expected": [5]},
            ]
        elif fam == "char_freq":
            fn = f"letter_counts_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(text)` that returns a dictionary mapping each lowercase alphabetic "
                f"character in `text` (case-insensitive, ignoring spaces and punctuation) to its count."
            )
            tests = [
                {"args": ["Bananas!"], "expected": {"b": 1, "a": 3, "n": 2, "s": 1}},
                {"args": ["A a"], "expected": {"a": 2}},
                {"args": ["123!"], "expected": {}},
                {"args": ["pip"], "expected": {"p": 2, "i": 1}},
            ]
        elif fam == "running_sum":
            fn = f"prefix_totals_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(nums)` that returns a list of running cumulative sums "
                f"(e.g. `[2, 3, 5] -> [2, 5, 10]`, empty list -> `[]`)."
            )
            tests = [
                {"args": [[2, 3, 5]], "expected": [2, 5, 10]},
                {"args": [[4, -1, 6]], "expected": [4, 3, 9]},
                {"args": [[]], "expected": []},
                {"args": [[9]], "expected": [9]},
            ]
        elif fam == "is_anagram":
            fn = f"check_anagram_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(first, second)` that returns `True` if `first` and `second` "
                f"are anagrams ignoring case and spaces, and `False` otherwise."
            )
            tests = [
                {"args": ["Listen", "Silent"], "expected": True},
                {"args": ["dormitory", "dirty room"], "expected": True},
                {"args": ["apple", "pale"], "expected": False},
                {"args": ["cat", "dog"], "expected": False},
            ]
        elif fam == "second_largest":
            fn = f"second_highest_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(nums)` that returns the second-largest *distinct* integer in `nums`, "
                f"or `None` if fewer than two distinct integers exist."
            )
            tests = [
                {"args": [[4, 9, 2, 9, 7]], "expected": 7},
                {"args": [[5, 5, 5]], "expected": None},
                {"args": [[10, 3]], "expected": 3},
                {"args": [[-5, -1, -8]], "expected": -5},
            ]
        elif fam == "chunk_list":
            fn = f"split_chunks_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(items, size)` that splits `items` into consecutive sublists "
                f"of length `size` (the last chunk may be shorter; empty input returns `[]`)."
            )
            tests = [
                {"args": [[1, 2, 3, 4, 5], 2], "expected": [[1, 2], [3, 4], [5]]},
                {"args": [[10, 20, 30, 40], 2], "expected": [[10, 20], [30, 40]]},
                {"args": [[], 3], "expected": []},
                {"args": [[7], 4], "expected": [[7]]},
            ]
        elif fam == "common_sorted":
            fn = f"shared_items_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(first, second)` that returns a sorted list of unique elements "
                f"present in both `first` and `second`."
            )
            tests = [
                {"args": [[4, 2, 4, 1], [3, 4, 1, 1]], "expected": [1, 4]},
                {"args": [[1, 2], [3, 4]], "expected": []},
                {"args": [[], [1, 2]], "expected": []},
                {"args": [[5, 5], [5]], "expected": [5]},
            ]
        elif fam == "invert_dict":
            fn = f"group_by_value_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(mapping)` that inverts a dictionary of `key -> value` into "
                f"`value -> sorted list of keys`."
            )
            tests = [
                {"args": [{"b": 1, "a": 1, "c": 2}], "expected": {1: ["a", "b"], 2: ["c"]}},
                {"args": [{}], "expected": {}},
                {"args": [{"x": "red", "y": "blue"}], "expected": {"red": ["x"], "blue": ["y"]}},
                {"args": [{"k2": 0, "k1": 0}], "expected": {0: ["k1", "k2"]}},
            ]
        elif fam == "rotate_left":
            fn = f"rotate_left_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(items, steps)` that returns a new list rotated left by `steps` "
                f"positions (handling `steps` larger than `len(items)` and empty lists safely)."
            )
            tests = [
                {"args": [[1, 2, 3, 4, 5], 2], "expected": [3, 4, 5, 1, 2]},
                {"args": [[10, 20, 30], 4], "expected": [20, 30, 10]},
                {"args": [[], 3], "expected": []},
                {"args": [[7, 8], 0], "expected": [7, 8]},
            ]
        else:
            fn = f"dot_product_{sfx}"
            spec_desc = (
                f"Write a Python function `{fn}(left, right)` that computes the dot product "
                f"`sum(a * b for a, b in zip(left, right))` of two equal-length integer lists."
            )
            tests = [
                {"args": [[1, 2, 3], [4, 5, 6]], "expected": 32},
                {"args": [[2, -1], [3, 5]], "expected": 1},
                {"args": [[], []], "expected": 0},
                {"args": [[7], [3]], "expected": 21},
            ]
        prompt = (
            f"Write a clear plain-English Python walkthrough (220-330 words) where {name} and {name2} "
            f"(handling {setting}) build and explain this function:\n"
            f"{spec_desc}\n"
            f"{open_rule} {angle} Explain the data structure choice in plain English, include the complete "
            f"working function in a ```python ... ``` block using only Python built-ins (no import statements).\n"
            f"{_BANNED_PHRASES_HINT}"
        )
        return PrimerSeed(
            seed_id=f"code_{tier}_{idx}",
            pillar="code",
            difficulty_tier=tier,
            topic=f"py_{fam}",
            prompt=prompt,
            verify_kind="code",
            verify_meta={"func_name": fn, "tests": tests, "family": fam},
        )

    # T2: algorithms & multi-step state
    fam = rng.choice(
        [
            "merge_sorted", "balanced_brackets", "rle_encode", "binary_search", "two_sum_idx",
            "gcd_euclid", "merge_intervals", "transpose_grid", "max_subarray", "is_palindrome_clean",
        ]
    )
    if fam == "merge_sorted":
        fn = f"merge_sorted_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(left, right)` that merges two already-sorted lists of integers "
            f"into one sorted list in linear time using two index pointers (do not just call `sorted(left + right)`)."
        )
        tests = [
            {"args": [[1, 4, 7], [2, 3, 8]], "expected": [1, 2, 3, 4, 7, 8]},
            {"args": [[], [5, 6]], "expected": [5, 6]},
            {"args": [[1, 2], [1, 2]], "expected": [1, 1, 2, 2]},
            {"args": [[-3, 0], [-5, 4]], "expected": [-5, -3, 0, 4]},
        ]
    elif fam == "balanced_brackets":
        fn = f"brackets_balanced_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(text)` that returns `True` if all parentheses/brackets/braces "
            f"`()[]{{}}` in `text` are properly balanced and nested (ignoring non-bracket characters), else `False`."
        )
        tests = [
            {"args": ["([a + b] * {c})"], "expected": True},
            {"args": ["([)]"], "expected": False},
            {"args": ["((())"], "expected": False},
            {"args": [""], "expected": True},
        ]
    elif fam == "rle_encode":
        fn = f"compress_runs_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(text)` that performs run-length encoding on string `text`, returning "
            f"a list of `(char, count)` tuples for consecutive runs (empty string -> `[]`)."
        )
        tests = [
            {"args": ["aaabbc"], "expected": [("a", 3), ("b", 2), ("c", 1)]},
            {"args": ["xyz"], "expected": [("x", 1), ("y", 1), ("z", 1)]},
            {"args": [""], "expected": []},
            {"args": ["aaaa"], "expected": [("a", 4)]},
        ]
    elif fam == "binary_search":
        fn = f"find_index_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(sorted_nums, target)` using binary search that returns the index "
            f"of `target` in `sorted_nums`, or `-1` if `target` is absent."
        )
        tests = [
            {"args": [[2, 5, 9, 14, 21, 30], 14], "expected": 3},
            {"args": [[2, 5, 9, 14, 21, 30], 7], "expected": -1},
            {"args": [[10], 10], "expected": 0},
            {"args": [[], 3], "expected": -1},
        ]
    elif fam == "two_sum_idx":
        fn = f"find_pair_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(nums, target)` that returns a tuple `(i, j)` with `i < j` such that "
            f"`nums[i] + nums[j] == target` using a single-pass hash map, or `None` if no pair exists."
        )
        tests = [
            {"args": [[2, 7, 11, 15], 9], "expected": (0, 1)},
            {"args": [[3, 5, 8, 12], 17], "expected": (1, 3)},
            {"args": [[1, 2, 3], 10], "expected": None},
            {"args": [[4, 4, 9], 8], "expected": (0, 1)},
        ]
    elif fam == "gcd_euclid":
        fn = f"compute_gcd_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(a, b)` that returns the greatest common divisor of two non-negative "
            f"integers `a` and `b` using the Euclidean remainder loop (no imports)."
        )
        tests = [
            {"args": [48, 18], "expected": 6},
            {"args": [17, 13], "expected": 1},
            {"args": [0, 9], "expected": 9},
            {"args": [36, 60], "expected": 12},
        ]
    elif fam == "merge_intervals":
        fn = f"merge_ranges_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(intervals)` that takes a list of `[start, end]` integer intervals, "
            f"sorts them, merges any overlapping or touching (`start <= prev_end`) ranges, and returns the merged list of `[start, end]` lists."
        )
        tests = [
            {"args": [[[1, 3], [2, 6], [8, 10]]], "expected": [[1, 6], [8, 10]]},
            {"args": [[[5, 7], [1, 4], [4, 5]]], "expected": [[1, 7]]},
            {"args": [[]], "expected": []},
            {"args": [[[2, 3]]], "expected": [[2, 3]]},
        ]
    elif fam == "transpose_grid":
        fn = f"transpose_rows_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(matrix)` that transposes a rectangular list of lists (rows become columns, "
            f"returning a list of lists; empty matrix returns `[]`)."
        )
        tests = [
            {"args": [[[1, 2, 3], [4, 5, 6]]], "expected": [[1, 4], [2, 5], [3, 6]]},
            {"args": [[[7]]], "expected": [[7]]},
            {"args": [[]], "expected": []},
            {"args": [[[1, 2], [3, 4], [5, 6]]], "expected": [[1, 3, 5], [2, 4, 6]]},
        ]
    elif fam == "max_subarray":
        fn = f"best_window_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(nums)` implementing Kadane's algorithm to return the maximum sum "
            f"of any non-empty contiguous subarray of integers in `nums`."
        )
        tests = [
            {"args": [[-2, 1, -3, 4, -1, 2, 1, -5, 4]], "expected": 6},
            {"args": [[5, 4, -1, 7, 8]], "expected": 23},
            {"args": [[-5, -2, -8]], "expected": -2},
            {"args": [[3]], "expected": 3},
        ]
    else:
        fn = f"is_palindrome_{sfx}"
        spec_desc = (
            f"Write a Python function `{fn}(text)` using two inward-moving pointers that returns `True` if "
            f"`text` reads the same forward and backward when ignoring case and non-alphanumeric characters, else `False`."
        )
        tests = [
            {"args": ["A man, a plan, a canal: Panama"], "expected": True},
            {"args": ["race a car"], "expected": False},
            {"args": ["No 'x' in Nixon"], "expected": True},
            {"args": [""], "expected": True},
        ]

    prompt = (
        f"Write a crisp, structured plain-English algorithm lesson (250-380 words) motivated by {setting}:\n"
        f"{spec_desc}\n"
        f"{open_rule} {angle} Explain the invariant and why the algorithm is fast in clear everyday English, "
        f"write clean idiomatic Python with a docstring inside a ```python ... ``` block using only standard "
        f"Python built-ins (no import statements).\n"
        f"{_BANNED_PHRASES_HINT}"
    )
    return PrimerSeed(
        seed_id=f"code_{tier}_{idx}",
        pillar="code",
        difficulty_tier=tier,
        topic=f"py_{fam}",
        prompt=prompt,
        verify_kind="code",
        verify_meta={"func_name": fn, "tests": tests, "family": fam},
    )


# ---------------------------------------------------------------------------
# Pillar 5: Programmatic Verified Logic & Deduction Skeletons (15%)
# ---------------------------------------------------------------------------

_LOGIC_ITEMS: tuple[str, ...] = (
    "compass", "lantern", "satchel", "journal", "whistle", "kettle", "hammer", "telescope",
    "blanket", "canteen", "chisel", "paintbrush",
)
_LOGIC_COLORS: tuple[str, ...] = (
    "amber", "scarlet", "emerald", "ochre", "teal", "ivory", "russet", "silver",
)
_LOGIC_ROOMS: tuple[str, ...] = (
    "attic", "cellar", "courtyard", "greenhouse", "loft", "pantry", "porch", "studio",
)


def _make_logic_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    open_rule = rng.choice(_OPENING_RULES)
    people = rng.sample(_NAMES, 4)

    if tier == "T0":
        fam = rng.choice(["order_chain", "state_swap"])
        if fam == "order_chain":
            attr, comp = rng.choice(
                [
                    ("tallest", "taller than"),
                    ("fastest", "faster than"),
                    ("oldest", "older than"),
                    ("heaviest", "heavier than"),
                ]
            )
            # p0 > p1 > p2 > p3
            clues = [
                f"{people[0]} is {comp} {people[1]}",
                f"{people[1]} is {comp} {people[2]}",
                f"{people[2]} is {comp} {people[3]}",
            ]
            rng.shuffle(clues)
            ask_top = rng.choice([True, False])
            ans = people[0] if ask_top else people[3]
            q_word = attr if ask_top else {"tallest": "shortest", "fastest": "slowest", "oldest": "youngest", "heaviest": "lightest"}[attr]
            skeleton = (
                f"Facts: {'; '.join(clues)}. Ordering from highest to lowest: "
                f"{people[0]} > {people[1]} > {people[2]} > {people[3]}. "
                f"Question: who is the {q_word}? Exact answer: {ans}."
            )
            distractors = [p for p in people if p != ans]
        else:
            items = rng.sample(_LOGIC_ITEMS, 3)
            # Track 2 swaps cleanly
            state = {people[0]: items[0], people[1]: items[1], people[2]: items[2]}
            p_a, p_b = people[0], people[1]
            state[p_a], state[p_b] = state[p_b], state[p_a]
            p_c, p_d = people[1], people[2]
            state[p_c], state[p_d] = state[p_d], state[p_c]
            target_p = rng.choice(people[:3])
            ans = state[target_p]
            skeleton = (
                f"Start: {people[0]} holds the {items[0]}, {people[1]} holds the {items[1]}, "
                f"and {people[2]} holds the {items[2]}. "
                f"First, {p_a} and {p_b} trade items. Next, {p_c} and {p_d} trade items. "
                f"After both trades: {people[0]}->{state[people[0]]}, {people[1]}->{state[people[1]]}, {people[2]}->{state[people[2]]}. "
                f"Question: what item does {target_p} hold now? Exact answer: {ans}."
            )
            distractors = [it for it in items if it != ans]

        prompt = (
            f"Write a short, crystal-clear plain-English deduction story (150-220 words) from this exact verified puzzle:\n"
            f"{skeleton}\n"
            f"{open_rule} Show the logical chain clearly step by step. "
            f"End with a clear final line formatted exactly as: Final Answer: {ans}\n"
            f"{_BANNED_PHRASES_HINT}"
        )
        return PrimerSeed(
            seed_id=f"logic_{tier}_{idx}",
            pillar="logic",
            difficulty_tier=tier,
            topic=f"logic_{fam}",
            prompt=prompt,
            verify_kind="logic",
            verify_meta={"expected": ans, "distractors": distractors, "family": fam},
        )

    if tier == "T1":
        fam = rng.choice(["rule_chain", "syllogism_natlog"])
        if fam == "rule_chain":
            rooms = rng.sample(_LOGIC_ROOMS, 4)
            colors = rng.sample(_LOGIC_COLORS, 4)
            # 3-step conditional chain: event0 -> event1 -> event2 -> event3
            conds = [
                f"Whenever the {rooms[0]} door is open, the {colors[0]} bell rings",
                f"Whenever the {colors[0]} bell rings, {people[0]} moves to the {rooms[1]}",
                f"Whenever {people[0]} moves to the {rooms[1]}, the {colors[1]} lamp turns on",
            ]
            trigger_on = rng.choice([True, False])
            if trigger_on:
                obs = f"This morning, the {rooms[0]} door is open."
                q = f"Does the {colors[1]} lamp turn on?"
                ans = "yes"
                distractors = ["no"]
                proof = "Door open -> bell rings -> moves to room -> lamp turns on (yes)."
            else:
                obs = f"This morning, the {colors[1]} lamp is completely off."
                q = f"Can the {rooms[0]} door be open?"
                ans = "no"
                distractors = ["yes"]
                proof = "By contrapositive: if the door were open, the lamp would have to be on; since it is off, the door cannot be open (no)."
            skeleton = f"Rules: {'; '.join(conds)}. Observation: {obs} Question: {q} Proof: {proof} Exact answer: {ans}."
        else:
            # Valid vs invalid quantifier monotonicity in plain English
            sub, sup = rng.choice(
                [("sparrow", "songbird"), ("beagle", "hound"), ("maple", "hardwood"), ("trout", "river fish"), ("viola", "string instrument")]
            )
            pred = rng.choice(["needs clean water", "migrates before frost", "stores winter fat", "carries a clear tone"])
            valid_case = rng.choice([True, False])
            if valid_case:
                skeleton = (
                    f"Premise 1: Every {sub} is a {sup}. Premise 2: Every {sup} {pred}. "
                    f"Conclusion to test: Every {sub} {pred}. "
                    f"Because 'every' transfers properties downward from a larger group ({sup}) to its subgroup ({sub}), "
                    f"the conclusion is guaranteed: yes."
                )
                ans = "yes"
                distractors = ["no"]
            else:
                skeleton = (
                    f"Premise 1: Every {sub} is a {sup}. Premise 2: Some {sup} {pred}. "
                    f"Conclusion to test: Some {sub} {pred}. "
                    f"This is NOT guaranteed because the {sup}s that {pred} might belong to a different kind of {sup}, not {sub}s: no."
                )
                ans = "no"
                distractors = ["yes"]

        prompt = (
            f"Write a clear plain-English reasoning mini-lesson (190-290 words) based on this verified logic problem:\n"
            f"{skeleton}\n"
            f"{open_rule} Walk through each step carefully without skipping any logical link. "
            f"End with a clear final line formatted exactly as: Final Answer: {ans}\n"
            f"{_BANNED_PHRASES_HINT}"
        )
        return PrimerSeed(
            seed_id=f"logic_{tier}_{idx}",
            pillar="logic",
            difficulty_tier=tier,
            topic=f"logic_{fam}",
            prompt=prompt,
            verify_kind="logic",
            verify_meta={"expected": ans, "distractors": distractors, "family": fam},
        )

    # T2: counterfactual edit OR 3-slot constraint elimination
    fam = rng.choice(["counterfactual_rule", "mini_zebra"])
    if fam == "counterfactual_rule":
        rooms = rng.sample(_LOGIC_ROOMS, 3)
        item = rng.choice(_LOGIC_ITEMS)
        # Normal rule vs counterfactual override
        skeleton = (
            f"In a quiet workshop, the usual rule is that the {item} is stored in the {rooms[0]} on sunny days "
            f"and in the {rooms[1]} on rainy days. However, today a temporary repair blocks the {rooms[1]}, "
            f"so any item that would go to the {rooms[1]} is rerouted to the {rooms[2]} instead. "
            f"Rain begins to fall at noon. Step 1 (normal rule): rain sends the {item} to {rooms[1]}. "
            f"Step 2 (override rule): {rooms[1]} is blocked, rerouting it to {rooms[2]}. "
            f"Question: where is the {item} stored today? Exact answer: {rooms[2]}."
        )
        ans = rooms[2]
        distractors = [rooms[0], rooms[1]]
    else:
        p0, p1, p2 = people[:3]
        cols = rng.sample(_LOGIC_COLORS, 3)
        # Unique assignment: p0->c0, p1->c1, p2->c2
        # Clues: p0 does NOT have c1 or c2 -> p0=c0; p1 does NOT have c2 -> p1=c1; therefore p2=c2
        clues = [
            f"{p0} does not carry the {cols[1]} bag and does not carry the {cols[2]} bag",
            f"{p1} does not carry the {cols[2]} bag",
            f"Each of {p0}, {p1}, and {p2} carries exactly one distinct bag ({cols[0]}, {cols[1]}, or {cols[2]})",
        ]
        target_p = rng.choice([p1, p2])
        ans = cols[1] if target_p == p1 else cols[2]
        distractors = [c for c in cols if c != ans]
        skeleton = (
            f"Clues: {'; '.join(clues)}. "
            f"Elimination: {p0} must have {cols[0]}. That leaves {cols[1]} and {cols[2]} for {p1} and {p2}. "
            f"Since {p1} cannot have {cols[2]}, {p1} must have {cols[1]}, leaving {cols[2]} for {p2}. "
            f"Question: which color bag does {target_p} carry? Exact answer: {ans}."
        )

    prompt = (
        f"Write a crisp plain-English logic deduction passage (220-340 words) solving this exact verified puzzle:\n"
        f"{skeleton}\n"
        f"{open_rule} Explicitly eliminate ruled-out possibilities in clear prose before stating the conclusion. "
        f"End with a clear final line formatted exactly as: Final Answer: {ans}\n"
        f"{_BANNED_PHRASES_HINT}"
    )
    return PrimerSeed(
        seed_id=f"logic_{tier}_{idx}",
        pillar="logic",
        difficulty_tier=tier,
        topic=f"logic_{fam}",
        prompt=prompt,
        verify_kind="logic",
        verify_meta={"expected": ans, "distractors": distractors, "family": fam},
    )


def _make_prose_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    topic = rng.choice(_PROSE_TOPICS)
    fmt = rng.choice(_PROSE_FORMATS[tier])
    name = rng.choice(_NAMES)
    name2 = rng.choice([n for n in _NAMES if n != name])
    place = rng.choice(_PLACES)
    mood = rng.choice(_SEASON_MOODS)
    open_rule = rng.choice(_OPENING_RULES)
    prompt = (
        f"Write {fmt} about {topic}, featuring {name} (and optionally {name2}) at {place} {mood}. "
        f"{open_rule} Keep the prose grounded, natural, and rich with exact everyday vocabulary. "
        f"{_BANNED_PHRASES_HINT}"
    )
    return PrimerSeed(
        seed_id=f"prose_{tier}_{idx}",
        pillar="prose",
        difficulty_tier=tier,
        topic=topic[:48],
        prompt=prompt,
        verify_kind="hygiene",
    )


def _make_science_seed(rng: random.Random, idx: int, tier: str) -> PrimerSeed:
    field_name, topic = rng.choice(_SCIENCE_TOPICS)
    name = rng.choice(_NAMES)
    name2 = rng.choice([n for n in _NAMES if n != name])
    place = rng.choice(_PLACES)
    mood = rng.choice(_SEASON_MOODS)
    style = rng.choice(_SCIENCE_STYLES[tier]).format(name=name, name2=name2, place=place)
    open_rule = rng.choice(_OPENING_RULES)
    prompt = (
        f"Topic ({field_name}): {topic} (context: {mood}).\n"
        f"{style} {open_rule} Make sure every physical or scientific claim is accurate and clearly explained. "
        f"{_BANNED_PHRASES_HINT}"
    )
    return PrimerSeed(
        seed_id=f"science_{tier}_{idx}",
        pillar="science",
        difficulty_tier=tier,
        topic=f"{field_name}:{topic[:40]}",
        prompt=prompt,
        verify_kind="hygiene",
    )


def sample_seed(
    rng: random.Random,
    idx: int,
    *,
    pillar: str | None = None,
    tier: str | None = None,
) -> PrimerSeed:
    """Sample one verified combinatorial seed across the 5 RFC-0001 pillars & T0/T1/T2 tiers."""
    if pillar is None:
        pillars = list(PILLAR_WEIGHTS.keys())
        weights = [PILLAR_WEIGHTS[p] for p in pillars]
        pillar = rng.choices(pillars, weights=weights, k=1)[0]
    if tier is None:
        tiers = list(TIER_WEIGHTS.keys())
        t_weights = [TIER_WEIGHTS[t] for t in tiers]
        tier = rng.choices(tiers, weights=t_weights, k=1)[0]

    if pillar == "prose":
        return _make_prose_seed(rng, idx, tier)
    if pillar == "math":
        return _make_math_seed(rng, idx, tier)
    if pillar == "code":
        return _make_code_seed(rng, idx, tier)
    if pillar == "science":
        return _make_science_seed(rng, idx, tier)
    if pillar == "logic":
        return _make_logic_seed(rng, idx, tier)
    raise ValueError(f"Unknown pillar={pillar!r}")


def build_seed_batch(
    n: int,
    *,
    start_idx: int = 0,
    seed: int = 202601,
    pillar: str | None = None,
    tier: str | None = None,
) -> list[PrimerSeed]:
    """Deterministically generate `n` seeds starting at `start_idx`."""
    rng = random.Random(seed + start_idx * 9973)
    return [sample_seed(rng, start_idx + i, pillar=pillar, tier=tier) for i in range(n)]
