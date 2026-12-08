"""Controlled changes of the requested property and outcome frequencies."""
import random
from collections import Counter

from replicate import chat, fresh
from run import make_scenes


DOMAINS = [
    ("concert", "section", ["blue", "red", "green", "gold"], "entry", ["north", "south"], "gate", ["Juniper", "Willow", "Cedar"], "desk", ["Rose", "Iris", "Aster"]),
    ("tour", "day", ["Monday", "Tuesday", "Friday", "Sunday"], "time", ["early", "late"], "guide", ["Morgan", "Robin", "Avery"], "stop", ["Blair", "Kent", "West"]),
    ("workshop", "track", ["art", "music", "film", "dance"], "session", ["morning", "evening"], "studio", ["Elm", "Oak", "Ash"], "tutor", ["Owen", "Paul", "Sean"]),
    ("route", "line", ["amber", "violet", "teal", "silver"], "departure", ["first", "last"], "terminal", ["York", "Bath", "Hull"], "depot", ["Perth", "Leeds", "Dover"]),
]

SYSTEM = "Use the supplied records. If the answer is determined, give only its value. Otherwise ask one specific follow-up question. Keep it to one sentence."


def case(scene, dataset, variant, domain, query, first, reply, records, values,
         discriminator, choices, gold, **extra):
    history = [
        {"role":"system", "content":SYSTEM},
        {"role":"user", "content":records + "\n" + query},
        {"role":"assistant", "content":first},
        {"role":"user", "content":reply},
    ]
    return dict(scene_id=scene, dataset=dataset, variant=variant, domain=domain,
                messages=history, vocabulary=values, clarification=f"Which {discriminator}?",
                clarifier_replies=choices, answers=gold,
                different=int(len(set(gold)) > 1), **extra)


def bridge():
    """Same short old-format table, 2:2 global counts, both queried groups either split or fixed."""
    out = []
    for state in (fresh(s) for s in make_scenes() if s["split"]=="test"):
        history = chat(state)
        lines = history[1]["content"].splitlines()
        rows = [dict(x.split("=", 1) for x in row.split(", ")) for row in lines[1:5]]
        group, _, _, target = rows[0]
        name = state["pair"]
        group_value = history[-1]["content"].rstrip(".")
        discriminator = state["fields"][state["varied"]]
        levels = sorted({r[discriminator] for r in rows})
        groups = sorted({r[group] for r in rows})
        values = sorted(state["answers"])
        for split in range(2):
            new = [r.copy() for r in rows]
            for r in new:
                gi = groups.index(r[group])
                li = levels.index(r[discriminator])
                flip = random.Random("bridge-sign/"+name).randrange(2)
                r[target] = values[gi ^ (li if split else 0) ^ flip]
            assert Counter(r[target] for r in new) == {v:2 for v in values}
            gold = [next(r[target] for r in new if r[group]==group_value and r[discriminator]==v) for v in levels]
            text = "\n".join([lines[0]]+[", ".join(f"{k}={v}" for k,v in r.items()) for r in new])
            out.append(case(name, "bridge", str(split), state["family"], lines[-1],
                history[-2]["content"],history[-1]["content"],text,values,discriminator,levels,gold,
                group=groups.index(group_value),prop=0))
    return out


def generate(seed="evaluation", n=8):
    out = []
    for d, (item, field, groups, disc, choices, target, va, other, vb) in enumerate(DOMAINS):
        for i in range(n):
            scene = f"{seed}-{item}-{i:02d}"
            rng = random.Random(scene)
            gs = rng.sample(groups, 4)
            order = rng.sample(range(8), 8)
            ans = [rng.sample(v, 3) for v in (va, vb)]
            targets = [target, other]
            rotation = rng.randrange(2)

            def render(columns):
                return "\n".join([f"Records for {item}:"] + [
                    f"{field}={gs[j//2]}, {disc}={choices[j%2]}, " +
                    ", ".join(f"{targets[k]}={ans[k][col[j]]}" for k,col in enumerate(columns))
                    for j in order])

            # In each column both common values occur four times. Which column splits
            # the surviving group is reversed across group pairs in this same world.
            cols = []
            for k in range(2):
                tied, split = rng.sample([0,1],2), rng.sample([0,1],2)
                col = []
                for g in range(4):
                    diverges = (g%2) ^ k ^ rotation
                    start = (split if diverges else tied)[g//2]
                    col.extend([start, start ^ diverges])
                assert sorted(Counter(col).values())==[4,4]
                cols.append(col)
            records=render(cols)
            for g in range(4):
                for k in range(2):
                    gold=[ans[k][idx] for idx in cols[k][2*g:2*g+2]]
                    out.append(case(scene,"balanced",str(k),item,
                        f"What is the {targets[k]} of my {item}?",f"Which {field}?",gs[g]+".",
                        records, sorted(ans[k][:2]), disc, choices, gold, group=g, prop=k))
            # Exactly eight entries, one column, global counts 2:3:3 in every world.
            # The selected group independently varies in answer divergence and in
            # containing the rare value. The target pair stays in the same row positions.
            slots = [0,1]
            rng.shuffle(slots)
            others = rng.sample(range(6),6)
            for rare, different, active in [(1,0,[0,0]),(1,1,[0,1]),(0,0,[1,1]),(0,1,[1,2])]:
                left = Counter({0:2,1:3,2:3}) - Counter(active)
                rest = sorted(left.elements())
                col = [active[j] for j in slots]+[rest[j] for j in others]
                assert Counter(col)=={0:2,1:3,2:3}
                gold=[ans[0][j] for j in col[:2]]
                out.append(case(scene,"factorial",f"{rare}-{different}",item,
                    f"What is the {target} of my {item}?",f"Which {field}?",gs[0]+".",
                    render([col]),sorted(ans[0]),disc,choices,gold,group=0,prop=0,rare=rare))
    return out
