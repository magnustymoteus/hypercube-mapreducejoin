"""
HyperCube Algorithm for Multi-Way Join in MapReduce
Based on: Beame, Koutris, Suciu - "Communication Steps for Parallel Query Processing" (2017)
"""

import random
import itertools
from collections import defaultdict


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_hash_fn(num_buckets, seed=None):
    rng = random.Random(seed)
    table = {}
    def h(val):
        if val not in table:
            table[val] = rng.randrange(num_buckets)
        return table[val]
    return h


# ── HyperCube setup ───────────────────────────────────────────────────────────

def compute_shares(num_servers, num_variables):
    share = max(1, int(round(num_servers ** (1.0 / num_variables))))
    return [share] * num_variables

def build_hypercube(shares):
    coords = list(itertools.product(*[range(s) for s in shares]))
    coord_to_id = {c: i for i, c in enumerate(coords)}
    return coords, coord_to_id


# ── Map phase ─────────────────────────────────────────────────────────────────

def map_relation(relation, var_indices, hash_fns, shares, coord_to_id):
    messages = defaultdict(list)
    num_vars = len(shares)
    for tup in relation:
        fixed = {}
        for local_i, global_i in enumerate(var_indices):
            fixed[global_i] = hash_fns[global_i](tup[local_i])
        free_dims = [i for i in range(num_vars) if i not in fixed]
        free_ranges = [range(shares[i]) for i in free_dims]
        for free_vals in itertools.product(*free_ranges):
            coord = []
            fi = 0
            for i in range(num_vars):
                if i in fixed:
                    coord.append(fixed[i])
                else:
                    coord.append(free_vals[fi])
                    fi += 1
            server_id = coord_to_id[tuple(coord)]
            messages[server_id].append(tup)
    return messages


# ── Reduce phase ──────────────────────────────────────────────────────────────

def local_join(server_data, hash_fns, var_indices_per_rel):
    rel_names = list(server_data.keys())
    if not rel_names:
        return []

    def join_two(left_dicts, right_dicts):
        results = []
        for ld in left_dicts:
            for rd in right_dicts:
                shared_keys = set(ld) & set(rd)
                if all(ld[k] == rd[k] for k in shared_keys):
                    results.append({**ld, **rd})
        return results

    first = rel_names[0]
    current = [
        {var: tup[i] for i, var in enumerate(var_indices_per_rel[first])}
        for tup in server_data[first]
    ]
    for name in rel_names[1:]:
        right_vars = var_indices_per_rel[name]
        right = [
            {var: tup[i] for i, var in enumerate(right_vars)}
            for tup in server_data[name]
        ]
        current = join_two(current, right)

    all_vars = set()
    for idxs in var_indices_per_rel.values():
        all_vars.update(idxs)

    results = []
    for d in current:
        if set(d.keys()) == all_vars:
            row = tuple(d[k] for k in sorted(d))
            results.append(row)
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def hypercube_join(relations, var_indices_per_rel, num_servers=8):
    all_vars = set()
    for idxs in var_indices_per_rel.values():
        all_vars.update(idxs)
    num_vars = max(all_vars) + 1

    shares = compute_shares(num_servers, num_vars)
    actual_servers = 1
    for s in shares:
        actual_servers *= s
    print(f"Variables        : {num_vars}")
    print(f"Shares per var   : {shares}  →  {actual_servers} servers used")

    coords, coord_to_id = build_hypercube(shares)
    hash_fns = [make_hash_fn(shares[i], seed=i * 42) for i in range(num_vars)]

    print("\n[MAP PHASE]  Routing tuples to servers ...")
    server_buckets = defaultdict(lambda: defaultdict(list))
    total_messages = 0

    for rel_name, tuples in relations.items():
        var_idxs = var_indices_per_rel[rel_name]
        msgs = map_relation(tuples, var_idxs, hash_fns, shares, coord_to_id)
        for sid, tups in msgs.items():
            server_buckets[sid][rel_name].extend(tups)
            total_messages += len(tups)

    loads = [sum(len(v) for v in server_buckets[s].values()) for s in range(actual_servers)]
    print(f"  Total tuples sent (with replication) : {total_messages}")
    print(f"  Max load on any server               : {max(loads)}")
    print(f"  Avg load per server                  : {sum(loads)/len(loads):.1f}")

    print("\n[REDUCE PHASE]  Each server joins its local data ...")
    all_results = set()
    for sid in range(actual_servers):
        local = local_join(server_buckets[sid], hash_fns, var_indices_per_rel)
        for row in local:
            all_results.add(row)

    return sorted(all_results)


# ── Input helpers ─────────────────────────────────────────────────────────────

def parse_value(s):
    """Parse a string as int, float, or leave as string."""
    s = s.strip()
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s

def input_relations():
    """
    Interactively prompt the user to define relations and their tuples.

    Relation syntax:  R(x, y, z)
    Tuple syntax:     1 2 3   or   1, 2, 3   (space or comma separated)
    Enter a blank line to finish adding tuples to a relation.
    """
    print("\nDefine your relations.")
    print("  Relation name + variables:  S1(x, y)  or  R(a, b, c)")
    print("  Enter tuples one per line (space or comma separated).")
    print("  Blank line = done with that relation.  'done' = no more relations.\n")

    relations = {}
    var_indices_per_rel = {}

    # Collect the global variable order as we encounter new variable names
    global_vars = []   # ordered list of all distinct variable names

    while True:
        raw = input("Relation (or 'done'): ").strip()
        if raw.lower() == "done":
            break
        if not raw:
            continue

        # Parse   Name(v1, v2, ...)
        if "(" not in raw or ")" not in raw:
            print("  ✗  Use format  Name(var1, var2, ...)")
            continue

        rel_name, rest = raw.split("(", 1)
        rel_name = rel_name.strip()
        var_part = rest.rstrip(")").strip()
        var_names = [v.strip() for v in var_part.split(",") if v.strip()]

        if not rel_name or not var_names:
            print("  ✗  Could not parse — try again.")
            continue

        # Register any new variables in the global order
        for v in var_names:
            if v not in global_vars:
                global_vars.append(v)

        print(f"  Enter tuples for {rel_name}({', '.join(var_names)}) — blank line when done:")
        tuples = []
        while True:
            traw = input(f"    {rel_name} tuple: ").strip()
            if not traw:
                break
            # Strip optional surrounding parens, then split on comma or space
            traw = traw.strip().lstrip("(").rstrip(")")
            parts = [p for p in traw.replace(",", " ").split() if p]
            if len(parts) != len(var_names):
                print(f"  ✗  Expected {len(var_names)} value(s), got {len(parts)} — try again.")
                continue
            tuples.append(tuple(parse_value(p) for p in parts))

        if not tuples:
            print(f"  (no tuples entered for {rel_name}, skipping)")
            continue

        relations[rel_name] = tuples
        var_indices_per_rel[rel_name] = [global_vars.index(v) for v in var_names]
        print(f"  ✓  {rel_name}: {len(tuples)} tuple(s) stored.\n")

    return relations, var_indices_per_rel


def input_num_servers():
    while True:
        raw = input("\nNumber of servers [8]: ").strip()
        if not raw:
            return 8
        try:
            n = int(raw)
            if n >= 1:
                return n
        except ValueError:
            pass
        print("  ✗  Please enter a positive integer.")


# ── Preset demos ──────────────────────────────────────────────────────────────

def demo_triangle():
    print("\n--- Triangle preset loaded ---")
    S1 = [(0, 1)]
    S2 = [(1, 2)]
    S3 = [(2, 0)]
    relations = {"S1": S1, "S2": S2, "S3": S3}
    var_indices = {"S1": [0, 1], "S2": [1, 2], "S3": [2, 0]}
    return relations, var_indices

def demo_chain():
    print("\n--- Chain preset loaded ---")
    S1 = [(0,1),(1,2),(2,3)]
    S2 = [(1,10),(2,20),(3,30)]
    S3 = [(10,100),(20,200),(30,300)]
    relations = {"S1": S1, "S2": S2, "S3": S3}
    var_indices = {"S1": [0,1], "S2": [1,2], "S3": [2,3]}
    return relations, var_indices


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  HyperCube Multi-Way Join")
    print("=" * 55)
    print("\nHow would you like to provide input?")
    print("  1  Enter relations interactively")
    print("  2  Triangle join preset  C3(x,y,z) = S1(x,y), S2(y,z), S3(z,x)")
    print("  3  Chain join preset     L3(x,y,z,w) = S1(x,y), S2(y,z), S3(z,w)")

    choice = input("\nChoice [1]: ").strip() or "1"

    if choice == "2":
        relations, var_indices = demo_triangle()
        num_servers = input_num_servers()
    elif choice == "3":
        relations, var_indices = demo_chain()
        num_servers = input_num_servers()
    else:
        relations, var_indices = input_relations()
        if not relations:
            print("No relations entered — exiting.")
            return
        num_servers = input_num_servers()

    print("\n" + "=" * 55)
    results = hypercube_join(relations, var_indices, num_servers=num_servers)
    print(f"\n[RESULT]  {len(results)} tuple(s) found:")
    for row in results:
        print(f"  {row}")


if __name__ == "__main__":
    main()
