# FAQE reference

Commands, tasks, request fields and settings.

[README](../README.md) · [Documentation](README.md) · [Guide](guide.md) · [Reference](reference.md)

## Commands

| Command | What it does |
| --- | --- |
| `faqe catalog` | Print the request schema and one example of each task |
| `faqe import FILE` | Translate a standard file (`.json`, `.gph`/`.rudy`, `.col`, `.mtx`, `.qubo`, `.opb`, `.lp`, `.cnf`, `.wcnf`, `.fcidump`, `.qasm`) into a canonical request JSON |
| `faqe solve [FILE]` | Solve the request from `FILE` (any supported format) or standard input JSON |
| `faqe judge [FILE]` | Rule on the claim JSON from `FILE` or standard input |
| `faqe example [TASK]` | Run the built-in example of one task, or of all seventeen |
| `faqe benchmark TASK` | Compare a task with its archive or offline control. `TASK` is a task name, `discovery` or `all` |
| `faqe mcp` | Serve the Model Context Protocol over standard input and output |
| `faqe --version` | Print the version |

| Option of `benchmark` | Meaning |
| --- | --- |
| `--width N` | For `rcs`, run only the circuits on `N` qubits |
| `--backend auto` or `--backend fresh` | For `rcs`, both compute probabilities from the original gate programs |

Results and errors are JSON. An error is an object with an `error` field.

## Request fields

Every request has a `task`. The table follows [catalog.json](../rust/catalog.json), which `faqe catalog` prints in full.

| Task | Field | Accepts | |
| --- | --- | --- | --- |
| `maxcut` | `n` | integer from `1` to `4096` | required |
| | `edges` | list of up to `100000` triples `[u, v, weight]` | required |
| | `shots` | integer from `1` to `4096` | default `4096` |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| | `refine` | boolean | default `true` |
| `independent_set` | `n` | integer from `1` to `4096` | required |
| | `edges` | list of up to `100000` pairs | required |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| `knapsack` | `values` | list of `1` to `512` integers | required |
| | `weights` | list of `1` to `512` lists | required |
| | `capacity` | list of `1` to `512` positive integers | required |
| | `shots` | integer from `1` to `4096` | default `1000` |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| `spin` | `n` | integer from `2` to `256` | default `32` |
| | `times` | list of `1` to `4096` numbers | required |
| `nitrogen` | `bond_angstrom` | number from `0.7` to `3` | default `1.1` |
| `rcs` | `n` | integer from `1` to `512` | required |
| | `family` | one of `cycle`, `pairs`, `clique`, `custom` | default `custom` |
| | `gates` | list of up to `5000` gates | optional |
| | `shots` | integer from `1` to `4096` | default `100` |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| | `cells` | integer from `0` to `65536` | default `65536` |
| `backtracking` | `n` | integer from `1` to `12` | required |
| | `clauses` | list of up to `1024` lists | required |
| | `bits` | integer from `1` to `9` | default `6` |
| `polynomial_learning` | `table` | list of `2` to `4096` integers | required |
| | `degree` | integer from `1` to `4` | default `2` |
| `simon` | `table` | list of `2` to `4096` integers | required |
| | `shots` | integer from `1` to `4096` | default `32` |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| `amplitude_estimation` | `amplitudes` | list of `2` to `4096` numbers | required |
| | `good` | list of up to `4096` integers | required |
| | `bits` | integer from `1` to `12` | default `5` |
| `group_testing` | `table` | list of `2` to `4096` integers | required |
| | `shots` | integer from `1` to `128` | default `16` |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| `qubo` | `n` | integer from `1` to `4096` | required |
| | `linear` | list of `[i, weight]` pairs | default `[]` |
| | `quadratic` | list of `[u, v, weight]` triples | default `[]` |
| | `terms` | list of `[[v0, ...], weight]` PUBO terms | default `[]` |
| | `constant` | number up to ±10¹⁰⁰ | default `0` |
| | `sense` | `max` or `min` | default `max` |
| | `shots` | integer from `1` to `4096` | default `1000` |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| `ilp` | `n` | integer from `1` to `512` | required |
| | `objective` | list of `n` signed integers up to ±10¹² | required |
| | `constraints` | list of up to `512` `{coeffs, op, rhs}` objects (`<=`, `>=`, `==`) | default `[]` |
| | `sense` | `max` or `min` | default `max` |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| `sat` | `n` | integer from `1` to `4096` | required |
| | `clauses` | list of DIMACS hard clauses | default `[]` |
| | `soft` | list of `[clause, weight]` weighted soft clauses | default `[]` |
| `chemistry` | `fcidump` | raw FCIDUMP text string (up to 16 MiB) | optional |
| | `norb`, `nelec`, `ms2` | explicit orbital count (`2..=64`), electrons and spin projection | if no `fcidump` |
| | `core`, `one_body`, `two_body` | nuclear repulsion and 0-indexed integrals | default `0`, `[]`, `[]` |
| | `max_determinants` | integer from `1` to `65536` | default `2048` |
| | `epsilon` | Heat-Bath threshold from `1e-12` to `1.0` | default `1e-4` |
| | `pt2` | boolean (Epstein-Nesbet PT2) | default `true` |
| `circuit` | `qasm` | OpenQASM 2.0 source string (1–512 qubits) | required |
| | `observable` | list of `{coeff, pauli}` terms | optional |
| | `shots` | integer from `1` to `4096` | default `100` |
| | `seed` | integer from `0` to 2⁶⁴ − 1 | default `0` |
| | `method` | `auto`, `stabilizer`, `statevector`, `pauli` or `mps` | default `auto` |
| | `truncation` | Pauli truncation threshold `0..=1` | default `1e-4` |
| | `max_terms` | max active Pauli strings `1..=262144` | default `16384` |
| | `max_bond` | MPS bond dimension `1..=256` | default `64` |
| `hamiltonian` | `n` | integer from `1` to `64` | required |
| | `terms` | list of `1` to `100000` `{coeff, pauli}` terms | required |
| | `mode` | `ground_state` or `dynamics` | default `ground_state` |
| | `times` | list of up to `4096` times (`0..=1e4`) | for `dynamics` |
| | `observable` | list of `{coeff, pauli}` terms | default mean `Z` |
| | `initial_state` | length-`n` binary state | default all `0` |
| | `max_bond` | MPS bond dimension `1..=128` | default `32` |
| | `dt` | TEBD Trotter step (`1e-4..=1.0`) | default `0.05` |

Edges join vertices numbered from zero. In `backtracking`, a clause lists literals numbered from one, and a negative number negates the variable. A `table` has one entry per input, so its length is a power of two.

## Claim fields

`faqe judge` takes a `request` for `maxcut`, `independent_set`, `knapsack`, `qubo`, `ilp`, `sat` (weighted MaxSAT), `chemistry` or `hamiltonian` (`ground_state`) and a `claim` with at least one of these fields.

| Field | Accepts |
| --- | --- |
| `answer` | list of integers, in the form that `faqe solve` returns for the task |
| `value` | number, what `faqe solve` calls `best` |

The result holds FAQE's own `best`, `answer` and `proof` and adds three fields.

| Field | Meaning |
| --- | --- |
| `verdict` | `best_possible`, `beaten`, `impossible`, `invalid` or `open`, as the [guide](guide.md#judge-a-claim) explains |
| `reason` | Why, in words |
| `claimed` | The claimed value, or what the claimed answer is worth. Null if the answer is invalid and no value was claimed |

## Settings

| Variable | Meaning |
| --- | --- |
| `FAQE_CACHE` | Where downloaded archives are kept. The default is `~/.cache/faqe` |

## MCP tools

| Tool | Matches |
| --- | --- |
| `catalog()` | `faqe catalog` |
| `solve(request)` | `faqe solve` |
| `judge(request, claim)` | `faqe judge` |
| `example(task)` | `faqe example TASK` (one task) |
| `benchmark(task, width=None, backend="auto")` | `faqe benchmark TASK` (one task or `discovery`) |

## Data

Each archived file has a pinned revision, a size limit and a SHA-256 in [sources.json](../src/faqe/data/sources.json). The [notices](../src/faqe/data/NOTICE.md) give the source and terms of every dataset, including the noncommercial restriction on the IonQ Forte data.
