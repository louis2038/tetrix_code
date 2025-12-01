#import "@preview/physica:0.9.4": *
#import "@preview/cetz:0.4.0": canvas
#import "@preview/dashy-todo:0.0.3": todo

#set quote(block: true)

#set text(lang: "en")

#import "@preview/theorion:0.3.3": *
#import cosmos.fancy: *
#show: show-theorion


#set heading(numbering: "1.1.")

#import "@preview/cetz:0.4.2"

#let ph = cetz.canvas(padding: (3pt,1pt),{
  import cetz.draw: *
  scale(0.1)
  set-style(stroke: (thickness: 0.3pt))

  rect((0,0),(1,1))
  rect((0,1),(1,2))
  rect((0,2),(1,3))
})

#let pr = cetz.canvas(padding: (3pt,1pt),{
  import cetz.draw: *
  scale(0.1)
  set-style(stroke: (thickness: 0.3pt))

  rect((0,0),(1,1))
  rect((0,1),(1,2))
  rect((1,1),(2,2))
})

#title("Baby-Tetris: Report for Task 1")

This report was written by Louis Triouleyre and Julian Zenker. We study Baby‑Tetris as a Markov Decision Process (MDP) and design two solvers: a finite‑horizon dynamic programming baseline and an infinite‑horizon discounted Value Iteration algorithm, plus a memory‑reduction heuristic. Beyond describing the algorithms, we focus on why we made these design choices and how they interact with the implementation (board structure, parallelism, and memory usage).

= Contexte

We consider a simplified Tetris variant on an $N times M$ board with only two pieces:
- $ph$: a vertical or horizontal 3‑block bar,
- $pr$: an L‑shaped tetromino with four orientations.

At each step a piece is drawn uniformly at random from ${ph, pr}$, placed instantly at some column and orientation, and any full lines are cleared. The goal is to maximize the (discounted) sum of cleared‑line rewards.

Our initial intuition was that games on such a small board would end quickly: we expected the stack to reach the top after a moderate number of pieces, so a finite horizon $H$ would be enough to capture “all relevant futures”. We therefore started with a finite‑horizon formulation to:
- validate the modeling and Rust implementation on a controlled problem, and
- explore how far we could push the horizon $H$ on $(N,M) = (5,5)$ using parallelism.

This intuition turned out to be wrong: with good decisions, the agent almost never loses and often reaches the horizon. That observation motivated a second, infinite‑horizon formulation that better reflects very long games and long‑term reward shaping, together with heuristics to keep memory under control.

= Modélisation

== State, actions and transitions

We denote by $BB subset {0,1}^{N times M}$ the set of all possible board configurations on an $N times M$ grid, and by $PP := \{ph, pr\}$ the set of possible pieces. A state encodes both the current board and the next piece:
$
  cal(S) = BB times PP
$

Actions depend on the piece:
$
  cal(A)_ph = {1,dots,n} crossproduct {arrow.t,arrow.r} \
  cal(A)_pr = {1,dots,n-1} crossproduct {arrow.br,arrow.bl,arrow.tr,arrow.tl}
$
For $ph$ we can place the bar in each of the $N$ columns, either vertically or horizontally. For $pr$ we must respect the width of the L‑shape, hence the $N-1$ possible columns and four orientations corresponding to the position of the empty corner.

Given a board $b in BB$, a piece $p in PP$ and an action $a in cal(A)_p$, we define
$
  g_p : BB times cal(A)_p -> BB
$
to be the deterministic transition function that places $p$ on $b$ according to $a$, clears full lines, and returns the next board $b' = g_p (b,a)$, or declares the move losing if the piece would stick out of the board.

The reward function $r_p : BB times cal(A)_p -> RR$ is:
- 1 point for one cleared line,
- 3 points for two cleared lines,
- 6 points for three cleared lines.

We assume the next piece is drawn independently at each step,
$
  P(p' = ph) = P(p' = pr) = 1/2.
$

== Finite‑horizon value function

We first consider a finite‑horizon MDP
$
  cal(M) = (cal(S), cal(A), r, P, H)
$
with horizon $H$. For $(b,p) in cal(S)$ and time $t in {0,dots,H}$, we define $V_t (b,p)$ as the maximum expected cumulative reward from time $t$ to $H$ when starting in $(b,p)$.

The terminal condition is
$
  V_H (b,p) = 0 quad forall (b,p).
$
For $t < H$ the backward recurrence is
$
  V_t (b,p) = max_((i,o) in A_p) { r_p (b,i,o) + 1/2 V_(t+1) (g_p (b,i,o) , p) + 1/2 V_(t+1) (g_p (b,i,o), p)}
$

This recursion is the mathematical specification of our finite‑horizon solver. In code, it is implemented recursively as `value(board, piece, t)` in `src/finite_horizon.rs`, which expands the game tree until depth $H$ and aggregates values on the way back.

== Infinite‑horizon discounted formulation

Since in practice the game can last arbitrarily long, we also consider a discounted infinite‑horizon MDP with discount factor $lambda in ]0,1[$.

For a fixed policy $pi$ and initial state $s = (b,p)$, the discounted value is
$
  V^pi_lambda (s) = EE_pi ( sum_(t=1)^T lambda^(t-1) r ( S_t,pi (S_t) ) | S_1 = s )
$

We approximate $V^*_lambda$ using the standard #smallcaps("ValueIteration") to compute an $epsilon$-optimal policy is the following:
- Init $V <- "zero vector"$
- repeat until convergence:
  - for $(b,p) in cal(S)$ do
    - $V_"new" (b,p) <- max_(a in cal(A)_p) {r_p (b,a) + λ 1/2 V (g_p (b,a), ph) + /*λ*/ 1/2 V (g_p (b,a), pr)}$
  - $V <- V_"new"$

Because the bottleneck is the size of the state space $BB times PP$, we choose Value Iteration instead of Policy Iteration: we only store scalar values per state, and we can grow the set of visited states incrementally, which fits better with our on‑the‑fly exploration strategy (see below).

= Horizon fini

== Motivation for starting with finite horizon

We deliberately started with the finite‑horizon case. The idea was:
- The board is small, so we expected the stack to hit the top quickly, making long‑term effects negligible.
- Finite‑horizon dynamic programming is easier to reason about and to debug: there is a clear base case at $t = H$.

This would have allowed us to validate all components (board representation, transition function, reward mapping) without committing to a potentially expensive infinite‑horizon computation.

However, experiments contradicted this expectation: once the policy is even moderately sensible, the agent almost never loses and often reaches the horizon. In other words, for realistic horizons $H$ the process is more limited by $H$ than by actually losing the game. This observation is a key motivation for our later infinite‑horizon formulation.

== Recursive unrolling instead of explicit terminal states

In the finite‑horizon solver we do not try to hand‑craft terminal conditions for “good” or “bad” end boards: the combinatorics of final configurations is too rich, and it would be hard to justify any specific choice.

Instead, we:
- fix a horizon $H$,
- unroll the tree of possibilities recursively down to depth $H$ using `value(b,p,t)`, and
- implicitly perform back‑propagation when the recursion unwinds: each node’s value is the maximum over its children plus the immediate reward.

Conceptually, this is equivalent to enumerating all reachable leaves at depth $H$ and then performing a dynamic programming sweep backward in time, but the recursive formulation is simpler to express in Rust and interfaces naturally with our memoization scheme.

== Parallel exploration of the finite tree

Each node’s action set is independent, so the maximization
$
  max_{a in cal(A)_p} {dots}
$
can be parallelized. In `src/finite_horizon.rs` we:
- maintain one concurrent map per timestep (`Vec<DashMap<...>>`) to memoize $(b,p,t) mapsto V_t (b,p)$,
- use `rayon::par_iter` to evaluate all actions in parallel when computing both `value` and `find_best_action`.

This design allows us to explore $5 times 5$ boards in a few minutes and push horizons up to roughly $H approx 500$. While this is not formally optimal (we still cut off at $H$), the resulting policies are empirically very close to optimal for our benchmarks.

= Horizon infini

== Why we move to infinite horizon

Because the finite‑horizon agent tends to survive until the horizon, the choice of $H$ becomes arbitrary: increasing $H$ keeps improving the solution without revealing a “natural” end of the game. This is a strong signal that the underlying problem is inherently long‑term.

We therefore switch to a discounted infinite‑horizon formulation with a discount factor $lambda$ close to 1 (e.g. $lambda = 0.99$). This balances:
- long‑term planning (large $lambda$) so that clearing lines far in the future still matters, and
- numerical stability and convergence speed (we cannot take $lambda = 1$).

== Value Iteration and state‑space considerations

The main difficulty is the size of the state space $BB times PP$ (board plus current piece). We cannot enumerate all boards in advance; instead we expand only those that are actually reachable from the empty board.

We use a concurrent hash table `TValue` as our value function representation, implemented in `src/infinite_horizon.rs`. The algorithm is:

- Initialize the table with a single entry: the empty board with each piece,
  $
    V_0("empty", ph) = 0, quad V_0("empty", pr) = 0.
  $
- For each iteration $k$:
  - iterate over all currently known states $(b,p)$,
  - enumerate all feasible actions $a in cal(A)_p$,
  - generate successor boards $b' = g_p(b,a)$,
  - compute candidate values
    $
      q(b,p,a) = r_p(b,a) +
      lambda 1/2 V_k (b', ph) +
      lambda 1/2 V_k (b', pr),
    $
  - update $V_(k+1)(b',dot)$ whenever a better value is found, inserting new states into the table on the fly.

This effectively intertwines two processes:
- growing the set of reachable boards, and
- applying the Bellman operator on those boards.

That structure makes early stopping meaningful: we can stop once the sup‑norm difference $|V_(k+1) - V_k|_infinity$ is below a threshold $epsilon$, without ever having enumerated all boards.

== Parallelism within iterations

Because $V_(k+1)$ depends on $V_k$, we cannot parallelize across iterations. However, within each iteration:
- the updates for different states $(b,p)$ are independent given $V_k$,
- action evaluations for a fixed state are also independent.

We exploit this by iterating over the current keys of `VType` with `par_iter` and parallelizing the Bellman updates. On a 20‑core machine, this yields speedups of roughly $times 5-10$ compared to the serial version.

For $(N,M) = (4,4)$ and a discount $lambda$ very close to 1, we typically perform about 100 iterations in approximately 5 seconds. For $(5,5)$ boards with $lambda = 0.99$ and tolerance $epsilon = 10^{-1}$, the method converges quickly and allows us to precompute $V^*$ and then simulate very long games.

= Implémentation technique

== Board structure

The core data structure is:
```rust
Board<const N: usize, const M: usize> {
    rows: [u64; M],
    heights: [u16; N],
}
```
Each row is packed into a `u64` (one bit per cell), and we maintain a small `heights` array for the column heights. This design has several advantages:
- compact memory footprint, which is crucial when storing thousands or millions of boards in hash maps,
- very fast equality and hashing (arrays of integers),
- $O(1)$ access to the height of each column for placement feasibility checks.

Full lines are detected by masking each row with `(1 << N) - 1`, and clearing lines consists of compacting non‑full rows downward and resetting the remaining rows to zero. We then recompute the column heights, keeping subsequent placements simple and fast.

Pieces are represented by two enums:
- `Piece` to distinguish $ph$ and $pr$,
- `Orientation` to encode the allowed orientations for each piece.

Placement functions such as `try_place_ph` and `try_place_pr` mutate a `Board` in place and return `Option<usize>` (the number of cleared lines) to represent infeasible moves safely. The reward helper `reward_from_lines` maps this count to the scoring scheme above.

== Finite‑horizon solver in Rust

The finite‑horizon dynamic programming is implemented in `src/finite_horizon.rs`:
- `value(board, piece, t, horizon, tables, lambda)` recursively computes $V_t (b,p)$ with memoization.
- We store one `DashMap` per timestep in a `Vec<DashMap<...>>` so that once we move past time $t$, we can clear earlier maps in $O(1)$ by dropping them.
- `find_best_action` performs the maximization over actions using `rayon::par_iter` to exploit that all candidate actions are independent.
- `play_optimal_game_finite` uses the already computed `value` tables to simulate a game greedily, reusing the memoized values and displaying only a subset of moves for readability.

This structure neatly mirrors the mathematical recursion while staying efficient in memory and naturally enabling parallelism.

== Infinite‑horizon solver in Rust

The infinite‑horizon solver lives in `src/infinite_horizon.rs`:
- `type VType<N,M> = DashMap<(Board<N,M>, Piece), Value>` stores $V(b,p)$ for visited states.
- `calculate_max_equation` (and related helpers) implement the Bellman update by enumerating actions for a given state.
- `ensure_successor_states` enumerates all successor states and inserts them into `VType` if they are new.
- `value_iteration_infinite(lambda, epsilon, max_iters, &VType)` runs Value Iteration until the change falls below `epsilon` or `max_iters` is reached, printing progress information such as `VI iter ...`.
- `play_optimal_game_infinite` simulates an “optimal” game by greedily picking the action that maximizes the right‑hand side of the Bellman equation using the converged `VType`.

We again rely on `rayon` to parallelize the per‑iteration loop over states and use `DashMap` to safely share the value table across threads.

== Parallelism and concurrency

Across both solvers, the main parallel patterns are:
- parallel maximization over actions at a given state (finite and infinite horizon),
- parallel iteration over the set of current states (infinite horizon),
- thread‑safe shared maps (`DashMap`) to avoid explicit locking.

This combination makes it possible to exploit many cores effectively, which is critical for exploring large portions of the state space within a reasonable time.

= Horizon infini heuristique

== Motivation: memory bottleneck

In the infinite‑horizon setting, the main bottleneck is memory: in principle we must store a value for every visited board configuration and piece. Even if we restrict ourselves to boards reachable from the empty state, the number of distinct boards grows quickly with the depth of exploration and the board size.

To mitigate this, we explored a heuristic that deliberately compresses the board representation while preserving most of the relevant structure for decision‑making.

== Truncated‑surface board representation

The key observation is that, in most games, only the “surface” of the stack matters for placement decisions: deep holes far below the highest occupied cell of a column are rarely re‑opened.

We therefore propose a truncated board representation:
- for each column, we keep only the cells within a bounded depth $d$ under the local height (e.g. $d = 2$ or $d = 3$),
- any cell deeper than that is treated as filled.

Conceptually, this constructs a “fake board” that is identical to the true board near the surface, but where everything below depth $d$ is solid. This has two effects:
- the number of distinct board shapes is dramatically reduced,
- some rewards are over‑estimated, because the heuristic may consider that a line can be cleared thanks to blocks that are, in reality, empty.

Despite this bias, decision‑making is still dominated by the local geometry near the surface, so the heuristic can still capture a good policy in practice.

== Empirical impact

Empirically:
- for $d = 3$, the memory usage is still high on $(5,5)$ boards; we remain limited by the size of the value table.
- for $d = 2$, the state space shrinks sufficiently to make $(5,5)$ boards tractable with our hardware, while the resulting policy remains reasonable.

This heuristic is not exact, but it offers a practical trade‑off between memory consumption and policy quality. It also opens the door to more sophisticated abstractions of the board geometry.

= Benchmarks

We summarize our main empirical findings to illustrate the effect of our design choices.

== Finite horizon

On the reference configuration $(N,M) = (5,5)$:
- the finite‑horizon solver with memoization and per‑timestep eviction comfortably handles horizons around $H approx 50$ without exhausting memory,
- with full parallelization of the action maximization, we can push horizons to roughly $H approx 500$ in a few minutes on a multi‑core machine,
- the resulting policies are empirically very close to optimal: increasing $H$ further yields diminishing returns relative to the computational cost.

These experiments validated both the modeling and the correctness of the implementation, and motivated moving to the infinite‑horizon discounted setting for truly long games.

== Infinite horizon

For the infinite‑horizon discounted solver:
- on $(5,5)$ boards with $lambda = 0.99$ and tolerance $epsilon = 10^{-1}$, Value Iteration converges quickly using the incremental exploration strategy, without ever enumerating all boards,
- after convergence, we can simulate very long games (up to millions of pieces) by greedily following the precomputed $V^*$; action selection is $O(1)$ since it only requires a small number of hash‑table lookups and local board updates,
- for $(4,4)$ boards, the per‑iteration parallelism yields speedups of about $times 5$–$times 10$ and allows us to run around 100 iterations in roughly 5 seconds on a 20‑core machine.

These results show that our combination of compact board representation, parallelism, and incremental state‑space growth is effective in practice.

= Conclusion

We started from a simple finite‑horizon formulation because we expected Baby‑Tetris games to be short and because finite‑horizon dynamic programming is easy to reason about. The experiments showed the opposite: the agent can play almost indefinitely, so the horizon becomes an artificial limitation rather than an inherent property of the game.

This realization led us to an infinite‑horizon discounted formulation solved by Value Iteration, where the dominant design concern is the size of the state space. We addressed this by:
- using a compact, hash‑friendly board representation,
- growing the reachable state set on the fly,
- parallelizing both finite and infinite‑horizon computations,
- and exploring a truncated‑surface heuristic to further reduce memory.

Overall, these design choices produce an implementation that is both conceptually close to the MDP theory taught in class and practically capable of handling non‑trivial board sizes and long games on multi‑core hardware.
