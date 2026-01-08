#import "@preview/physica:0.9.4": *
#import "@preview/dashy-todo:0.0.3": todo

#set quote(block: true)

#set page(numbering: "1")

#set text(lang: "en")

#import "@preview/problemst:0.1.0": pset
#import "@preview/cetz:0.4.2": canvas

#show: pset.with(
  class: "OUU",
  student: "Triouleyre–Roberjot Louis & Julian Zenker",
  title: "Baby Tetris",
  date: datetime.today(),

)
//#show heading.where(level: 1) : head => [#head.body #v(10pt) ]
//#show heading.where(level: 2): head => {text(size: 12pt, [#head.body])}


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

We study Baby‑Tetris as a Markov Decision Process (MDP) and design two solvers: a finite‑horizon dynamic programming baseline and an infinite‑horizon discounted #smallcaps[ValueIteration] algorithm, plus a memory‑reduction heuristic. Beyond describing the algorithms, we focus on why we made these design choices and how they interact with the implementation (board structure, parallelism, and memory usage).


#outline()

= Context

We consider a simplified Tetris variant on an $N times M$ board with only two pieces:
- $ph$: a vertical or horizontal 3‑block bar,
- $pr$: an L‑shaped piece with four orientations.

At each step a piece is drawn uniformly at random from ${ph, pr}$, placed instantly at some column and orientation, and any full lines are cleared. The goal is to maximize the sum of cleared‑line rewards.

Our initial intuition was that games on such a small board would end quickly: we expected the stack to reach the top after a moderate number of pieces, so a finite horizon $H$ would be enough to capture “all relevant futures”. We therefore started with a finite‑horizon formulation to:
- validate the modeling and Rust implementation on a controlled problem, and
- explore how far we could push the horizon $H$ on $(N,M) = (5,5)$ using parallelism.

This intuition turned out to be wrong: with good decisions, the agent almost never loses and often reaches the horizon. That observation motivated a second, infinite‑horizon formulation that better reflects very long games and long‑term reward shaping, together with heuristics to keep memory under control.

= Model

== State, actions and formulation

We denote by $BB subset {0,1}^(N times M)$ the set of all possible board configurations on an $N times M$ grid, and by $PP := \{ph, pr\}$ the set of possible pieces. A state encodes both the current board and the next piece:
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

For policy $pi$ and initial state $s = (b,p)$, the discounted value is
$
  V^pi_lambda (s) = EE_pi ( sum_(t=1)^T lambda^(t-1) r ( S_t,pi (S_t) ) | S_1 = s )
$

We approximate $V^*_lambda$ using the standard #smallcaps("ValueIteration") to compute an $epsilon$-optimal policy as the following:
- Init $V <- "zero vector"$
- repeat until convergence:
  - for $(b,p) in cal(S)$ do
    - $V_"new" (b,p) <- max_(a in cal(A)_p) {r_p (b,a) + λ 1/2 V (g_p (b,a), ph) + /*λ*/ 1/2 V (g_p (b,a), pr)}$
  - $V <- V_"new"$

Because the bottleneck is the size of the state space $BB times PP$, we choose Value Iteration instead of Policy Iteration: we only store scalar values per state, and we can grow the set of visited states incrementally, which fits better with our on‑the‑fly exploration strategy (see below).

= Finite horizon


We deliberately started with the finite‑horizon case. The idea was:
- The board is small, so we expected the stack to hit the top quickly, making long‑term effects negligible.
- Finite‑horizon dynamic programming is easier to reason about and to debug: there is a clear base case at $t = H$.

This would have allowed us to validate all components (board representation, transition function, reward mapping) without committing to a potentially expensive infinite‑horizon computation.

However, experiments contradicted this expectation: once the policy is even moderately sensible, the agent almost never loses and often reaches the horizon. In other words, for realistic horizons $H$ the process is more limited by $H$ than by actually losing the game. This observation is a key motivation for our later infinite‑horizon formulation.

We implement an efficient variant of the backwards induction approach seen in the lecture. We describe our implementation in the following.

== Recursive implementation of backwards induction

In the finite‑horizon solver we do not try to hand‑craft terminal conditions for “good” or “bad” end boards: the combinatorics of final configurations is too rich, and it would be hard to justify any specific choice.

Instead, we:
- fix a horizon $H$,
- unroll the tree of possibilities recursively down to depth $H$ using `value(b,p,t)`, and
- implicitly perform back‑propagation when the recursion unwinds: each node’s value is the maximum over its children plus the immediate reward.

Conceptually, this is equivalent to enumerating all reachable leaves at depth $H$ and then performing a dynamic programming sweep backward in time, but the recursive formulation is simpler to express in Rust and interfaces naturally with our memoization scheme.

== Parallelization

Each node’s action set is independent, so the maximization $ max_(a in cal(A)_p) {dots}$ can be parallelized. In `src/finite_horizon.rs` we:
- maintain one concurrent map per timestep (`Vec<DashMap<...>>`) to memoize $(b,p,t) mapsto V_t (b,p)$,
- use `rayon::par_iter` to evaluate all actions in parallel when computing both `value` and `find_best_action`.

This design allows us to explore $5 times 5$ boards in a less than a minute and push horizons up to roughly $H approx 50$.

= Infinite horizon


Because the finite‑horizon agent tends to survive until the horizon, the choice of $H$ becomes arbitrary: increasing $H$ keeps improving the solution without revealing a “natural” end of the game.

We therefore switch to a discounted infinite‑horizon formulation with a discount factor $lambda$ close to 1 (e.g. $lambda = 0.99$). This balances:
- long‑term planning (large $lambda$) so that clearing lines far in the future still matters, and
- numerical stability and convergence speed (we cannot take $lambda = 1$).

== Value Iteration implementation

The main difficulty is the size of the state space $BB times PP$. We cannot enumerate all boards in advance; instead we expand only those that are actually reachable from the empty board.

We use a concurrent hash table `TValue` as our value function representation, implemented in `src/infinite_horizon.rs`. The algorithm is:

- Initialize the table with a single entry: the empty board with each piece,
  $
    V_0(emptyset, ph) = 0, quad V_0(emptyset, pr) = 0.
  $
- For each iteration $k$:
  - iterate over all currently known states $(b,p)$,
  - enumerate all feasible actions $a in cal(A)_p$,
  - generate successor boards $b' = g_p(b,a)$,
  - compute candidate values for each action
    $
      q(b,p,a) = r_p (b,a) +
      lambda 1/2 V_k (b', ph) +
      lambda 1/2 V_k (b', pr),
    $
  - update $V_(k+1)(b',dot)$ with respect to $q$ whenever a better value is found, inserting new states into the table on the fly.

This effectively intertwines two processes:
- growing the set of reachable boards, and
- applying the Bellman operator on those boards.

That structure makes early stopping meaningful: we can stop once the $infinity$‑norm difference $|V_(k+1) - V_k|_infinity$ is below a threshold $epsilon$, without ever having enumerated all boards.

We choose the $infinity$-norm to make sure there are no states whose values still develop heavily.

== Parallelization

Because $V_(k+1)$ depends on $V_k$, we cannot parallelize across iterations. However, within each iteration:
- the updates for different states $(b,p)$ are independent given $V_k$,
- action evaluations for a fixed state are also independent.

We exploit this by iterating over the current keys of `VType` with `par_iter` and parallelizing the Bellman updates. On a 20‑core machine, this yields speedups of roughly $5-10$ compared to the serial version.

For $(N,M) = (4,4)$ and a discount $lambda$ very close to 1, we typically perform about 100 iterations in approximately 5 seconds. For $(5,5)$ boards with $lambda = 0.99$ and tolerance $epsilon = 0.1$, the method converges quickly and allows us to precompute $V^*$ and then simulate very long games.

= Implementation details

We now describe some details about our implementation in Rust.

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


The `try_place_*` functions are the most difficult part of the code, so it is useful to understand one concrete case. Suppose that we have a $pr$ piece and we want to place this piece with the $arrow.bl$ orientation (that is, `Orientation::DownLeft` in the code).

```rust
  Orientation::DownLeft => {
      if (h0 + 1 <= M as u16) && (h1 + 2 <= M as u16) {
          let base_height = if h0 > 0 { h1.max(h0 - 1) } else { h1 };
          board.rows[base_height as usize] |= 1 << (i + 1);
          board.rows[(base_height + 1) as usize] |= (1 << i) | (1 << (i + 1));
          board.heights[i] = base_height + 2;
          board.heights[i + 1] = base_height + 2;
          Some(detect_full_lines(board))
      } else {
          None
      }
  }
```

Here `h0` denotes the height of the first column where $pr$ is placed and `h1` the height of the second column. To choose at which level the piece should be anchored we set
`base_height = max(h1, h0 - 1)` (with a small correction when `h0 = 0`). Intuitively, the L‑shape must “rest” simultaneously on both columns: the vertical leg sits on top of column 1 at height `h1`, while the horizontal leg extends one cell below the current height `h0` of column 0. Taking the maximum ensures that the piece does not intersect existing blocks in either column.


== Truncated‑surface board representation

In the infinite‑horizon setting, the main bottleneck is memory: in principle we must store a value for every visited board configuration and piece. Even if we restrict ourselves to boards reachable from the empty state, the number of distinct boards grows quickly with the depth of exploration and the board size.

To mitigate this, we explored a heuristic that deliberately compresses the board representation while preserving most of the relevant structure for decision‑making.


The key observation is that, in most games, only the “surface” of the stack matters for placement decisions: deep holes far below the highest occupied cell of a column are rarely re‑opened.

We therefore propose a truncated board representation:
- for each column, we keep only the cells within a bounded depth $d$ under the local height (e.g. $d = 2$ or $d = 3$),
- any cell deeper than that is treated as filled.

Conceptually, this constructs a “fake board” that is identical to the true board near the surface, but where everything below depth $d$ is solid. This has two effects:
- the number of distinct board shapes is dramatically reduced,
- some rewards are over‑estimated, because the heuristic may consider that a line can be cleared thanks to blocks that are, in reality, empty.

Despite this bias, decision‑making is still dominated by the local geometry near the surface, so the heuristic can still capture a good policy in practice.

Empirically:
- for $d = 3$, the memory usage is still high on $(5,5)$ boards; we remain limited by the size of the value table.
- for $d = 2$, the state space shrinks sufficiently to make $(5,5)$ boards tractable with our hardware, while the resulting policy remains reasonable.

This heuristic is not exact, but it offers a practical trade‑off between memory consumption and policy quality. It also opens the door to more sophisticated abstractions of the board geometry.

= Benchmarks

We summarize our main empirical findings to illustrate the effect of our design choices.


We simulated games with a maximum of 170 pieces for both policies (finite and infinite horizon) on the same sequence of pieces, and obtained:
- finite‑horizon policy: total reward 190,
- infinite‑horizon policy: total reward 188.

This small gap suggests that, on this test, the infinite‑horizon policy is slightly less tuned to this particular sequence of future pieces, but overall both policies behave very similarly.

Important: the random seed is fixed, so the sequence of pieces during simulation is exactly the same for both policies. This is crucial to make the comparison meaningful.


== Finite horizon


```
=== Finite Horizon (H=170) ===
=== Starting Optimal Game ===
Initial board:
┌─────────┐
│ · · · · │
│ · · · · │
│ · · · · │
│ · · · · │
└─────────┘
  0 1 2 3
Heights: [0, 0, 0, 0]

...

=== Game Over ===
Total reward: 190.0
Final board:
┌─────────┐
│ · · · · │
│ · · · · │
│ · · · · │
│ · · █ █ │
└─────────┘
  0 1 2 3
Heights: [0, 0, 1, 1]

real	0m2,004s
```

And for the $5 times 5$ board for $H = 50$:

```
=== Game Over ===
Total reward: 52.0
Final board:
┌───────────┐
│ · · · · · │
│ · · · · · │
│ █ █ · · · │
│ · █ █ █ █ │
│ · █ █ █ █ │
└───────────┘
  0 1 2 3 4
Heights: [3, 3, 2, 2, 2]

real	3m13,485s
```

We see that for the $5 times 5$ board the computation time becomes significant; on our machine we are effectively limited to horizons of about $H approx 170$.

These experiments validated both the modeling and the correctness of the implementation, and motivated moving to the infinite‑horizon discounted setting for truly long games.

== Infinite horizon

```
We converged after 314 iterations with diff max = 0.09935615864053204
V* avec pièce Ph ≈ 104.1746
V* avec pièce Pr ≈ 104.2741
Nombre d'états explorés: 24646

--- Step 170 ---
Current piece: Ph
Best action: position=3, orientation=Up
Expected value: 107.3339
Lines cleared: 2, Reward: 3.0
┌─────────┐
│ · · · · │
│ · · · · │
│ · · · · │
│ █ · · █ │
└─────────┘
  0 1 2 3
Heights: [1, 0, 0, 1]

Total reward: 188.0

real	0m10,034s
```

The relevant figure here is the average time per iteration, $"time" / "iterations" approx 32 "ms/iteration"$, which is very fast.

For the infinite‑horizon discounted solver:
- on $(5,5)$ boards with $lambda = 0.99$ and tolerance $epsilon = 0.1$, Value Iteration converges quickly using the incremental exploration strategy, without ever enumerating all boards,
- after convergence, we can simulate very long games (up to millions of pieces) by greedily following the precomputed $V^*$; action selection is $O(1)$ since it only requires a small number of hash‑table lookups and local board updates,
- for $(4,4)$ boards, the per‑iteration parallelism allows us to run around 100 iterations in roughly 5 seconds on a 20‑core machine.

These results show that our combination of compact board representation, parallelism, and incremental state‑space growth is effective in practice.

== Infinite horizon with heuristics


```
--- Step 2 ---
Current piece: Pr
Best action: position=3, orientation=DownLeft
Expected value: 8.4317
Lines cleared: 0, Reward: 0.0
┌───────────┐
│ · · · · · │
│ · · · · · │
│ █ · · · · │
│ █ · · █ █ │
│ █ · · · █ │
└───────────┘
  0 1 2 3 4
Heights: [3, 0, 0, 2, 2]

```

With final board after 10 pieces:

```
We converged after 26 iterations with diff max = 0.13289311494355704
V* avec pièce Ph ≈ 7.3456
V* avec pièce Pr ≈ 7.4293
Nombre d'états explorés: 464610

=== Game Over ===
Total reward: 153.0
Final board:
┌───────────┐
│ █ █ █ · · │
│ · · █ █ · │
│ · █ █ █ █ │
│ · · █ █ █ │
│ · · █ █ █ │
└───────────┘
```


The number of visited states is strongly reduced (it would normally grow beyond one million very quickly), but the quality of the resulting policy is debatable.
For example, at step 2 the algorithm places the piece $pr$ in a clearly sub‑optimal way because the truncated representation has a poorer long‑term view of the board.


= Future Works


A natural direction for future work is to run more empirical experiments with several random seeds, in order to obtain a more robust evaluation
of the policies and understand how well they generalize to unseen sequences of pieces. Another promising idea is to combine the finite‑horizon and
infinite‑horizon approaches, for example by using the infinite‑horizon value function as a terminal cost in a shorter finite‑horizon dynamic
program, which could better capture long‑term effects while keeping the tree manageable. Finally, we could explore additional heuristics that
further improve computational performance (in time and memory) while preserving, as much as possible, the quality of the resulting policy.

= Conclusion

We  started from a simple finite‑horizon formulation because we expected Baby‑Tetris games to be short and because finite‑horizon dynamic programming is easy to reason about. The experiments showed the opposite: the agent can play almost indefinitely, so the horizon becomes an artificial limitation rather than an inherent property of the game.

This realization led us to an infinite‑horizon discounted formulation solved by Value Iteration, where the dominant design concern is the size of the state space. We addressed this by:
- using a compact, hash‑friendly board representation,
- growing the reachable state set on the fly,
- parallelizing both finite and infinite‑horizon computations,
- and exploring a truncated‑surface heuristic to further reduce memory.

Overall, these design choices produce an implementation that is both conceptually close to the MDP theory taught in class and practically capable of handling non‑trivial board sizes and long games on multi‑core hardware.

#pagebreak()

= Appendix

To be able to reproduce our results and further access the implementation details, we add this tutorial-like appendix.

*Install Rust :*

Execute this command to install Rust (very easy - don't be afraid):
```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

*Clone the code :*

```sh
git clone -b main https://github.com/louis2038/tetrix_code
```

*Then :*

```
cd tetrix_code
```

*Run :*
```
cargo run
```

If you want play with the code, you can change the parameters :
```rust
fn main() {
    // Parameters
    const N: usize = 4; // is the width
    const M: usize = 4; // is the height
    let horizon = 50;
    let lambda: f64 = 0.99;
    let epsilon: f64 = 1e-1;
    let max_iters: usize = 1000;
    let nbs_simulate_step_infinite = 170;
    let finite = false;
    let infinite = true;
    let seed: u64 = 31;
    ...
```

If you want understand the Rust code, you can read the comments, we try to explain everything!

The heuristic implementation is on another branch :
```sh
git clone -b heuristic https://github.com/louis2038/tetrix_code
```

#pagebreak()

= Adversarial piece selection

In the previous sections, the next piece was sampled from a fixed distribution and specially from uniform distribution. We now consider an adversarial generator whose objective is to *minimize* the player’s score. This changes the model from an MDP to a *zero-sum discounted stochastic game*. /* (Shapley game).*/

== Turn-based formulation

A convenient way to make the game structure explicit is to split states into two layers:

- *Adversary states*: the adversary observes the current board $b in BB$ and selects the next piece
  $
    p in PP
  $
- *Player states*: after the adversary has chosen ($p$), the player observes ($(b,p)$) and selects an action
  $
    a in cal(A)_p
  $
  which deterministically produces the next board ($b' = g_p (b,a)$) (or ends the game if the placement is infeasible), and yields an immediate reward ($r_p (b,a)$) according to the cleared lines.

This alternating view matches the intuition: the adversary controls which piece arrives, then the player places it.

== /*Shapley*/ Redefined (minimax) Bellman operator

Let $V_A (b)$ be the value at adversary states, and $V_P (b,p)$ at player states. For a discount factor $lambda in (0,1)$, the /*Shapley*/ modified Bellman equations are:

$
  V_A (b) = min_(p in cal(P)) V_P (b,p)
$

$
V_P (b,p) = max_(a in cal(A)_p) r_p (b,a) + lambda V_A (g_p(b,a)) )
$
The key difference with the MDP Bellman operator is the *min* replacing the expectation over pieces. This makes the solution *robust*: it optimizes the guaranteed performance against the worst‑case generator.

A single "merged" update rule can also be written in the player‑state space:
$
  V_"new" (b,p) arrow.l max_(a in cal(A)_p) (r_p (b,a) + lambda min_p {V(g_p (b,a), ph), V(g_p (b,a), pr)})
$
which corresponds to an adversary choosing the _next_ piece after the current placement. Both views are equivalent up to an index shift; we prefer the two‑layer form because it makes the alternation explicit and avoids off‑by‑one ambiguities.

To see that this formulation describes a zero-sum game, we can consider an equivalent formulation for the adverserial gain:

$
  V_A (b) := min_(p in cal(P)) V_P (b,p) = - max_(p in cal(P)) -V_P (b,p)
$

Hence, we can understand the adversary's gain to exactly mirror the player's gain, which results in a zero-sum game.

== Computing optimal strategies and implementation

We compute optimal stationary strategies $(sigma^*, pi^*)$ by value iteration with alternating $min$ and $max$ operators until convergence. Implementation differs from the MDP solver in two aspects: the *piece transition* uses a minimum instead of an average, and *policy extraction* stores both player actions and adversary piece choices. All other components (state encoding, feasibility checks, line clearing, memoization) remain unchanged.

To quantify the benefit of robust planning, we compared two policies against an optimal adversary on a $4 times 4$ board with $lambda = 0.99$. The *classic policy (uniform MDP)* uses the backup
$
  V_"new" (b,p) = max_(a in cal(A)_p) (r_p (b,a) + lambda (0.5 V(g_p (b,a), ph) + 0.5 V(g_p (b,a), pr))),
$
while the *robust policy (minimax)* uses
$
  V_"new" (b,p) = max_(a in cal(A)_p) (r_p (b,a) + lambda min{V(g_p (b,a), ph), V(g_p (b,a), pr)}).
$

We evaluated each policy by computing its exact worst‑case value
$
  W(b) = min_(p in cal(P)) (r(b,p,pi(b,p)) + lambda W(b')),
$
which gives the guaranteed discounted return when the adversary responds optimally. Results: the classic policy achieves, starting from the empty board, $W(emptyset) approx 73.31$, while the robust policy achieves $W(emptyset) approx 94.01$. This confirms that policies optimized for the average case are vulnerable to adversarial exploitation, whereas minimax planning provides strong worst‑case guarantees. Conversely, the robust policy underperforms against a uniform generator, as it sacrifices expected performance for robustness.

The implementation of this new policy is describe in an other branch :
```sh
git clone -b Q2_3 https://github.com/louis2038/tetrix_code
```

= Unknown piece distributions

We now assume the piece generator is *unknown*: it may follow the minimax strategy computed above, or be random, or follow any non‑stationary behavior. The player does not observe the generator's internal rule, only the realized sequence of pieces.

This setting creates a classical trade‑off:

- *Robust play* (minimax) provides a _worst‑case guarantee_ but can be *conservative* when the generator is predictable.
- *Exploitative play* can achieve higher scores against predictable generators but may perform poorly if the generator becomes adversarial.

A first principled answer is to always play $pi^*$ from the stochastic game solution. This guarantees performance against any adversary, including highly adaptive ones. However, it may systematically avoid "risky" configurations that are actually profitable when the generator tends to give favorable pieces.

This explains why robust policies can "play well in the worst case" but "miss opportunities" against weaker or biased generators.


== Correlation‑aware policy for unknown generators

We propose a *correlation‑aware policy* for the "unknown generator" setting, where the next piece distribution is not assumed to be uniform and may depend on the current board geometry. The core idea is to *learn online* a conditional model of the next piece given a compact description of the board surface, and to periodically *re‑solve* the induced MDP using this learned model.

=== Surface features and online estimator

Let $b$ be a board configuration and let $phi(b)$ denote a discrete "surface signature", e.g., the column‑height vector (or a reduced variant such as height differences). For each signature $x = phi(b)$, we maintain two counters $n_x^(ph)$ and $n_x^(pr)$, recording how often the next piece was $ph$ or $pr$ when the surface signature was $x$. To avoid over‑confidence on rarely observed signatures, we use a simple smoothed estimator (Beta–Bernoulli posterior mean):
$
  hat(P)(ph | x) = (n_x^(ph) + alpha) / (n_x^(ph) + n_x^(pr) + alpha + beta), quad
  hat(P)(pr | x) = 1 - hat(P)(ph | x),
$
with $alpha = beta = 1$ (uniform prior) as a conservative default. Online updates are straightforward: at time $t$, we compute $x_t = phi(b_t)$, and once the next piece $p_(t+1)$ is revealed, we increment the corresponding counter for $x_t$. This yields a lightweight, incremental estimate of correlations between surface patterns and the generator's next choice.

=== Periodic replanning with a learned transition model

Using $hat(P)(dot | phi(dot))$, we define an induced transition model where the next piece distribution depends on the successor surface. Concretely, after playing action $a$ in state $(b,p)$, we obtain $b' = g_p (b,a)$, and the next piece is drawn according to $hat(P)(dot | phi(b'))$. This gives a well‑defined discounted MDP (for a fixed estimator snapshot), and we can solve it with the same Value Iteration machinery as in the i.i.d. case, except that the uniform average over pieces is replaced by the learned conditional probabilities in the Bellman update.

To keep computation bounded while remaining adaptive, we adopt a *blockwise online loop*: we start with the *robust minimax policy*, then every $K$ moves (e.g., $K = 10$) we *freeze the current estimator* and recompute the full policy by running Value Iteration under the corresponding induced transition model.
This means compute this equation:
$
  V_"new" (b,p) = max_(a in cal(A)_p) (r_p (b,a) + lambda ( hat(P)(ph | phi(b)) V(g_p (b,a), ph) + hat(P)(pr | phi(b)) V(g_p (b,a), pr)))
$
The agent then follows this updated policy for the next block, while continuing to collect statistics in the background for the next replanning step.

=== Practical note: a lightweight approximation

In settings where full replanning is too expensive, one can also derive a cheaper approximation by keeping a fixed value function (e.g., from the uniform model) and performing a one‑step action selection that reweights successor values using $hat(P)(dot | phi(b'))$. This is best viewed as a heuristic "policy improvement" step rather than solving the true fixed‑point equation, and we therefore use it only as an implementation fallback.

=== The role of pseudo‑counts $alpha$ and $beta$

In the estimator
$
  hat(P)(ph | x) = (n_x^("Ph") + alpha) / (n_x^("Ph") + n_x^("Pr") + alpha + beta),
$
$alpha$ and $beta$ are *pseudo‑counts* (a prior) whose goal is to *avoid extreme probabilities when a surface signature $x$ has been observed only a few times*.

*Why we need them (simple example):*

Assume we have a surface signature $x$ that we have seen *only once* so far, and the next piece happened to be $ph$.

- Counts: $n_x^("Ph") = 1$, $n_x^("Pr") = 0$

*Without* $alpha, beta$:
$
  hat(P)(ph | x) = 1/1 = 1, quad hat(P)(pr | x) = 0.
$
This would mean: _"Whenever I see this surface, I am certain the next piece is_ $ph$_."_
That is clearly too confident from a single sample.

*With* $alpha = beta = 1$:
$
  hat(P)(ph | x) = (1 + 1) / (1 + 0 + 1 + 1) = 2/3, quad
  hat(P)(pr | x) = (0 + 1) / (1 + 0 + 1 + 1) = 1/3.
$
Now the estimate says: _"_ $ph$ _seems more likely than_ $pr$ _for this surface, but I'm not sure yet."_

*How confidence grows with data:*

Suppose later we see the same surface $x$ 10 times total and the next piece is always $ph$:

- $n_x^("Ph") = 10$, $n_x^("Pr") = 0$

With $alpha = beta = 1$:
$
  hat(P)(ph | x) = (10 + 1) / (10 + 0 + 2) = 11/12 approx 0.92.
$
So the probability becomes close to 1 *only after repeated evidence*, which is what we want.

== Hybrid idea: detecting predictability to switch between policies

To combine safety and exploitation, we propose maintaining three candidate policies:

- $pi_"robust"$: the minimax policy from the stochastic game (assumes worst‑case adversary),
- $pi_"corr"$: the MDP policy that exploits correlations between pieces,
- $pi_"bias"$: the MDP policy that exploits global piece frequency bias (detects if the adversary prefers one piece in general, e.g., $ph$ appears 70% of the time).

The key idea is to switch between these policies based on *what kind of predictability* is detected in the generator's behavior.

=== Predictability detectors

We build lightweight statistical detectors:

*Global frequency detector:* Track empirical piece frequencies
$
  hat(q)_t := (\# {ph "observed up to" t}) / t
$
If $|hat(q)_t - 1/2|$ exceeds a threshold $epsilon$ (e.g., 0.15) for long enough, the generator exhibits a simple bias → use $pi_"bias"$.

*Correlation detector:* Track conditional frequencies $PP(p_(t+1) = pr | p_t = ph)$. If these deviate significantly from the marginals, patterns exist → use $pi_"corr"$.

*Default:* If no stable bias or pattern is detected, fall back to $pi_"robust"$ (safe play).

The switch rule can be implemented in several ways:
- Execute all three MDPs on the last $k$ observed transitions and select the one with highest retrospective score,
- Use simple statistical thresholds on the detectors,
- Train separate policies for different bias levels (e.g., 50‑50, 66‑33, 75‑25, 85‑15) and select the closest match.

This yields an intuitive guarantee structure:
- when uncertain, play safe (minimax),
- when confident the generator is predictable (bias or correlation), exploit accordingly.

=== Why not multiplicative weights?

A natural alternative would be a *multiplicative‑weights / Hedge* mechanism over experts: maintain weights $w_i (t)$, select expert $i$ proportionally to $w_i (t)$, and update weights based on observed rewards. For instance, when the player successfully completes a line, this indicates the expert made an incorrect prediction because the adversary lose, so we decrease the corresponding weights proportionally. This approach has the advantage of requiring *no assumptions* about the generator and guarantees low regret with respect to the best fixed expert in hindsight.

However, in Tetris this is problematic: rewards (line clears) are extremely sparse. The agent completes a line very rarely, making it difficult to distinguish which expert is performing well. A weighted expert approach would thus converge too slowly or remain uninformative. Our detector‑based switching exploits domain knowledge (piece frequencies, correlations) to make faster, more meaningful decisions.

== How to evaluate efficiency

Since there is no single probabilistic model to evaluate against, we propose complementary evaluation protocols:

- *Scenario benchmarking*: test against several generators (uniform random, minimax adversary, biased generator, non‑stationary alternation, etc.) and report discounted return distributions.
- *Offline oracle gap (fixed horizon)*: for a given realized piece sequence of length $H$, compute the best achievable score with full knowledge of the sequence (dynamic programming offline), and measure the gap of each online strategy.
- *Expert regret*: compare the cumulative score to the best expert from the portfolio on the same run.
