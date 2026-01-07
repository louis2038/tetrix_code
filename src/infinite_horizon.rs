use dashmap::DashMap;
use rand::Rng;
use rayon::prelude::*;

use crate::board_logic::{
    Board, Orientation, Piece, Value, is_losing_state, reward_from_lines, try_place_ph,
    try_place_pr,
};
use crate::policy::{PieceSelection, discounted_continuation};

// This type is our V (b, p), but because we have a lot of states b, we use a HashMap, and because we want to parallelize the algo, we use a concurrent HashMap called DashMap.
pub type VType<const N: usize, const M: usize> = DashMap<(Board<N, M>, Piece), Value>;
pub type WorstCaseBoardValue<const N: usize, const M: usize> = DashMap<Board<N, M>, Value>;

/// S'assure que les deux états successeurs (b2, Ph) et (b2, Pr) existent dans la table.
/// Si absents, ils sont initialisés à 0 (cohérent avec V0 = 0).
fn ensure_successor_states<const N: usize, const M: usize>(v: &VType<N, M>, b2: Board<N, M>) {
    v.entry((b2, Piece::Ph)).or_insert(0.0);
    v.entry((b2, Piece::Pr)).or_insert(0.0);
}

// Calculate the maximum expected value for a given state (board, piece).
// This means : max_(a in cal(A)_p) {r_p (b,a) + λ 1/2 V (g_p (b,a), ph) + λ 1/2 V (g_p (b,a), pr)}
fn calculate_max_equation<const N: usize, const M: usize>(
    board: Board<N, M>,
    piece: Piece,
    selection: PieceSelection,
    lambda: f64,
    value: &VType<N, M>,
) -> Value {
    // First we need to check if the state is losing.
    if is_losing_state(&board, piece) {
        return 0.0;
    }

    let mut best = f64::NEG_INFINITY;

    match piece {
        Piece::Ph => {
            // We enumerate all possible actions for piece Ph with vertical orientation
            // We don't need parralelize here because the number of actions is small.
            // You will see that in the finite horizon version we parralelize this part because we have a recursive call that can be expensive.
            for i in 0..N {
                let mut b2 = board;
                if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Up) {
                    ensure_successor_states(value, b2);
                    let r = reward_from_lines(lines);
                    let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                    let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                    let q = r + discounted_continuation(selection, lambda, v_ph, v_pr);
                    if q > best {
                        best = q;
                    }
                }
            }

            // Ph horizontal
            if N >= 3 {
                for i in 0..=(N - 3) {
                    let mut b2 = board;
                    if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Right) {
                        ensure_successor_states(value, b2);
                        let r = reward_from_lines(lines);
                        let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                        let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                        let q = r + discounted_continuation(selection, lambda, v_ph, v_pr);
                        if q > best {
                            best = q;
                        }
                    }
                }
            }
        }
        Piece::Pr => {
            // This is the same logic
            if N >= 2 {
                for i in 0..=(N - 2) {
                    for o in [
                        Orientation::UpRight,
                        Orientation::UpLeft,
                        Orientation::DownRight,
                        Orientation::DownLeft,
                    ] {
                        let mut b2 = board;
                        if let Some(lines) = try_place_pr::<N, M>(&mut b2, i, o) {
                            ensure_successor_states(value, b2);
                            let r = reward_from_lines(lines);
                            let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                            let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                            let q = r + discounted_continuation(selection, lambda, v_ph, v_pr);
                            if q > best {
                                best = q;
                            }
                        }
                    }
                }
            }
        }
    }

    if best == f64::NEG_INFINITY {
        // No valid actions
        0.0
    } else {
        best
    }
}

// This is the value iteration loop, we update the value table until convergence.
// We not calculate all the boards, we start by the initial board, we calculate the bellman equation for this board, then we update our value.
//The key value of this value hashmap is (board, piece), so we can enumerate all possible boards state by enumerating all keys of the hashmap.
// To be clear we enumerate the possible reachable board states on the go ! And not before. Of course we need to ensure that we enumerate all board before finishing the iteration, for that we compare the size of the hashmap before and after the iteration, if the size change we need to do another iteration.
pub fn value_iteration_infinite<const N: usize, const M: usize>(
    selection: PieceSelection,
    lambda: f64,
    epsilon: f64,
    max_iters: usize,
    value: &VType<N, M>,
) {
    // We avoid infinite loop
    for iter in 0..max_iters {
        let size_value_before = value.len();

        // We enumerate all possible states (board, piece) in the current value hashmap
        let states: Vec<(Board<N, M>, Piece)> = value.iter().map(|board| *board.key()).collect();

        // Parallelize the calculation of new values
        let results: Vec<((Board<N, M>, Piece), Value)> = states
            .par_iter()
            .map(|(b, p)| {
                let new = calculate_max_equation(*b, *p, selection, lambda, value);
                ((*b, *p), new)
            })
            .collect();

        // Update values and calculate diff_max
        let mut diff_max = 0.0;
        for ((b, p), new) in results {
            let old = value.get(&(b, p)).map(|r| *r).unwrap_or(0.0);
            let diff = (new - old).abs();
            if diff > diff_max {
                diff_max = diff;
            }
            value.insert((b, p), new);
        }

        let size_value = value.len();

        println!("VI iter {iter}, diff max = {diff_max:.6}, number of board = {size_value}");

        if diff_max < epsilon && (size_value_before == size_value) {
            println!(
                "We converged after {} iterations with diff max = {}",
                iter + 1,
                diff_max
            );
            break;
        }
    }
}

// This function finds the best action using the infinite horizon policy V*
fn find_best_action_infinite<const N: usize, const M: usize>(
    board: Board<N, M>,
    piece: Piece,
    selection: PieceSelection,
    lambda: f64,
    value: &VType<N, M>,
) -> Option<(usize, Orientation, Value)> {
    if is_losing_state(&board, piece) {
        return None;
    }

    let mut best_action: Option<(usize, Orientation, Value)> = None;

    match piece {
        Piece::Ph => {
            // Try vertical orientation
            for i in 0..N {
                let mut b2 = board;
                if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Up) {
                    let r = reward_from_lines(lines);
                    let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                    let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                    let q = r + discounted_continuation(selection, lambda, v_ph, v_pr);

                    if best_action.is_none() || q > best_action.unwrap().2 {
                        best_action = Some((i, Orientation::Up, q));
                    }
                }
            }

            // Try horizontal orientation
            if N >= 3 {
                for i in 0..=(N - 3) {
                    let mut b2 = board;
                    if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Right) {
                        let r = reward_from_lines(lines);
                        let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                        let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                        let q = r + discounted_continuation(selection, lambda, v_ph, v_pr);

                        if best_action.is_none() || q > best_action.unwrap().2 {
                            best_action = Some((i, Orientation::Right, q));
                        }
                    }
                }
            }
        }
        Piece::Pr => {
            if N >= 2 {
                for i in 0..=(N - 2) {
                    for o in [
                        Orientation::UpRight,
                        Orientation::UpLeft,
                        Orientation::DownRight,
                        Orientation::DownLeft,
                    ] {
                        let mut b2 = board;
                        if let Some(lines) = try_place_pr::<N, M>(&mut b2, i, o) {
                            let r = reward_from_lines(lines);
                            let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                            let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                            let q = r + discounted_continuation(selection, lambda, v_ph, v_pr);

                            if best_action.is_none() || q > best_action.unwrap().2 {
                                best_action = Some((i, o, q));
                            }
                        }
                    }
                }
            }
        }
    }

    best_action
}

fn choose_adversarial_piece<const N: usize, const M: usize>(
    board: Board<N, M>,
    value: &VType<N, M>,
) -> Piece {
    let v_ph = value.get(&(board, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
    let v_pr = value.get(&(board, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
    if v_ph <= v_pr { Piece::Ph } else { Piece::Pr }
}

fn policy_step<const N: usize, const M: usize>(
    board: Board<N, M>,
    piece: Piece,
    policy_selection: PieceSelection,
    lambda: f64,
    policy_value: &VType<N, M>,
) -> Option<(Board<N, M>, Value)> {
    let (pos, orientation, _) =
        find_best_action_infinite(board, piece, policy_selection, lambda, policy_value)?;

    let mut b2 = board;
    let lines_cleared = match piece {
        Piece::Ph => try_place_ph(&mut b2, pos, orientation),
        Piece::Pr => try_place_pr(&mut b2, pos, orientation),
    }?;

    let reward = reward_from_lines(lines_cleared);
    Some((b2, reward))
}

fn worst_case_backup_for_board<const N: usize, const M: usize>(
    board: Board<N, M>,
    policy_selection: PieceSelection,
    lambda: f64,
    policy_value: &VType<N, M>,
    worst_case_value: &WorstCaseBoardValue<N, M>,
) -> Value {
    let q_for_piece = |piece: Piece| -> Value {
        let Some((b2, reward)) = policy_step(board, piece, policy_selection, lambda, policy_value)
        else {
            return 0.0;
        };

        worst_case_value.entry(b2).or_insert(0.0);
        let cont = worst_case_value.get(&b2).map(|r| *r).unwrap_or(0.0);
        reward + lambda * cont
    };

    q_for_piece(Piece::Ph).min(q_for_piece(Piece::Pr))
}

// Worst-case discounted value starting from an *adversary state* (board only) when the player
// follows the greedy policy induced by `policy_value` with its associated `policy_selection`.
//
// This computes the adversary's best response (optimal piece choice at each step) against that
// fixed policy:
//   W(b) = min_p [ r(b,p,π(b,p)) + λ W(b') ].
pub fn evaluate_policy_worst_case_discounted<const N: usize, const M: usize>(
    initial_board: Board<N, M>,
    policy_selection: PieceSelection,
    lambda: f64,
    epsilon: f64,
    max_iters: usize,
    policy_value: &VType<N, M>,
) -> Value {
    let worst_case_value: WorstCaseBoardValue<N, M> = DashMap::new();
    worst_case_value.insert(initial_board, 0.0);

    for iter in 0..max_iters {
        let size_before = worst_case_value.len();
        let boards: Vec<Board<N, M>> = worst_case_value.iter().map(|e| *e.key()).collect();

        let results: Vec<(Board<N, M>, Value)> = boards
            .par_iter()
            .map(|b| {
                let new = worst_case_backup_for_board(
                    *b,
                    policy_selection,
                    lambda,
                    policy_value,
                    &worst_case_value,
                );
                (*b, new)
            })
            .collect();

        let mut diff_max = 0.0;
        for (b, new) in results {
            let old = worst_case_value.get(&b).map(|r| *r).unwrap_or(0.0);
            let diff = (new - old).abs();
            if diff > diff_max {
                diff_max = diff;
            }
            worst_case_value.insert(b, new);
        }

        let size_after = worst_case_value.len();
        println!("WC eval iter {iter}, diff max = {diff_max:.6}, number of boards = {size_after}");

        if diff_max < epsilon && size_before == size_after {
            break;
        }
    }

    worst_case_value
        .get(&initial_board)
        .map(|r| *r)
        .unwrap_or(0.0)
}

// This function simulates a game using the optimal policy V* computed by value iteration
pub fn play_optimal_game_infinite<const N: usize, const M: usize>(
    mut board: Board<N, M>,
    initial_piece: Piece,
    selection: PieceSelection,
    lambda: f64,
    num_steps: u32,
    value: &VType<N, M>,
    adversarial_generator: bool,
    rng: &mut rand::rngs::StdRng,
) {
    let mut current_piece = initial_piece;
    let mut total_reward = 0.0;

    let mut last_pos = None;
    let mut last_orientation = None;
    let mut last_expected_value = None;

    println!("=== Starting Optimal Game (Infinite Horizon) ===");
    println!("Initial board:");
    board.display();
    println!();

    for step in 0..num_steps {
        let should_display = step < 5 || step >= num_steps - 2;

        if should_display {
            println!("--- Step {} ---", step + 1);
            println!("Current piece: {:?}", current_piece);
        } else if step == 5 {
            println!("\n... Playing steps 6 to ...\n");
        }

        if let Some((pos, orientation, expected_value)) =
            find_best_action_infinite(board, current_piece, selection, lambda, value)
        {
            last_pos = Some(pos);
            last_orientation = Some(orientation);
            last_expected_value = Some(expected_value);

            if should_display {
                println!(
                    "Best action: position={}, orientation={:?}",
                    pos, orientation
                );
                println!("Expected value: {:.4}", expected_value);
            }

            let lines_cleared = match current_piece {
                Piece::Ph => try_place_ph(&mut board, pos, orientation),
                Piece::Pr => try_place_pr(&mut board, pos, orientation),
            };

            if let Some(lines) = lines_cleared {
                let reward = reward_from_lines(lines);
                total_reward += reward;
                if should_display {
                    println!("Lines cleared: {}, Reward: {:.1}", lines, reward);
                }
            }

            if should_display {
                board.display();
                println!();
            }

            current_piece = if adversarial_generator {
                choose_adversarial_piece(board, value)
            } else if rng.random_bool(0.5) {
                Piece::Ph
            } else {
                Piece::Pr
            };
        } else {
            println!("No valid action available. Game over!");
            if let (Some(pos), Some(orientation), Some(expected_value)) =
                (last_pos, last_orientation, last_expected_value)
            {
                println!(
                    "Last attempted action: position={}, orientation={:?}",
                    pos, orientation
                );
                println!("Expected value of last action: {:.4}", expected_value);
                println!("Current piece: {:?}", current_piece)
            }
            board.display();

            break;
        }
    }

    println!("=== Game Over ===");
    println!("Total reward: {:.1}", total_reward);
    println!("Final board:");
}
