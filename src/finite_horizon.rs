use rand::Rng;
use rayon::prelude::*;
use dashmap::DashMap;
use std::sync::Arc;

use crate::board_logic::*;
use crate::policy::{PieceSelection, combine_successor_values};

// ===========> The following is the finite horizon version


// This structure is used for have memoization in finite horizon, we have one DashMap per time step, because when we finish a time step we want to delete all states of this time step to free memory.
// DashMap is a concurrent HashMap, so we can use par_iter() to parallelize the exploration of the game tree.
type MemoTable<const N: usize, const M: usize> = Vec<DashMap<(Board<N, M>, Piece), Value>>;

// The main function of the algo, it is the V_t (b,p) function in the notes.
// We do a recurcive call to explore the game tree and we use memoization to avoid recomputing the same state multiple times.
// Arc is an atomic reference counter, it like a garbage collector but for concurrent programming. It delete the data when there is no more reference to it.
// We use a vector of DashMap because we want one map for each time step, this allows us to clear all states of a time step in O(1) when we move to the next time step, this free memory of our HashMap and accelerate the lookup because the map is O(1) in theory, but with big HashMap the constant factor can be big.
fn value<const N: usize, const M: usize>(board: Board<N, M>, piece: Piece, t: u32, horizon: u32, memo: &Arc<MemoTable<N, M>>) -> Value {
    
    // This is recursive function, so we need a base case :
    if t == horizon {
        return 0.0;
    }

    // Check memo
    if let Some(v) = memo[t as usize].get(&(board, piece)) {
        return *v;
    }

    // Check if the state is losing - avoid exploring losing states
    if is_losing_state(&board, piece) {
        memo[t as usize].insert((board, piece), 0.0);
        return 0.0;
    }

    // Calculate the best expected action.
    let best = match piece {
        Piece::Ph => {

            // Pre-compute valid actions to avoid redundant work
            // We collect all valid actions in a vector
            // valid_actions[j] = (position, orientation, resulting_board, lines_cleared)
            let mut valid_actions: Vec<(usize, Orientation, Board<N, M>, usize)> = Vec::new();
            
            // Try all possible positions and orientations for piece Ph
            // For orientation Up (vertical): piece occupies 1 column, so i can go from 0 to N-1
            for i in 0..N {
                let mut b2 = board;
                if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Up) {
                    valid_actions.push((i, Orientation::Up, b2, lines));
                }
            }
            
            // For orientation Right (horizontal): piece occupies 3 columns, so i can go from 0 to N-3
            if N >= 3 {
                for i in 0..=(N-3) {
                    let mut b2 = board;
                    if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Right) {
                        valid_actions.push((i, Orientation::Right, b2, lines));
                    }
                }
            }

            if valid_actions.is_empty() {
                f64::NEG_INFINITY // No valid actions, i return negative infinity
            } else {
                valid_actions
                    .par_iter() // Iteration in parallel
                    .map(|(_, _, b2, lines_cleared)| {
                        let r = reward_from_lines(*lines_cleared);
                        let v_ph = value(*b2, Piece::Ph, t + 1, horizon, memo);
                        let v_pr = value(*b2, Piece::Pr, t + 1, horizon, memo);
                        let v_next = combine_successor_values(PieceSelection::RobustMin, v_ph, v_pr);
                        r + v_next // return the value of this action
                    })
                    .max_by(|a, b| a.partial_cmp(b).unwrap()) // After enumerating all actions and caculate their value with parral iterator, we take the max value
                    .unwrap_or(f64::NEG_INFINITY) // This unwrap_or is just to avoid compiler error, because max_by return an Option<Value>, but we are sure that valid_actions is not empty here.

                // This code is equivalent to : 
                /*
                let mut best = f64::NEG_INFINITY;
                for (_, _, b2, lines_cleared) in valid_actions {
                    let r = reward_from_lines(lines_cleared);
                    let v_next = 0.5 * value(b2, Piece::Ph, t + 1, horizon, memo)
                        + 0.5 * value(b2, Piece::Pr, t + 1, horizon, memo);
                    let q = r + v_next;
                    if q > best {
                        best = q;
                    }
                }
                */
            }
        }
        Piece::Pr => {
            // Pre-compute valid actions for piece Pr
            let mut valid_actions: Vec<(usize, Orientation, Board<N, M>, usize)> = Vec::new();
            
            // Try all possible positions and orientations for piece Pr
            // Piece Pr occupies 2 columns, so i can go from 0 to N-2
            if N >= 2 {
                for i in 0..=(N-2) {
                    for o in [Orientation::UpRight, Orientation::UpLeft, Orientation::DownRight, Orientation::DownLeft] {
                        let mut b2 = board;
                        if let Some(lines) = try_place_pr::<N, M>(&mut b2, i, o) {
                            valid_actions.push((i, o, b2, lines));
                        }
                    }
                }
            }

            if valid_actions.is_empty() {
                f64::NEG_INFINITY
            } else {
                // same as before
                valid_actions
                    .par_iter()
                    .map(|(_, _, b2, lines_cleared)| {
                        let r = reward_from_lines(*lines_cleared);
                        let v_next = 0.5 * value(*b2, Piece::Ph, t + 1, horizon, memo)
                            + 0.5 * value(*b2, Piece::Pr, t + 1, horizon, memo);
                        r + v_next
                    })
                    .max_by(|a, b| a.partial_cmp(b).unwrap())
                    .unwrap_or(f64::NEG_INFINITY)
            }
        }
    };

    let final_value = if best == f64::NEG_INFINITY { 0.0 } else { best };

    memo[t as usize].insert((board, piece), final_value);
    final_value
}

// This function is different from value because it return the best action (position, orientation) along with the expected value.
// This function call value() that is a recursive function to explore the game tree.
fn find_best_action<const N: usize, const M: usize>(
    board: Board<N, M>,
    piece: Piece,
    t: u32,
    horizon: u32,
    memo: &Arc<MemoTable<N, M>>,
) -> Option<(usize, Orientation, Value)> {
    if t >= horizon || is_losing_state(&board, piece) {
        return None;
    }

    match piece {
        Piece::Ph => {
            // Collect all valid actions for piece Ph
            let mut valid_actions: Vec<(usize, Orientation, Board<N, M>, usize)> = Vec::new();
            
            // For orientation Up (vertical): piece occupies 1 column, so i can go from 0 to N-1
            for i in 0..N {
                let mut b2 = board;
                if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Up) {
                    valid_actions.push((i, Orientation::Up, b2, lines));
                }
            }
            
            // For orientation Right (horizontal): piece occupies 3 columns, so i can go from 0 to N-3
            if N >= 3 {
                for i in 0..=(N-3) {
                    let mut b2 = board;
                    if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Right) {
                        valid_actions.push((i, Orientation::Right, b2, lines));
                    }
                }
            }

            // This is here that nous call value(), this is the same that value but we keep track of the action that give the best value.
            valid_actions
                .par_iter()
                .map(|(i, o, b2, lines_cleared)| {
                    let r = reward_from_lines(*lines_cleared);
                    let v_ph = value(*b2, Piece::Ph, t + 1, horizon, memo);
                    let v_pr = value(*b2, Piece::Pr, t + 1, horizon, memo);
                    let v_next = combine_successor_values(PieceSelection::RobustMin, v_ph, v_pr);
                    (*i, *o, r + v_next)
                })
                .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
        }
        Piece::Pr => {
            // Collect all valid actions for piece Pr
            let mut valid_actions: Vec<(usize, Orientation, Board<N, M>, usize)> = Vec::new();
            
            // Piece Pr occupies 2 columns, so i can go from 0 to N-2
            if N >= 2 {
                for i in 0..=(N-2) {
                    for o in [Orientation::UpRight, Orientation::UpLeft, Orientation::DownRight, Orientation::DownLeft] {
                        let mut b2 = board;
                        if let Some(lines) = try_place_pr::<N, M>(&mut b2, i, o) {
                            valid_actions.push((i, o, b2, lines));
                        }
                    }
                }
            }

            valid_actions
                .par_iter()
                .map(|(i, o, b2, lines_cleared)| {
                    let r = reward_from_lines(*lines_cleared);
                    let v_ph = value(*b2, Piece::Ph, t + 1, horizon, memo);
                    let v_pr = value(*b2, Piece::Pr, t + 1, horizon, memo);
                    let v_next = combine_successor_values(PieceSelection::RobustMin, v_ph, v_pr);
                    (*i, *o, r + v_next)
                })
                .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
        }
    }
}

// This function simulate a game using the optimal policy computed using find_best_action().
pub fn play_optimal_game_finite<const N: usize, const M: usize>(
    mut board: Board<N, M>,
    initial_piece: Piece,
    horizon: u32,
    rng: &mut rand::rngs::StdRng,
) {
    // Initialiser un Vec de DashMap, un pour chaque timestep
    let memo_vec: Vec<DashMap<(Board<N, M>, Piece), Value>> = (0..horizon)
        .map(|_| DashMap::new())
        .collect();
    let memo = Arc::new(memo_vec);
    
    let mut current_piece = initial_piece;
    let mut total_reward = 0.0;

    println!("=== Starting Optimal Game ===");
    println!("Initial board:");
    board.display();
    println!();

    for step in 0..horizon {
        // Afficher seulement les 5 premiers coups et les 2 derniers
        let should_display = step < 5 || step >= horizon - 2;
        
        if should_display {
            println!("--- Step {} ---", step + 1);
            println!("Current piece: {:?}", current_piece);
            
            // Calculer le nombre total d'entrées dans la memo
            let total_entries: usize = memo.iter().map(|m| m.len()).sum();
            println!("Memo size before step: {}", total_entries);
        } else if step == 5 {
            println!("\n... Playing steps 6 to {} ...\n", horizon - 2);
        }

        if let Some((pos, orientation, expected_value)) =
            find_best_action(board, current_piece, step, horizon, &memo)
        {
            if should_display {
                println!("Best action: position={}, orientation={:?}", pos, orientation);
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
            }
            
            // Nettoyer la mémoire : supprimer tous les états avec t <= step
            // On clear simplement le DashMap correspondant, ce qui est O(1) amortized
            if step > 0 {
                memo[step as usize - 1].clear();
                if should_display {
                    let total_entries_after: usize = memo.iter().map(|m| m.len()).sum();
                    println!("Memo size after cleanup: {}", total_entries_after);
                }
            }
            if should_display {
                println!();
            }

            // Pour la simulation : on sélectionne aléatoirement la pièce suivante
            current_piece = if rng.random_bool(0.5) { Piece::Ph } else { Piece::Pr };
        } else {
            if should_display {
                println!("No valid action available. Game over!");
            }
            break;
        }
    }

    println!("=== Game Over ===");
    println!("Total reward: {:.1}", total_reward);
    println!("Final board:");
    board.display();
}
