use std::sync::Arc;
use rand::Rng;
use rayon::prelude::*;
use dashmap::DashMap;

/*
Tuto RUST :

In Rust we have a struct like in C. We don't have classes but we have something call Trait.

A Trait is like an interface in Java. It defines a set of methods that a struct must implement.

We can implement the basis Trait using #[derive(...)] macro that execute at the pre compilation step.
Ex:
    The struct Board implement the Trait :
    - Clone : allow a struct to be cloned (Rust if very secure so a struct can't be copied by default)
    - Copy : allow a struct to be copied
    - Debug : allow a struct to be printed using the {:?} format
    - Hash : allow a struct to be hashed (used in HashMap)
    - PartialEq, Eq : allow a struct to be compared using == and !=

You can define a Trait drive for exemple and a structure Car, the implementation of the Trait for the struct Car will be to say how the Car drive.

You can implement polymorphism using : <const N: usize, const M: usize> like in C++.

&variable : reference to a variable (like pointer but safer)
&mut variable : mutable reference to a variable

println!() : is a macro to print to the console, it is why it take in argument a format string.

*/


// We declare the struct Board
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct Board<const N: usize, const M: usize> {
    rows: [u64; M],
    heights: [u16; N],
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Piece {
    Ph, // Piece with 3 aligned blocks
    Pr, // Piece with 3 blocks in L shape
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Orientation {
    Up,        // For Ph: vertical orientation
    Right,      // For Ph: horizontal orientation
    UpRight,   // For Pr: empty square corner at top right
    UpLeft,    // For Pr: empty square corner at top left
    DownRight, // For Pr: empty square corner at bottom right
    DownLeft,  // For Pr: empty square corner at bottom left
}

impl<const N: usize, const M: usize> Board<N, M> {
    pub fn new() -> Self {
        // This is the contructor to create the class Board
        Board {
            rows: [0; M],
            heights: [0; N],
        }
    }

    fn display(&self) {
        println!("┌{}┐", "─".repeat(N * 2 + 1));
        for row in (0..M).rev() {
            print!("│ ");
            for col in 0..N {
                if (self.rows[row] & (1 << col)) != 0 {
                    print!("█ ");
                } else {
                    print!("· ");
                }
            }
            println!("│");
        }
        println!("└{}┘", "─".repeat(N * 2 + 1));
        print!("  ");
        for col in 0..N {
            print!("{} ", col);
        }
        println!();
        println!("Heights: {:?}", self.heights);
    }
}


// This function detects the full lines, removes it and output the number of lines cleared.
fn detect_full_lines<const N: usize, const M: usize>(board: &mut Board<N, M>) -> usize {
    let full_line_mask: u64 = (1 << N) - 1;
    let mut lines_cleared = 0; // Number of lines cleared

    // this counter cout the number of rows after removing full lines, initially 0
    // We increase this couter when we have not a full line, when we see a full line we do not increase it,
    // so after having see a full line and be at not full line, we can swap the line between read_row and write_row.
    let mut write_row = 0;

    // Enumerate all lines
    for read_row in 0..M {

        if board.rows[read_row] & full_line_mask == full_line_mask {
            // ligne pleine supprimée
            lines_cleared += 1;
        } else {
            if write_row != read_row {
                board.rows[write_row] = board.rows[read_row];
            }
            write_row += 1;
        }
    }

    // After having push the rows to the bottom using swap rows, we put as many zero lines at the top as needed.
    for row in write_row..M {
        board.rows[row] = 0;
    }

    // Then we update the heights of each column
    for col in 0..N {
        let mut height = 0;
        for row in 0..M {
            if (board.rows[row] & (1 << col)) != 0 {
                height = row + 1;
            }
        }
        board.heights[col] = height as u16;
    }

    lines_cleared
}

// Try to place piece Ph at column i with orientation o, return Some(number of lines cleared) if successful, None otherwise
// Option is a struct define like :
// enum Option<T> {
//     None,
//     Some(T),
// }
fn try_place_ph<const N: usize, const M: usize>(board: &mut Board<N, M>, i: usize, o: Orientation) -> Option<usize> {
    match o {
        Orientation::Up => {
            // We have Ph piece vertical
            
            // Rust if very secure, so if you access via get(i) an element that is out of bound, the program will not crash but return None by using Option struct, the ? operator stop the current function by returning None if the value is None and unwrap the value if it is Some(value).
            // The * operator dereference the value to access to data, and copy it in to free_height variable.
            let free_height = *board.heights.get(i)?;
            
            // Check if we can place the piece vertically
            if free_height + 3 <= M as u16 {
                board.rows[free_height as usize] |= 1 << i; // Place first block
                board.rows[(free_height + 1) as usize] |= 1 << i; // Place second block
                board.rows[(free_height + 2) as usize] |= 1 << i; // Place third block
                board.heights[i] += 3; // Update height of column i
                Some(detect_full_lines(board)) // Return number of lines cleared
            } else {
                None
            }
        }
        Orientation::Right => {
            // Ph piece horizontal
            if i + 2 >= N {
                // Normaly this not appends ...
                return None;
            }
            let h0 = board.heights[i];
            let h1 = board.heights[i + 1];
            let h2 = board.heights[i + 2];
            // Find the maximum height among the three columns, it become the base height to place the piece
            let base_height = h0.max(h1).max(h2);
            // The same thing here, we check if we can place the piece horizontally, and we place it.
            if base_height < M as u16 {
                board.rows[base_height as usize] |= (1 << i) | (1 << (i + 1)) | (1 << (i + 2));
                board.heights[i] = base_height + 1;
                board.heights[i + 1] = base_height + 1;
                board.heights[i + 2] = base_height + 1;
                Some(detect_full_lines(board))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn try_place_pr<const N: usize, const M: usize>(board: &mut Board<N, M>, i: usize, o: Orientation) -> Option<usize> {
    
    if i + 1 >= N {
        // Normaly this not appends ...
        return None;
    }

    // This is the same logic as before ...
    // The only diffuctly is to not forget to check if we have enough space.

    let h0 = board.heights[i];
    let h1 = board.heights[i + 1];
    let base_height = h0.max(h1);

    match o {
        Orientation::UpRight => {
            if base_height + 2 <= M as u16 {
                board.rows[base_height as usize] |= (1 << i) | (1 << (i + 1));
                board.rows[(base_height + 1) as usize] |= 1 << i;
                board.heights[i] = base_height + 2;
                board.heights[i + 1] = base_height + 1;
                Some(detect_full_lines(board))
            } else {
                None
            }
        }
        Orientation::UpLeft => {
            if base_height + 2 <= M as u16 {
                board.rows[base_height as usize] |= (1 << i) | (1 << (i + 1));
                board.rows[(base_height + 1) as usize] |= 1 << (i + 1);
                board.heights[i] = base_height + 1;
                board.heights[i + 1] = base_height + 2;
                Some(detect_full_lines(board))
            } else {
                None
            }
        }
        Orientation::DownRight => {
            if base_height + 2 <= M as u16 {
                board.rows[base_height as usize] |= 1 << i;
                board.rows[(base_height + 1) as usize] |= (1 << i) | (1 << (i + 1));
                board.heights[i] = base_height + 2;
                board.heights[i + 1] = base_height + 2;
                Some(detect_full_lines(board))
            } else {
                None
            }
        }
        Orientation::DownLeft => {
            if base_height + 2 <= M as u16 {
                board.rows[base_height as usize] |= 1 << (i + 1);
                board.rows[(base_height + 1) as usize] |= (1 << i) | (1 << (i + 1));
                board.heights[i] = base_height + 2;
                board.heights[i + 1] = base_height + 2;
                Some(detect_full_lines(board))
            } else {
                None
            }
        }
        _ => None,
    }
}

// Check if the current board is a losing state for the given piece.
// This seams a bit repetitif, because you want to say that we can do this test in the try_place functions.
// But this function is used to prune the search tree, so we don't have to explore losing states.
fn is_losing_state<const N: usize, const M: usize>(board: &Board<N, M>, piece: Piece) -> bool {
    match piece {
        Piece::Ph => {
            for i in 0..N {
                let height = board.heights[i];
                // Check vertical placement
                if height + 3 <= M as u16 {
                    return false;
                }
                // Check horizontal placement
                if i + 2 < N {
                    let max_h = board.heights[i].max(board.heights[i + 1]).max(board.heights[i + 2]);
                    if max_h < M as u16 {
                        return false;
                    }
                }
            }
        }
        Piece::Pr => {
            if N < 2 {
                return true;
            }
            for i in 0..N - 1 {
                let base_height = board.heights[i].max(board.heights[i + 1]);
                if base_height + 2 <= M as u16 {
                    return false;
                }
            }
        }
    }
    true
}

fn reward_from_lines(lines: usize) -> f64 {
    match lines {
        1 => 1.0,
        2 => 3.0,
        3 => 6.0,
        _ => 0.0,
    }
}

type Value = f64;

// Structure pour stocker la mémoisation avec un Vec de DashMap, un par timestep
// Cela permet de supprimer rapidement tous les états d'un timestep en O(1)
type MemoTable<const N: usize, const M: usize> = Vec<DashMap<(Board<N, M>, Piece), Value>>;

// The main function of the algo, it is the V_t (b,p) function in the notes.
// We do a recurcive call to explore the game tree and we use memoization to avoid recomputing the same state multiple times.
// We use DashMap a concurrent HashMap, so we can use par_iter() to parallelize the exploration of the game tree.
// Arc is an atomic reference counter, it like a garbage collector but for concurrent programming. It delete the data when there is no more reference to it.
// We use a vector of DashMap because we want one map for each time step, this allows us to clear all states of a time step in O(1) when we move to the next time step, this free memory of our HashMap and accelerate the lookup because the map is O(1) in theory, but with big HashMap the constant factor can be big.
fn value<const N: usize, const M: usize>(board: Board<N, M>, piece: Piece, t: u32, horizon: u32, memo: &Arc<MemoTable<N, M>>) -> Value {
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
            // We collect all valid actions in a vector :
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
                f64::NEG_INFINITY
            } else {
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

            valid_actions
                .par_iter()
                .map(|(i, o, b2, lines_cleared)| {
                    let r = reward_from_lines(*lines_cleared);
                    let v_next = 0.5 * value(*b2, Piece::Ph, t + 1, horizon, memo)
                        + 0.5 * value(*b2, Piece::Pr, t + 1, horizon, memo);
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
                    let v_next = 0.5 * value(*b2, Piece::Ph, t + 1, horizon, memo)
                        + 0.5 * value(*b2, Piece::Pr, t + 1, horizon, memo);
                    (*i, *o, r + v_next)
                })
                .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
        }
    }
}

fn play_optimal_game<const N: usize, const M: usize>(
    mut board: Board<N, M>,
    initial_piece: Piece,
    horizon: u32,
) {
    // Initialiser un Vec de DashMap, un pour chaque timestep
    let memo_vec: Vec<DashMap<(Board<N, M>, Piece), Value>> = (0..horizon)
        .map(|_| DashMap::new())
        .collect();
    let memo = Arc::new(memo_vec);
    
    let mut current_piece = initial_piece;
    let mut total_reward = 0.0;
    let mut rng = rand::thread_rng();

    println!("=== Starting Optimal Game ===");
    println!("Initial board:");
    board.display();
    println!();

    for step in 0..horizon {
        println!("--- Step {} ---", step + 1);
        println!("Current piece: {:?}", current_piece);
        
        // Calculer le nombre total d'entrées dans la memo
        let total_entries: usize = memo.iter().map(|m| m.len()).sum();
        println!("Memo size before step: {}", total_entries);

        if let Some((pos, orientation, expected_value)) =
            find_best_action(board, current_piece, step, horizon, &memo)
        {
            println!("Best action: position={}, orientation={:?}", pos, orientation);
            println!("Expected value: {:.4}", expected_value);

            let lines_cleared = match current_piece {
                Piece::Ph => try_place_ph(&mut board, pos, orientation),
                Piece::Pr => try_place_pr(&mut board, pos, orientation),
            };

            if let Some(lines) = lines_cleared {
                let reward = reward_from_lines(lines);
                total_reward += reward;
                println!("Lines cleared: {}, Reward: {:.1}", lines, reward);
            }

            board.display();
            
            // Nettoyer la mémoire : supprimer tous les états avec t <= step
            // On clear simplement le DashMap correspondant, ce qui est O(1) amortized
            if step > 0 {
                memo[step as usize - 1].clear();
                let total_entries_after: usize = memo.iter().map(|m| m.len()).sum();
                println!("Memo size after cleanup: {}", total_entries_after);
            }
            println!();

            // Pour la simulation : on sélectionne aléatoirement la pièce suivante
            current_piece = if rng.gen_bool(0.5) { Piece::Ph } else { Piece::Pr };
        } else {
            println!("No valid action available. Game over!");
            break;
        }
    }

    println!("=== Game Over ===");
    println!("Total reward: {:.1}", total_reward);
    println!("Final board:");
    board.display();
}

fn main() {
    const N: usize = 4;  // largeur
    const M: usize = 4; // hauteur
    const HORIZON: u32 = 100;

    let board: Board<N, M> = Board::new();
    
    // Initialiser un Vec de DashMap, un pour chaque timestep
    let memo_vec: Vec<DashMap<(Board<N, M>, Piece), Value>> = (0..HORIZON)
        .map(|_| DashMap::new())
        .collect();
    let memo = Arc::new(memo_vec);

    println!("Calcul de la valeur optimale...");
    println!("Board: {}x{}, Horizon: {}", N, M, HORIZON);

    let value_ph = value(board, Piece::Ph, 0, HORIZON, &memo);

    // Clear toutes les tables pour recalculer avec Pr
    for m in memo.iter() {
        m.clear();
    }
    
    let value_pr = value(board, Piece::Pr, 0, HORIZON, &memo);

    println!("Valeur optimale avec pièce Ph: {:.4}", value_ph);
    println!("Valeur optimale avec pièce Pr: {:.4}", value_pr);
    
    let total_entries: usize = memo.iter().map(|m| m.len()).sum();
    println!("Nombre d'états mémorisés: {}", total_entries);

    println!();
    play_optimal_game(board, Piece::Ph, HORIZON);
}
