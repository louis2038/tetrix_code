use std::sync::Arc;
use rand::Rng;
use rand::SeedableRng; // Ajoutez cet import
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

    // ChatGPT provided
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

    match o {
        Orientation::UpRight => {
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16){
                let base_height = h0.max(h1);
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
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = h0.max(h1);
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
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = if h1 > 0 { h0.max(h1 - 1) } else { h0 };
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
        _ => None,
    }
}

// Check if the current board is a losing state for the given piece.
// This seams a bit repetitif, because you want to say that we can do this test in the try_place functions.
// But this function is used to prune the search tree, so we don't have to explore losing states.
// The difference is that the board not change !
fn is_losing_state<const N: usize, const M: usize>(board: &Board<N, M>, piece: Piece) -> bool {
    match piece {
        Piece::Ph => {
            // Check vertical placement (same logic as try_place_ph with Orientation::Up)
            for i in 0..N {
                let free_height = board.heights[i];
                if free_height + 3 <= M as u16 {
                    return false;
                }
            }
            
            // Check horizontal placement (same logic as try_place_ph with Orientation::Right)
            if N >= 3 {
                for i in 0..=(N-3) {
                    let h0 = board.heights[i];
                    let h1 = board.heights[i + 1];
                    let h2 = board.heights[i + 2];
                    let base_height = h0.max(h1).max(h2);
                    if base_height < M as u16 {
                        return false;
                    }
                }
            }
        }
        Piece::Pr => {
            if N < 2 {
                return true;
            }
            
            // Check all four orientations (same logic as try_place_pr)
            for i in 0..=(N-2) {
                let h0 = board.heights[i];
                let h1 = board.heights[i + 1];
                
                // UpRight
                if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                    return false;
                }
                
                // UpLeft
                if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                    return false;
                }
                
                // DownRight
                if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                    return false;
                }
                
                // DownLeft
                if (h0 + 1 <= M as u16) && (h1 + 2 <= M as u16) {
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

// This type is our V (b, p), but because we have a lot of states b, we use a HashMap, and because we want to parallelize the algo, we use a concurrent HashMap called DashMap.
type VType<const N: usize, const M: usize> = DashMap<(Board<N, M>, Piece), Value>;

/// S'assure que les deux états successeurs (b2, Ph) et (b2, Pr) existent dans la table.
/// Si absents, ils sont initialisés à 0 (cohérent avec V0 = 0).
fn ensure_successor_states<const N: usize, const M: usize>(
    v: &VType<N, M>,
    b2: Board<N, M>,
) {
    v.entry((b2, Piece::Ph)).or_insert(0.0);
    v.entry((b2, Piece::Pr)).or_insert(0.0);
}



// Calculate the maximum expected value for a given state (board, piece).
// This means : max_(a in cal(A)_p) {r_p (b,a) + λ 1/2 V (g_p (b,a), ph) + λ 1/2 V (g_p (b,a), pr)}
fn calculate_max_equation<const N: usize, const M: usize>(
    board: Board<N, M>,
    piece: Piece,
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
                    let q = r + lambda * 0.5 * v_ph + lambda * 0.5 * v_pr;
                    if q > best {
                        best = q;
                    }
                }
            }

            // Ph horizontal
            if N >= 3 {
                for i in 0..=(N-3) {
                    let mut b2 = board;
                    if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Right) {
                        ensure_successor_states(value, b2);
                        let r = reward_from_lines(lines);
                        let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                        let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                        let q = r + lambda * 0.5 * v_ph + lambda * 0.5 * v_pr;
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
                for i in 0..=(N-2) {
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
                            let q = r + lambda * 0.5 * v_ph + lambda * 0.5 * v_pr;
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
fn value_iteration_infinite<const N: usize, const M: usize>(lambda: f64, epsilon: f64, max_iters: usize, value: &VType<N, M>) {
    
    // We avoid infinite loop
    for iter in 0..max_iters {

        let size_value_before = value.len();

        // We enumerate all possible states (board, piece) in the current value hashmap
        let states: Vec<(Board<N, M>, Piece)> = value.iter().map(|board| *board.key()).collect();

        // Parallelize the calculation of new values
        let results: Vec<((Board<N, M>, Piece), Value)> = states
            .par_iter()
            .map(|(b, p)| {
                let new = calculate_max_equation(*b, *p, lambda, value);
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

        if diff_max < epsilon && (size_value_before == size_value){
            println!(
                "We converged after {} iterations with diff max = {}",
                iter + 1,
                diff_max
            );
            break;
        }
    }
}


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
                        let v_next = 0.5 * value(*b2, Piece::Ph, t + 1, horizon, memo) + 0.5 * value(*b2, Piece::Pr, t + 1, horizon, memo);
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

// This function simulate a game using the optimal policy computed using find_best_action().
fn play_optimal_game_finite<const N: usize, const M: usize>(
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


// This function finds the best action using the infinite horizon policy V*
fn find_best_action_infinite<const N: usize, const M: usize>(
    board: Board<N, M>,
    piece: Piece,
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
                    let q = r + lambda * 0.5 * v_ph + lambda * 0.5 * v_pr;
                    
                    if best_action.is_none() || q > best_action.unwrap().2 {
                        best_action = Some((i, Orientation::Up, q));
                    }
                }
            }
            
            // Try horizontal orientation
            if N >= 3 {
                for i in 0..=(N-3) {
                    let mut b2 = board;
                    if let Some(lines) = try_place_ph::<N, M>(&mut b2, i, Orientation::Right) {
                        let r = reward_from_lines(lines);
                        let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                        let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                        let q = r + lambda * 0.5 * v_ph + lambda * 0.5 * v_pr;
                        
                        if best_action.is_none() || q > best_action.unwrap().2 {
                            best_action = Some((i, Orientation::Right, q));
                        }
                    }
                }
            }
        }
        Piece::Pr => {
            if N >= 2 {
                for i in 0..=(N-2) {
                    for o in [Orientation::UpRight, Orientation::UpLeft, Orientation::DownRight, Orientation::DownLeft] {
                        let mut b2 = board;
                        if let Some(lines) = try_place_pr::<N, M>(&mut b2, i, o) {
                            let r = reward_from_lines(lines);
                            let v_ph = value.get(&(b2, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
                            let v_pr = value.get(&(b2, Piece::Pr)).map(|r| *r).unwrap_or(0.0);
                            let q = r + lambda * 0.5 * v_ph + lambda * 0.5 * v_pr;
                            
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

// This function simulates a game using the optimal policy V* computed by value iteration
fn play_optimal_game_infinite<const N: usize, const M: usize>(
    mut board: Board<N, M>,
    initial_piece: Piece,
    lambda: f64,
    num_steps: u32,
    value: &VType<N, M>,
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
            find_best_action_infinite(board, current_piece, lambda, value)
        {

            last_pos = Some(pos);
            last_orientation = Some(orientation);
            last_expected_value = Some(expected_value);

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
                println!();
            }

            current_piece = if rng.random_bool(0.5) { Piece::Ph } else { Piece::Pr };
        } else {
            
            println!("No valid action available. Game over!");
            if let (Some(pos), Some(orientation), Some(expected_value)) = (last_pos, last_orientation, last_expected_value) {
                println!("Last attempted action: position={}, orientation={:?}", pos, orientation);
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


fn main() {
    
    // Parameters
    const N: usize = 4; // is the width
    const M: usize = 4; // is the height
    let horizon = 180;
    let lambda: f64 = 0.99;
    let epsilon: f64 = 1e-2;
    let max_iters: usize = 1000;
    let nbs_simulate_step_infinite = 1000000;
    let finite = false;
    let infinite = true;
    let seed: u64 = 31;
    let board: Board<N, M> = Board::new();



    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

    // Mode horizon fini
    if finite {
        println!("=== Horizon Fini (T={}) ===", horizon);
        
        let initial_piece = if rng.random_bool(0.5) {
            Piece::Ph
        } else {
            Piece::Pr
        };

        
        play_optimal_game_finite(board, initial_piece, horizon, &mut rng);
        
    }

    // Mode horizon infini
    if infinite {
        println!("=== Horizon Infini (lambda={}) ===", lambda);
        
        let value_star: VType<N, M> = DashMap::new();
        value_star.insert((board, Piece::Ph), 0.0);
        value_star.insert((board, Piece::Pr), 0.0);

        value_iteration_infinite(lambda, epsilon, max_iters, &value_star);

        let v_star_ph = value_star.get(&(board, Piece::Ph)).map(|r| *r).unwrap_or(0.0);
        let v_star_pr = value_star.get(&(board, Piece::Pr)).map(|r| *r).unwrap_or(0.0);

        println!("V* avec pièce Ph ≈ {:.4}", v_star_ph);
        println!("V* avec pièce Pr ≈ {:.4}", v_star_pr);
        println!("Nombre d'états explorés: {}", value_star.len());
        println!();

        // Simulate a game using V* with the same random sequence as finite horizon
        let mut rng_sim = rand::rngs::StdRng::seed_from_u64(seed);
        let initial_piece = if rng_sim.random_bool(0.5) {
            Piece::Ph
        } else {
            Piece::Pr
        };
        
        play_optimal_game_infinite(board, initial_piece, lambda, nbs_simulate_step_infinite, &value_star, &mut rng_sim);
    }
}
