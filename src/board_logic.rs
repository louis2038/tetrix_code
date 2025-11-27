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
    Right,     // For Ph: horizontal orientation
    UpRight,   // For Pr: empty square corner at top right
    UpLeft,    // For Pr: empty square corner at top left
    DownRight, // For Pr: empty square corner at bottom right
    DownLeft,  // For Pr: empty square corner at bottom left
}

pub type Value = f64;

pub const DEPTH_LIMIT: usize = 3;

impl<const N: usize, const M: usize> Board<N, M> {
    pub fn new() -> Self {
        // This is the contructor to create the class Board
        Board {
            rows: [0; M],
            heights: [0; N],
        }
    }

    // ChatGPT provided
    pub fn display(&self) {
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

fn recompute_heights<const N: usize, const M: usize>(board: &mut Board<N, M>) {
    for col in 0..N {
        let mut height = 0;
        for row in 0..M {
            if (board.rows[row] & (1 << col)) != 0 {
                height = row + 1;
            }
        }
        board.heights[col] = height as u16;
    }
}

fn compress_fake_depth<const N: usize, const M: usize>(board: &mut Board<N, M>) {
    for col in 0..N {
        let h = board.heights[col] as usize;
        if h > DEPTH_LIMIT {
            let cutoff = h - DEPTH_LIMIT;
            for row in 0..cutoff.min(M) {
                board.rows[row] |= 1 << col;
            }
        }
    }
}

pub fn make_fake_from_real<const N: usize, const M: usize>(board: &Board<N, M>) -> Board<N, M> {
    let mut fake = *board;
    compress_fake_depth(&mut fake);
    fake
}

fn clear_full_lines_at_rows<const N: usize, const M: usize>(
    board: &mut Board<N, M>,
    rows_to_check: &[usize],
) -> usize {
    let full_line_mask: u64 = (1 << N) - 1;
    let mut to_clear = [false; M];

    for &row in rows_to_check {
        if row < M && (board.rows[row] & full_line_mask == full_line_mask) {
            to_clear[row] = true;
        }
    }

    let mut write_row = 0;
    let mut cleared = 0;
    for read_row in 0..M {
        if to_clear[read_row] {
            cleared += 1;
        } else {
            board.rows[write_row] = board.rows[read_row];
            write_row += 1;
        }
    }

    for row in write_row..M {
        board.rows[row] = 0;
    }

    recompute_heights(board);
    cleared
}

fn finalize_after_placement<const N: usize, const M: usize>(
    board: &mut Board<N, M>,
    rows_to_check: &[usize],
    compress_fake: bool,
) -> usize {
    let cleared = clear_full_lines_at_rows(board, rows_to_check);
    if compress_fake {
        compress_fake_depth(board);
    }
    cleared
}

// Try to place piece Ph at column i with orientation o, return Some(number of lines cleared) if successful, None otherwise
// Option is a struct define like :
// enum Option<T> {
//     None,
//     Some(T),
// }
pub fn try_place_ph<const N: usize, const M: usize>(
    board: &mut Board<N, M>,
    i: usize,
    o: Orientation,
) -> Option<usize> {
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
                Some(finalize_after_placement(
                    board,
                    &[
                        free_height as usize,
                        (free_height + 1) as usize,
                        (free_height + 2) as usize,
                    ],
                    false,
                ))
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
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize],
                    false,
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub fn try_place_pr<const N: usize, const M: usize>(
    board: &mut Board<N, M>,
    i: usize,
    o: Orientation,
) -> Option<usize> {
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
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = h0.max(h1);
                board.rows[base_height as usize] |= (1 << i) | (1 << (i + 1));
                board.rows[(base_height + 1) as usize] |= 1 << i;
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize, (base_height + 1) as usize],
                    false,
                ))
            } else {
                None
            }
        }
        Orientation::UpLeft => {
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = h0.max(h1);
                board.rows[base_height as usize] |= (1 << i) | (1 << (i + 1));
                board.rows[(base_height + 1) as usize] |= 1 << (i + 1);
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize, (base_height + 1) as usize],
                    false,
                ))
            } else {
                None
            }
        }
        Orientation::DownRight => {
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = if h1 > 0 { h0.max(h1 - 1) } else { h0 };
                board.rows[base_height as usize] |= 1 << i;
                board.rows[(base_height + 1) as usize] |= (1 << i) | (1 << (i + 1));
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize, (base_height + 1) as usize],
                    false,
                ))
            } else {
                None
            }
        }
        Orientation::DownLeft => {
            if (h0 + 1 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = if h0 > 0 { h1.max(h0 - 1) } else { h1 };
                board.rows[base_height as usize] |= 1 << (i + 1);
                board.rows[(base_height + 1) as usize] |= (1 << i) | (1 << (i + 1));
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize, (base_height + 1) as usize],
                    false,
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub fn try_place_ph_fake<const N: usize, const M: usize>(
    board: &mut Board<N, M>,
    i: usize,
    o: Orientation,
) -> Option<usize> {
    match o {
        Orientation::Up => {
            let free_height = *board.heights.get(i)?;
            if free_height + 3 <= M as u16 {
                board.rows[free_height as usize] |= 1 << i;
                board.rows[(free_height + 1) as usize] |= 1 << i;
                board.rows[(free_height + 2) as usize] |= 1 << i;
                Some(finalize_after_placement(
                    board,
                    &[
                        free_height as usize,
                        (free_height + 1) as usize,
                        (free_height + 2) as usize,
                    ],
                    true,
                ))
            } else {
                None
            }
        }
        Orientation::Right => {
            if i + 2 >= N {
                return None;
            }
            let h0 = board.heights[i];
            let h1 = board.heights[i + 1];
            let h2 = board.heights[i + 2];
            let base_height = h0.max(h1).max(h2);
            if base_height < M as u16 {
                board.rows[base_height as usize] |= (1 << i) | (1 << (i + 1)) | (1 << (i + 2));
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize],
                    true,
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub fn try_place_pr_fake<const N: usize, const M: usize>(
    board: &mut Board<N, M>,
    i: usize,
    o: Orientation,
) -> Option<usize> {
    if i + 1 >= N {
        return None;
    }

    let h0 = board.heights[i];
    let h1 = board.heights[i + 1];

    match o {
        Orientation::UpRight => {
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = h0.max(h1);
                board.rows[base_height as usize] |= (1 << i) | (1 << (i + 1));
                board.rows[(base_height + 1) as usize] |= 1 << i;
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize, (base_height + 1) as usize],
                    true,
                ))
            } else {
                None
            }
        }
        Orientation::UpLeft => {
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = h0.max(h1);
                board.rows[base_height as usize] |= (1 << i) | (1 << (i + 1));
                board.rows[(base_height + 1) as usize] |= 1 << (i + 1);
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize, (base_height + 1) as usize],
                    true,
                ))
            } else {
                None
            }
        }
        Orientation::DownRight => {
            if (h0 + 2 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = if h1 > 0 { h0.max(h1 - 1) } else { h0 };
                board.rows[base_height as usize] |= 1 << i;
                board.rows[(base_height + 1) as usize] |= (1 << i) | (1 << (i + 1));
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize, (base_height + 1) as usize],
                    true,
                ))
            } else {
                None
            }
        }
        Orientation::DownLeft => {
            if (h0 + 1 <= M as u16) && (h1 + 2 <= M as u16) {
                let base_height = if h0 > 0 { h1.max(h0 - 1) } else { h1 };
                board.rows[base_height as usize] |= 1 << (i + 1);
                board.rows[(base_height + 1) as usize] |= (1 << i) | (1 << (i + 1));
                Some(finalize_after_placement(
                    board,
                    &[base_height as usize, (base_height + 1) as usize],
                    true,
                ))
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
pub fn is_losing_state<const N: usize, const M: usize>(board: &Board<N, M>, piece: Piece) -> bool {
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
                for i in 0..=(N - 3) {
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
            for i in 0..=(N - 2) {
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

pub fn reward_from_lines(lines: usize) -> f64 {
    match lines {
        1 => 1.0,
        2 => 3.0,
        3 => 6.0,
        _ => 0.0,
    }
}
