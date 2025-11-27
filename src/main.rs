mod board_logic;
mod finite_horizon;
mod infinite_horizon;

use board_logic::*;

use infinite_horizon::{VType, play_optimal_game_infinite, value_iteration_infinite};

use finite_horizon::play_optimal_game_finite;

use dashmap::DashMap;
use rand::Rng;
use rand::SeedableRng; // Ajoutez cet import

fn main() {
    // Parameters
    const N: usize = 5; // is the width
    const M: usize = 5; // is the height
    let horizon = 180;
    let lambda: f64 = 0.9;
    let epsilon: f64 = 2.0;
    let max_iters: usize = 40;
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

        let v_star_ph = value_star
            .get(&(board, Piece::Ph))
            .map(|r| *r)
            .unwrap_or(0.0);
        let v_star_pr = value_star
            .get(&(board, Piece::Pr))
            .map(|r| *r)
            .unwrap_or(0.0);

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

        play_optimal_game_infinite(
            board,
            initial_piece,
            lambda,
            nbs_simulate_step_infinite,
            &value_star,
            &mut rng_sim,
        );
    }
}
