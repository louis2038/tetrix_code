mod board_logic;
mod finite_horizon;
mod infinite_horizon;
mod policy;

use board_logic::*;

use infinite_horizon::{
    VType, evaluate_policy_worst_case_discounted, play_optimal_game_infinite,
    value_iteration_infinite,
};
use policy::PieceSelection;

use finite_horizon::play_optimal_game_finite;

use dashmap::DashMap;
use rand::Rng;
use rand::SeedableRng; // Ajoutez cet import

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
    let board: Board<N, M> = Board::new();
    let robust = true;
    let compare_policies_under_optimal_adversary = true;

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

        if compare_policies_under_optimal_adversary {
            let value_classic: VType<N, M> = DashMap::new();
            value_classic.insert((board, Piece::Ph), 0.0);
            value_classic.insert((board, Piece::Pr), 0.0);
            value_iteration_infinite(
                PieceSelection::UniformExpected,
                lambda,
                epsilon,
                max_iters,
                &value_classic,
            );

            let value_robust: VType<N, M> = DashMap::new();
            value_robust.insert((board, Piece::Ph), 0.0);
            value_robust.insert((board, Piece::Pr), 0.0);
            value_iteration_infinite(
                PieceSelection::RobustMin,
                lambda,
                epsilon,
                max_iters,
                &value_robust,
            );

            let worst_classic = evaluate_policy_worst_case_discounted(
                board,
                PieceSelection::UniformExpected,
                lambda,
                epsilon,
                max_iters,
                &value_classic,
            );
            let worst_robust = evaluate_policy_worst_case_discounted(
                board,
                PieceSelection::RobustMin,
                lambda,
                epsilon,
                max_iters,
                &value_robust,
            );

            println!();
            println!("=== Worst-case discounted value (adversary best response) ===");
            println!("Classic policy (uniform MDP)  : {:.6}", worst_classic);
            println!("Robust policy (max-min game)  : {:.6}", worst_robust);
            return;
        }

        let selection = if robust {
            PieceSelection::RobustMin
        } else {
            PieceSelection::UniformExpected
        };
        let adversarial_generator = robust;

        let value_star: VType<N, M> = DashMap::new();
        value_star.insert((board, Piece::Ph), 0.0);
        value_star.insert((board, Piece::Pr), 0.0);

        value_iteration_infinite(selection, lambda, epsilon, max_iters, &value_star);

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
            selection,
            lambda,
            nbs_simulate_step_infinite,
            &value_star,
            adversarial_generator,
            &mut rng_sim,
        );
    }
}
