use crate::board_logic::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceSelection {
    /// Next piece is i.i.d. uniform over {Ph, Pr}: we take the expectation (1/2, 1/2).
    UniformExpected,
    /// Next piece is chosen by an adversary: we take the worst-case (min over pieces).
    RobustMin,
}

pub fn combine_successor_values(selection: PieceSelection, v_ph: Value, v_pr: Value) -> Value {
    match selection {
        PieceSelection::UniformExpected => 0.5 * v_ph + 0.5 * v_pr,
        PieceSelection::RobustMin => v_ph.min(v_pr),
    }
}

pub fn discounted_continuation(
    selection: PieceSelection,
    lambda: f64,
    v_ph: Value,
    v_pr: Value,
) -> Value {
    lambda * combine_successor_values(selection, v_ph, v_pr)
}

