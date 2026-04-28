// This code is a Qiskit project.
//
// (C) Copyright IBM 2026.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use crate::operators::{CoherenceError, OperatorMacro, OperatorTrait};
use num_complex::{Complex64, ComplexFloat};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::iter::zip;
use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign,
};

pub type FermionAction<'a> = (&'a bool, &'a u32);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FermionOperatorTermView<'a> {
    pub coeff: Complex64,
    pub actions: &'a [bool],
    pub modes: &'a [u32],
}

impl FermionOperatorTermView<'_> {
    pub fn iter(&'_ self) -> impl ExactSizeIterator<Item = FermionAction<'_>> + '_ {
        zip(self.actions, self.modes)
    }

    // TODO: refactor these following methods

    pub fn to_vec(&'_ self) -> Vec<FermionAction<'_>> {
        zip(self.actions, self.modes).collect()
    }

    pub fn into_vec(&'_ self) -> Vec<(bool, u32)> {
        zip(self.actions.to_vec(), self.modes.to_vec()).collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FermionOperator {
    pub coeffs: Vec<Complex64>,
    pub actions: Vec<bool>,
    pub modes: Vec<u32>,
    pub boundaries: Vec<usize>,
    pub groups: Option<Vec<u32>>,
}

crate::impl_operator_macro!(FermionOperator);

impl FermionOperator {
    fn _append_term(&mut self, coeff: Complex64, actions: &[bool], modes: &[u32]) {
        // WARNING: this does not handle `groups` by design!
        self.coeffs.push(coeff);
        self.actions.extend_from_slice(actions);
        self.modes.extend_from_slice(modes);
        self.boundaries.push(self.modes.len());
    }

    pub fn simplify(&self, atol: f64) -> Self {
        let mut terms = HashMap::new();
        for term in self.iter() {
            terms
                .entry((term.modes, term.actions))
                .and_modify(|c| *c += term.coeff)
                .or_insert(term.coeff);
        }
        let mut out = Self::zero();
        terms
            .iter()
            .filter(|((_, _), coeff)| coeff.abs() > atol)
            .for_each(|((modes, actions), coeff)| out._append_term(*coeff, actions, modes));
        out
    }

    pub fn iter(&'_ self) -> impl ExactSizeIterator<Item = FermionOperatorTermView<'_>> + '_ {
        self.coeffs.iter().enumerate().map(|(i, coeff)| {
            let start = self.boundaries[i];
            let end = self.boundaries[i + 1];
            FermionOperatorTermView {
                coeff: *coeff,
                actions: &self.actions[start..end],
                modes: &self.modes[start..end],
            }
        })
    }

    pub fn split_out_groups(&self) -> Option<Vec<Self>> {
        let self_groups = self.groups.as_ref()?;
        let num_groups = self_groups.iter().max().unwrap() + 1;
        let mut groups = vec![Self::zero(); num_groups as usize];
        for (group_idx, term) in zip(self_groups.iter(), self.iter()) {
            groups[*group_idx as usize]._append_term(term.coeff, term.actions, term.modes);
        }
        Some(groups)
    }

    pub fn normal_ordered(&self) -> Self {
        let mut result = Self::zero();
        self.iter()
            .for_each(|term| result.__iadd__(&_normal_ordered_term(term)));
        result
    }

    pub fn sandwich_ordered(&self) -> Self {
        let mut result = Self::zero();
        self.iter()
            .for_each(|term| result.__iadd__(&_sandwich_ordered_term(term)));
        result
    }

    pub fn is_hermitian(&self, atol: f64) -> bool {
        let mut diff = (self.__sub__(&self.adjoint())).normal_ordered();
        diff.ichop(atol);
        diff.equiv(&Self::zero(), atol)
    }

    pub fn many_body_order(&self) -> u32 {
        let mut max = 0;
        let mut prev_b = 0;
        // TODO: refactor this
        self.boundaries[1..].iter().for_each(|b| {
            let d = b - prev_b;
            if d > max {
                max = d;
            }
            prev_b = *b;
        });
        max as u32
    }

    pub fn conserves_particle_number(&self) -> bool {
        for term in self.iter() {
            let (create_count, destroy_count) =
                term.iter()
                    .fold((0, 0), |(create_acc, destroy_acc), (action, _)| {
                        if *action {
                            (create_acc + 1, destroy_acc)
                        } else {
                            (create_acc, destroy_acc + 1)
                        }
                    });
            if create_count != destroy_count {
                return false;
            }
        }
        true
    }

    pub fn relabel_modes(&self, permutation: Vec<u32>) -> Result<Self, CoherenceError> {
        if permutation.iter().collect::<HashSet<_>>().len() != permutation.len() {
            return Err(CoherenceError::DuplicateIndices);
        }
        let mut out = self.clone();
        let new_modes: Result<Vec<u32>, CoherenceError> = self
            .modes
            .iter()
            .map(|&idx| {
                permutation
                    .get(idx as usize)
                    .cloned()
                    .ok_or(CoherenceError::IndexMapTooSmall)
            })
            .collect();
        out.modes = new_modes?;
        Ok(out)
    }
}

fn _sandwich_ordered_term(term_view: FermionOperatorTermView) -> FermionOperator {
    // First apply normal ordering (descending creations, descending annihilations)
    let normal_ordered = _normal_ordered_term(term_view);
    
    // Then reverse the order of creation operators in each term
    let mut coeffs = vec![];
    let mut actions = vec![];
    let mut modes = vec![];
    let mut boundaries = vec![0];
    
    for term in normal_ordered.iter() {
        // Find the boundary between creation and annihilation operators
        let mut split_idx = 0;
        for (i, &action) in term.actions.iter().enumerate() {
            if !action {
                split_idx = i;
                break;
            }
        }
        if split_idx == 0 && !term.actions.is_empty() && term.actions[0] {
            // All operators are creation operators
            split_idx = term.actions.len();
        }
        
        // Calculate parity from reversing creation operators
        // Reversing n elements requires n*(n-1)/2 swaps
        let num_creations = split_idx;
        let num_swaps = num_creations * (num_creations - 1) / 2;
        let parity = num_swaps % 2 != 0;
        
        let coeff = if parity { -term.coeff } else { term.coeff };
        coeffs.push(coeff);
        
        // Reverse creation operators (ascending order)
        actions.extend(term.actions[..split_idx].iter().rev());
        modes.extend(term.modes[..split_idx].iter().rev());
        
        // Keep annihilation operators as is (already descending)
        actions.extend_from_slice(&term.actions[split_idx..]);
        modes.extend_from_slice(&term.modes[split_idx..]);
        
        boundaries.push(modes.len());
    }
    
    FermionOperator {
        coeffs,
        actions,
        modes,
        boundaries,
        groups: None,
    }
}

fn _normal_ordered_term(term_view: FermionOperatorTermView) -> FermionOperator {
    let mut coeffs = vec![];
    let mut actions = vec![];
    let mut modes = vec![];
    let mut boundaries = vec![0];

    let mut stack = vec![(term_view.to_vec(), term_view.coeff)];
    while let Some((mut term, coeff)) = stack.pop() {
        let mut parity = false;
        let mut zero = false;
        for i in 1..term.len() {
            // shift the operator at index i to the left until it's in the correct location
            for j in (1..=i).rev() {
                let (action_right, index_right) = term[j];
                let (action_left, index_left) = term[j - 1];
                if *action_right == *action_left {
                    // both create or both destroy
                    match (index_right).cmp(index_left) {
                        Ordering::Equal => {
                            // operators are the same, so product is zero
                            zero = true;
                            break;
                        }
                        Ordering::Greater => {
                            // swap operators and update sign
                            term.swap(j - 1, j);
                            parity = !parity;
                        }
                        Ordering::Less => {}
                    }
                } else if *action_right && !*action_left {
                    // create on right and destroy on left
                    if index_right == index_left {
                        // add new term
                        let mut new_term: Vec<FermionAction> = Vec::new();
                        new_term.extend(&term[..j - 1]);
                        new_term.extend(&term[j + 1..]);
                        let signed_coeff = if parity { -coeff } else { coeff };
                        stack.push((new_term, signed_coeff))
                    }
                    // swap operators and update sign
                    term.swap(j - 1, j);
                    parity = !parity;
                }
            }
        }
        if zero {
            continue;
        }
        let signed_coeff = if parity { -coeff } else { coeff };
        coeffs.push(signed_coeff);
        term.iter().for_each(|&(&a, &i)| {
            actions.push(a);
            modes.push(i);
        });
        boundaries.push(modes.len())
    }
    FermionOperator {
        coeffs,
        actions,
        modes,
        boundaries,
        groups: None,
    }
}

impl OperatorTrait for FermionOperator {
    fn zero() -> Self {
        Self {
            coeffs: vec![],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0],
            groups: None,
        }
    }

    fn one() -> Self {
        Self {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        }
    }

    fn equiv(&self, other: &Self, atol: f64) -> bool {
        let mut diff = self.__sub__(other);
        diff = diff.simplify(atol);
        for c in diff.coeffs {
            if c.abs() > atol {
                return false;
            }
        }
        true
    }

    fn adjoint(&self) -> Self {
        let mut coeffs = vec![];
        let mut actions = vec![];
        let mut modes = vec![];

        self.iter().for_each(|term| {
            coeffs.push(term.coeff.conj());
            actions.extend(term.actions.iter().rev().map(|a| !a));
            modes.extend(term.modes.iter().rev());
        });

        Self {
            coeffs,
            actions,
            modes,
            boundaries: self.boundaries.to_vec(),
            groups: self.groups.clone(),
        }
    }

    fn __iadd__(&mut self, other: &Self) {
        self.coeffs.extend_from_slice(&other.coeffs);
        self.actions.extend_from_slice(&other.actions);
        self.modes.extend_from_slice(&other.modes);
        let offset = self.boundaries[self.boundaries.len() - 1];
        self.boundaries
            .extend(other.boundaries[1..].iter().map(|b| b + offset));
        self.groups = None;
    }

    fn __imul__(&mut self, other: Complex64) {
        self.coeffs.iter_mut().for_each(|c| *c *= other);
    }

    fn __iand__(&mut self, other: &Self) {
        let mut coeffs = vec![];
        let mut actions = vec![];
        let mut modes = vec![];
        let mut boundaries = vec![0];

        for left in self.iter() {
            for right in other.iter() {
                coeffs.push(left.coeff * right.coeff);
                actions.extend_from_slice(right.actions);
                actions.extend_from_slice(left.actions);
                modes.extend_from_slice(right.modes);
                modes.extend_from_slice(left.modes);
                boundaries.push(modes.len());
            }
        }

        self.coeffs = coeffs;
        self.actions = actions;
        self.modes = modes;
        self.boundaries = boundaries;
        self.groups = None;
    }

    fn ichop(&mut self, atol: f64) {
        let mut coeffs = vec![];
        let mut actions = vec![];
        let mut modes = vec![];
        let mut boundaries = vec![0];

        self.iter()
            .filter(|term| term.coeff.abs() > atol)
            .for_each(|term| {
                coeffs.push(term.coeff.conj());
                actions.extend_from_slice(term.actions);
                modes.extend_from_slice(term.modes);
                boundaries.push(modes.len());
            });

        self.coeffs = coeffs;
        self.actions = actions;
        self.modes = modes;
        self.boundaries = boundaries;
        self.groups = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero() {
        let zero = FermionOperator::zero();
        assert_eq!(
            zero,
            FermionOperator {
                coeffs: vec![],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_one() {
        let one = FermionOperator::one();
        assert_eq!(
            one,
            FermionOperator {
                coeffs: vec![Complex64::new(1.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_add() {
        let one = FermionOperator::one();
        let two = FermionOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        let three = one + two;
        assert_eq!(
            three,
            FermionOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_add_assign() {
        let mut op = FermionOperator::one();
        let two = FermionOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        op += two;
        assert_eq!(
            op,
            FermionOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_sub() {
        let one = FermionOperator::one();
        let two = FermionOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        let new_one = two - one;
        assert_eq!(
            new_one,
            FermionOperator {
                coeffs: vec![Complex64::new(2.0, 0.0), Complex64::new(-1.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_sub_assign() {
        let mut op = FermionOperator::one();
        let two = FermionOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        op -= two;
        assert_eq!(
            op,
            FermionOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(-2.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_mul() {
        let one = FermionOperator::one();
        let three = one * Complex64::new(3.0, 0.0);
        assert_eq!(
            three,
            FermionOperator {
                coeffs: vec![Complex64::new(3.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_rmul() {
        let one = FermionOperator::one();
        let three = Complex64::new(3.0, 0.0) * one;
        assert_eq!(
            three,
            FermionOperator {
                coeffs: vec![Complex64::new(3.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_mul_assign() {
        let mut op = FermionOperator::one();
        op *= Complex64::new(3.0, 0.0);
        assert_eq!(
            op,
            FermionOperator {
                coeffs: vec![Complex64::new(3.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_div() {
        let three = FermionOperator {
            coeffs: vec![Complex64::new(3.0, 0.0)],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        let one_half = three / Complex64::new(2.0, 0.0);
        assert_eq!(
            one_half,
            FermionOperator {
                coeffs: vec![Complex64::new(1.5, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_idiv() {
        let mut op = FermionOperator {
            coeffs: vec![Complex64::new(3.0, 0.0)],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        op /= Complex64::new(2.0, 0.0);
        assert_eq!(
            op,
            FermionOperator {
                coeffs: vec![Complex64::new(1.5, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_neg() {
        let one = FermionOperator::one();
        assert_eq!(
            -one,
            FermionOperator {
                coeffs: vec![Complex64::new(-1.0, 0.0)],
                actions: vec![],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_and() {
        let op1 = FermionOperator {
            coeffs: vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0)],
            actions: vec![true, false],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let op2 = FermionOperator {
            coeffs: vec![Complex64::new(1.5, 0.0), Complex64::new(4.0, 0.0)],
            actions: vec![true, false],
            modes: vec![1, 0],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let result = op1 & op2;
        assert_eq!(
            result,
            FermionOperator {
                coeffs: vec![
                    Complex64::new(3.0, 0.0),
                    Complex64::new(8.0, 0.0),
                    Complex64::new(4.5, 0.0),
                    Complex64::new(12.0, 0.0),
                ],
                actions: vec![true, false, true, false, true, false, true, false],
                modes: vec![1, 0, 0, 1, 1, 0, 0, 1],
                boundaries: vec![0, 0, 2, 4, 8],
                groups: None,
            }
        );
    }

    #[test]
    fn test_and_assign() {
        let mut op1 = FermionOperator {
            coeffs: vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0)],
            actions: vec![true, false],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let op2 = FermionOperator {
            coeffs: vec![Complex64::new(1.5, 0.0), Complex64::new(4.0, 0.0)],
            actions: vec![true, false],
            modes: vec![1, 0],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        op1 &= op2;
        assert_eq!(
            op1,
            FermionOperator {
                coeffs: vec![
                    Complex64::new(3.0, 0.0),
                    Complex64::new(8.0, 0.0),
                    Complex64::new(4.5, 0.0),
                    Complex64::new(12.0, 0.0),
                ],
                actions: vec![true, false, true, false, true, false, true, false],
                modes: vec![1, 0, 0, 1, 1, 0, 0, 1],
                boundaries: vec![0, 0, 2, 4, 8],
                groups: None,
            }
        );
    }

    #[test]
    fn test_pow() {
        let op = FermionOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            actions: vec![true],
            modes: vec![0],
            boundaries: vec![0, 1],
            groups: None,
        };
        // exponent=0
        let one = FermionOperator::one();
        assert_eq!(op.__pow__(0), one);

        // exponent=1
        assert_eq!(op.__pow__(1), op);

        // exponent=2
        let squared = op.__pow__(2);
        assert_eq!(
            squared,
            FermionOperator {
                coeffs: vec![Complex64::new(4.0, 0.0)],
                actions: vec![true, true],
                modes: vec![0, 0],
                boundaries: vec![0, 2],
                groups: None,
            }
        );
    }

    #[test]
    fn test_ichop() {
        let mut op = FermionOperator {
            coeffs: vec![
                Complex64::new(1e-4, 0.0),
                Complex64::new(1e-6, 0.0),
                Complex64::new(1e-8, 0.0),
            ],
            actions: vec![true, false],
            modes: vec![0, 0],
            boundaries: vec![0, 0, 1, 2],
            groups: None,
        };

        op.ichop(1e-7);

        let expected1 = FermionOperator {
            coeffs: vec![Complex64::new(1e-4, 0.0), Complex64::new(1e-6, 0.0)],
            actions: vec![true],
            modes: vec![0],
            boundaries: vec![0, 0, 1],
            groups: None,
        };

        assert_eq!(op, expected1);

        op.ichop(1e-5);

        let expected2 = FermionOperator {
            coeffs: vec![Complex64::new(1e-4, 0.0)],
            actions: vec![],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };

        assert_eq!(op, expected2);
    }

    #[test]
    fn test_adjoint() {
        let op1 = FermionOperator {
            coeffs: vec![Complex64::new(0.0, 2.0), Complex64::new(3.0, 0.0)],
            actions: vec![true, false],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let adj = op1.adjoint();
        assert_eq!(
            adj,
            FermionOperator {
                coeffs: vec![Complex64::new(0.0, -2.0), Complex64::new(3.0, 0.0)],
                actions: vec![true, false],
                modes: vec![1, 0],
                boundaries: vec![0, 0, 2],
                groups: None,
            }
        );
    }

    #[test]
    fn test_equiv() {
        let zero = FermionOperator::zero();
        let op = Complex64::new(1e-8, 0.0) * FermionOperator::one();
        assert!(op.equiv(&zero, 1e-6));
        assert!(!op.equiv(&zero, 1e-10));
    }

    #[test]
    fn test_normal_ordered_1() {
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true, false],
            modes: vec![0, 1],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert_eq!(op.normal_ordered(), op);
    }

    #[test]
    fn test_normal_ordered_2() {
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true, true],
            modes: vec![0, 1],
            boundaries: vec![0, 2],
            groups: None,
        };

        let expected = FermionOperator {
            coeffs: vec![Complex64::new(-1.0, 0.0)],
            actions: vec![true, true],
            modes: vec![1, 0],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert_eq!(op.normal_ordered(), expected);
    }

    #[test]
    fn test_normal_ordered_3() {
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![false, true],
            modes: vec![0, 0],
            boundaries: vec![0, 2],
            groups: None,
        };

        let expected = FermionOperator {
            coeffs: vec![Complex64::new(-1.0, 0.0), Complex64::new(1.0, 0.0)],
            actions: vec![true, false],
            modes: vec![0, 0],
            boundaries: vec![0, 2, 2],
            groups: None,
        };

        assert_eq!(op.normal_ordered(), expected);
    }

    #[test]
    fn test_is_hermitian() {
        let op = FermionOperator {
            coeffs: vec![Complex64::new(0.0, 1.00001), Complex64::new(0.0, -1.0)],
            actions: vec![true, false, true, false],
            modes: vec![0, 1, 1, 0],
            boundaries: vec![0, 2, 4],
            groups: None,
        };
        assert!(op.is_hermitian(1e-4));
        assert!(!op.is_hermitian(1e-6));
    }

    #[test]
    fn test_many_body_order() {
        assert_eq!(FermionOperator::one().many_body_order(), 0);

        assert_eq!(
            FermionOperator {
                coeffs: vec![Complex64::new(1.0, 0.0)],
                actions: vec![true],
                modes: vec![0],
                boundaries: vec![0, 1],
                groups: None,
            }
            .many_body_order(),
            1
        );

        assert_eq!(
            FermionOperator {
                coeffs: vec![Complex64::new(1.0, 0.0)],
                actions: vec![true, false],
                modes: vec![0, 1],
                boundaries: vec![0, 2],
                groups: None,
            }
            .many_body_order(),
            2
        );
    }

    #[test]
    fn test_conserves_particle_number() {
        let op1 = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true, false],
            modes: vec![0, 1],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert!(op1.conserves_particle_number());

        let op2 = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true],
            modes: vec![0],
            boundaries: vec![0, 1],
            groups: None,
        };

        assert!(!op2.conserves_particle_number());
    }

    #[test]
    fn test_relabel_modes() {
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            actions: vec![true, false, true, false, true, false],
            modes: vec![0, 1, 0, 0, 2, 3],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        let permutation = vec![4, 2, 5, 3];

        let relabeled = op.relabel_modes(permutation).ok();

        let expected = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            actions: vec![true, false, true, false, true, false],
            modes: vec![4, 2, 4, 4, 5, 3],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        assert_eq!(relabeled, Some(expected));
    }

    #[test]
    fn test_relabel_modes_duplicate_err() {
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            actions: vec![true, false, true, false, true, false],
            modes: vec![0, 1, 0, 0, 2, 3],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        let permutation = vec![4, 4, 2, 3];

        let relabeled = op.relabel_modes(permutation);

        assert!(matches!(relabeled, Err(CoherenceError::DuplicateIndices)));
    }

    #[test]
    fn test_relabel_modes_index_too_small_err() {
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            actions: vec![true, false, true, false, true, false],
            modes: vec![0, 1, 0, 0, 2, 3],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        let permutation = vec![4, 2, 5];

        let relabeled = op.relabel_modes(permutation);

        assert!(matches!(relabeled, Err(CoherenceError::IndexMapTooSmall)));
    }

    #[test]
    fn test_split_out_groups() {
        let op = FermionOperator {
            coeffs: vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0),
            ],
            actions: vec![true, false, true, false, true, true, false, false],
            modes: vec![0, 1, 1, 0, 0, 0, 1, 1],
            boundaries: vec![0, 2, 4, 8],
            groups: Some(vec![0, 0, 1]),
        };

        let expected = vec![
            FermionOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
                actions: vec![true, false, true, false],
                modes: vec![0, 1, 1, 0],
                boundaries: vec![0, 2, 4],
                groups: None,
            },
            FermionOperator {
                coeffs: vec![Complex64::new(2.0, 0.0)],
                actions: vec![true, true, false, false],
                modes: vec![0, 0, 1, 1],
                boundaries: vec![0, 4],
                groups: None,
            },
        ];

        let groups = op.split_out_groups();
        assert_eq!(groups, Some(expected));
    }

    #[test]
    fn test_split_out_groups_err() {
        let op = FermionOperator {
            coeffs: vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0),
            ],
            actions: vec![true, false, true, false, true, true, false, false],
            modes: vec![0, 1, 1, 0, 0, 0, 1, 1],
            boundaries: vec![0, 2, 4, 8],
            groups: None,
        };

        let groups = op.split_out_groups();
        assert!(groups.is_none());
    }

    #[test]
    fn test_sandwich_ordered_already_ordered() {
        // Test with already sandwich-ordered operator: +_0 +_1 -_1 -_0
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true, true, false, false],
            modes: vec![0, 1, 1, 0],
            boundaries: vec![0, 4],
            groups: None,
        };

        let result = op.sandwich_ordered().simplify(1e-10);
        let expected = op.clone();
        
        assert!(result.equiv(&expected, 1e-10));
    }

    #[test]
    fn test_sandwich_ordered_simple() {
        // Test with +_1 +_0: should become +_0 +_1 with sign change
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true, true],
            modes: vec![1, 0],
            boundaries: vec![0, 2],
            groups: None,
        };

        let expected = FermionOperator {
            coeffs: vec![Complex64::new(-1.0, 0.0)],
            actions: vec![true, true],
            modes: vec![0, 1],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert_eq!(op.sandwich_ordered(), expected);
    }

    #[test]
    fn test_sandwich_ordered_annihilations() {
        // Test with -_0 -_1: should stay -_1 -_0 (descending)
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![false, false],
            modes: vec![0, 1],
            boundaries: vec![0, 2],
            groups: None,
        };

        let expected = FermionOperator {
            coeffs: vec![Complex64::new(-1.0, 0.0)],
            actions: vec![false, false],
            modes: vec![1, 0],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert_eq!(op.sandwich_ordered(), expected);
    }

    #[test]
    fn test_sandwich_ordered_mixed() {
        // Test with -_1 +_1 -_0 +_0: should become +_0 +_1 -_1 -_0
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![false, true, false, true],
            modes: vec![1, 1, 0, 0],
            boundaries: vec![0, 4],
            groups: None,
        };

        // After sandwich ordering and simplification, we expect:
        // Identity + terms with creation/annihilation pairs
        let result = op.sandwich_ordered().simplify(1e-10);
        
        let expected = FermionOperator {
            coeffs: vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(-1.0, 0.0),
                Complex64::new(-1.0, 0.0),
                Complex64::new(-1.0, 0.0),
            ],
            actions: vec![true, false, true, false, true, true, false, false],
            modes: vec![0, 0, 1, 1, 0, 1, 1, 0],
            boundaries: vec![0, 0, 2, 4, 8],
            groups: None,
        };

        assert!(result.equiv(&expected, 1e-10));
    }

    #[test]
    fn test_sandwich_ordered_three_creations() {
        // Test with +_2 +_1 +_0: should become +_0 +_1 +_2
        // Reversing 3 elements requires 3 swaps (odd), so sign change
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true, true, true],
            modes: vec![2, 1, 0],
            boundaries: vec![0, 3],
            groups: None,
        };

        let expected = FermionOperator {
            coeffs: vec![Complex64::new(-1.0, 0.0)],
            actions: vec![true, true, true],
            modes: vec![0, 1, 2],
            boundaries: vec![0, 3],
            groups: None,
        };

        assert_eq!(op.sandwich_ordered(), expected);
    }

    #[test]
    fn test_sandwich_ordered_four_creations() {
        // Test with +_3 +_2 +_1 +_0: should become +_0 +_1 +_2 +_3
        // Reversing 4 elements requires 6 swaps (even), so no sign change
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true, true, true, true],
            modes: vec![3, 2, 1, 0],
            boundaries: vec![0, 4],
            groups: None,
        };

        let expected = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![true, true, true, true],
            modes: vec![0, 1, 2, 3],
            boundaries: vec![0, 4],
            groups: None,
        };

        assert_eq!(op.sandwich_ordered(), expected);
    }

    #[test]
    fn test_sandwich_then_normal_equivalence() {
        // Test that normal_ordered(op) is equivalent to normal_ordered(sandwich_ordered(op))
        let op = FermionOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            actions: vec![false, true, false, true],
            modes: vec![1, 1, 0, 0],
            boundaries: vec![0, 4],
            groups: None,
        };

        let op_a = op.normal_ordered();
        let op_b = op.sandwich_ordered().normal_ordered();

        assert!(op_a.equiv(&op_b, 1e-10));
    }

    #[test]
    fn test_sandwich_then_normal_equivalence_complex() {
        // More complex test with multiple terms
        let op = FermionOperator {
            coeffs: vec![
                Complex64::new(1.0, 0.5),
                Complex64::new(-0.5, 1.0),
            ],
            actions: vec![
                false, true, true, false,
                true, false, true, false,
            ],
            modes: vec![
                2, 1, 0, 3,
                3, 2, 1, 0,
            ],
            boundaries: vec![0, 4, 8],
            groups: None,
        };

        let op_a = op.normal_ordered();
        let op_b = op.sandwich_ordered().normal_ordered();

        assert!(op_a.equiv(&op_b, 1e-10));
    }

    #[test]
    fn test_sandwich_ordered_identity() {
        // Test with identity operator
        let op = FermionOperator::one();
        let result = op.sandwich_ordered();
        
        assert_eq!(result, op);
    }

    #[test]
    fn test_sandwich_ordered_zero() {
        // Test with zero operator
        let op = FermionOperator::zero();
        let result = op.sandwich_ordered();
        
        assert_eq!(result, op);
    }
}
