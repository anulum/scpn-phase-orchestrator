// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Array lengths and memory asked for by the counts of a call

//! Compare the counts of a call with the arrays it passes and the memory it needs.

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use std::hint::black_box;

/// Name and value of one count of a call.
pub(crate) type Count<'a> = (&'a str, usize);

/// Return the product of `counts`, or nothing if it exceeds the address range.
fn product(counts: &[Count<'_>]) -> Option<usize> {
    counts
        .iter()
        .try_fold(1_usize, |result, &(_, value)| result.checked_mul(value))
}

/// Return the names of `counts` as a product, for the text of a refusal.
fn shape(counts: &[Count<'_>]) -> String {
    counts
        .iter()
        .map(|&(name, _)| name)
        .collect::<Vec<_>>()
        .join("*")
}

/// Refuse an array whose length is not the product of `counts`.
///
/// # Errors
/// Returns `ValueError` for another length and for a product beyond the address range.
pub(crate) fn require_length<T>(name: &str, values: &[T], counts: &[Count<'_>]) -> PyResult<()> {
    let shape = shape(counts);
    let expected = product(counts)
        .ok_or_else(|| PyValueError::new_err(format!("{shape} of {name} is too large")))?;
    if values.len() == expected {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{name} length {} does not match {shape}={expected}",
        values.len()
    )))
}

/// Refuse a result of `counts` elements that the process cannot allocate.
///
/// An allocation that fails inside the engine ends the process. Asking for the same
/// amount here first gives the caller an exception instead, as `NumPy` does. The
/// compiler may leave out an allocation that nothing reads, hence the `black_box`.
///
/// # Errors
/// Returns `MemoryError` if the memory for that many elements of `T` is refused.
pub(crate) fn require_memory<T>(name: &str, counts: &[Count<'_>]) -> PyResult<()> {
    let refused = || PyMemoryError::new_err(format!("no memory for {name} of {}", shape(counts)));
    let length = product(counts).ok_or_else(refused)?;
    let mut space = Vec::<T>::new();
    let answer = space.try_reserve_exact(length);
    black_box(&space);
    answer.map_err(|_| refused())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_length_equal_to_the_product_is_accepted() {
        assert!(require_length("a", &[0.0; 12], &[("n", 2), ("n", 2), ("z", 3)]).is_ok());
        assert!(require_length::<f64>("a", &[], &[("t", 0), ("n", usize::MAX)]).is_ok());
    }

    #[test]
    fn a_shorter_and_a_longer_array_are_refused() {
        for length in [5, 7] {
            assert!(require_length("a", &vec![0.0; length], &[("t", 3), ("n", 2)]).is_err());
        }
    }

    #[test]
    fn a_product_beyond_the_address_range_is_refused() {
        let counts = [("t", usize::MAX), ("n", 2)];
        assert!(require_length("a", &[0.0], &counts).is_err());
        assert!(require_memory::<u8>("a", &counts).is_err());
    }

    #[test]
    fn memory_is_asked_for_in_elements_of_the_type() {
        assert!(require_memory::<f64>("a", &[("n", 64), ("n", 64)]).is_ok());
        assert!(require_memory::<u8>("a", &[("n", 0)]).is_ok());
        assert!(require_memory::<f64>("a", &[("n", usize::MAX / 8)]).is_err());
        // More than the address space of a process, so only the allocator can refuse it.
        #[cfg(target_pointer_width = "64")]
        assert!(require_memory::<f64>("a", &[("n", 1 << 50)]).is_err());
    }
}
